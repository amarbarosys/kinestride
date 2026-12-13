"""CPU render gate: render.mojo -DCPU=1 vs the GPU build on the same pose and camera.
The passes are the same code paths per pixel/triangle, so frames must agree except FP edge ties
(depth ties between triangles flip on FMA contraction differences): bar is a share of differing
pixels, not byte identity. Measured 2026-12-13 at 1920x1080 (fly close-up): 155/2073600 px (0.007%).

usage: python -m kinestride.render_cpu_check OUT [MJCF]   (under gpu-wait: the GPU reference render)
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from kinestride.model import export, meshes, standing
from kinestride.render_check import build

W, H = 480, 270
BAR = 0.001  # differing-pixel share bar (FP edge ties only; measured 0.007% at 1080p)


def floor_texture(path):
    """Tileable dark-soil RGB float32 (512 x 512), written for TEX_BIN (wrapped-lattice fbm, seamless by construction)."""
    rng = np.random.default_rng(7)
    n = 512

    def noise(period, amp):
        lat = rng.random((period, period))
        yy, xx = np.mgrid[0:n, 0:n]
        u = (xx + 0.5) / n * period
        v = (yy + 0.5) / n * period
        x0 = np.floor(u).astype(int) % period
        y0 = np.floor(v).astype(int) % period
        fx = u - np.floor(u)
        fy = v - np.floor(v)
        sx = fx * fx * (3 - 2 * fx)
        sy = fy * fy * (3 - 2 * fy)
        top = lat[y0, x0] * (1 - sx) + lat[y0, (x0 + 1) % period] * sx
        bot = lat[(y0 + 1) % period, x0] * (1 - sx) + lat[(y0 + 1) % period, (x0 + 1) % period] * sx
        return (top * (1 - sy) + bot * sy) * amp

    grain = sum(noise(p, a) for p, a in ((128, 0.55), (64, 0.3), (256, 0.15)))
    patch = sum(noise(p, a) for p, a in ((4, 0.6), (8, 0.4)))
    soil = np.array([0.30, 0.25, 0.20])
    moss = np.array([0.26, 0.34, 0.17])
    m = np.clip((patch - 0.42) * 3.0, 0, 1)[..., None]
    rgb = np.clip((soil * (1 - m) + moss * m) * (0.86 + 0.28 * grain[..., None]), 0, 1)
    rgb.astype(np.float32).tofile(path)


def load_ppm(path):
    data = Path(path).read_bytes()
    hdr, _, pix = data.partition(b'255\n')
    return np.frombuffer(pix, dtype=np.uint8).reshape(H, W, 3)


def main():
    out = Path(sys.argv[1])
    mjcf = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / '.work/assets/fly/body.xml')
    out.mkdir(parents=True, exist_ok=True)
    m = export(mjcf, out)
    meshes(mjcf, out)
    q, v = standing(m, 1)
    q.astype(np.float32).T.copy().tofile(out / 'qpos.bin')
    v.astype(np.float32).T.copy().tofile(out / 'qvel.bin')
    np.zeros((m.nu, 1), np.float32).tofile(out / 'ctrl.bin')
    build('smooth.mojo', out / 'pose1', (out / 'sizes.txt').read_text().split() + ['-DFLIES=1', '-DSTAGE=1'])
    subprocess.run([str(out / 'pose1'), str(out) + '/'], check=True, capture_output=True)
    prows = (out / 'smooth.bin').stat().st_size // 4
    floor_texture(out / 'floor.bin')
    flags = [f'-DW={W}', f'-DH={H}', f'-DNBODY={m.nbody}', '-DFLIES=1', f'-DPROWS={prows}', '-DTEX=1', *(out / 'rsizes.txt').read_text().split()]
    build('render.mojo', out / 'render-gpu', flags)
    build('render.mojo', out / 'render-cpu', flags + ['-DCPU=1'])
    root = np.fromfile(out / 'smooth.bin', np.float32)[:3]
    eye = root + [4.2, -3.6, 2.4]
    tgt = root + [0, 0, -0.3]
    cam = [*map(str, eye), *map(str, tgt), '45', '0']
    env = {**os.environ, 'TEX_BIN': str(out / 'floor.bin')}
    for name in ('render-gpu', 'render-cpu'):
        subprocess.run([str(out / name), str(out) + '/', str(out / 'smooth.bin'), str(out / f'{name}.ppm'), '1', *cam],
                       check=True, capture_output=True, env=env)
    a = load_ppm(out / 'render-cpu.ppm').astype(int)
    b = load_ppm(out / 'render-gpu.ppm').astype(int)
    share = float((np.abs(a - b).max(axis=2) > 0).mean())
    print(f'render_cpu: differing pixels {share * 100:.4f}% (bar {BAR * 100:.1f}%), max delta {np.abs(a - b).max()}')
    if share > BAR:
        print(f'FAIL render_cpu: {share:.4%} pixels differ, bar {BAR:.4%}')
        return 1
    print('PASS render_cpu')
    return 0


if __name__ == '__main__':
    sys.exit(main())
