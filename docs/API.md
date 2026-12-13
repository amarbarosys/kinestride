# Engine API

A program drives Kinestride through three files and one binary, nothing else. Stage order, scratch rows and solver
internals change between releases; the files, rows and fields below change only with a release note.

## A model becomes two tables and its own binary

```
python -m kinestride.model export MJCF OUT        # or model.export(mjcf, out, regex, act, convex)
mojo build $(cat OUT/sizes.txt) -DFLIES=N -DSTAGE=7 [-DK=k] [-DNXF=k] kinestride/smooth.mojo -o step
```

`OUT/mi.bin` (int32) and `OUT/mf.bin` (float32) hold the model; `OUT/sizes.txt` holds the `-D` sizes, so a fly, a
spider or a game character each compiles a kernel shaped for it. Export refuses what the engine cannot simulate
(`FAIL export: ...`) instead of dropping it.

## Each animal owns columns in four arrays

Every per-animal array is `[row][animal]`, animals fastest, float32.

| file | rows | meaning |
|---|---|---|
| `qpos.bin` | NQ | MuJoCo qpos; a K-step launch writes it back in place |
| `qvel.bin` | NV | MuJoCo qvel; a K-step launch writes it back in place |
| `ctrl.bin`, first | NU | MuJoCo ctrl (actuators) |
| `ctrl.bin`, then 7 per mocap body | 7 NMOCAP | mocap_pos 3, mocap_quat 4 |
| `ctrl.bin`, then 7 per push slot | 7 NXF | MuJoCo xfrc_applied, sparse: body id (0 = empty), force 3, torque 3 at the body's centre of mass, world frame |
| `ctrl.bin`, then 1 per equality (`-DEQACT=1`) | NEQ | MuJoCo eq_active, every equality in MuJoCo's order (inactive at start too): 1 on, 0 off (the equality's rows get no force, Hessian term or cost); the host may rewrite it between launches. Without `-DEQACT` each holds eq_active0 |

Two push slots on one body add. `-DNXF=0`, the default, compiles the push path out.

## One launch steps every animal

`step DIR/` (or the kernel `smooth`, or the host `smooth_at`, from Mojo with `-I kinestride`) advances every animal one
step, or K steps with `-DK=k`. `DIR/smooth.bin` holds the stage's MuJoCo fields per animal in world positions; their
names and order are `model.STAGES[stage]`. Each stage is checked against MuJoCo 3.9.0 by `kinestride/check.sh STAGE`.

## A live loop is a Viewer plus the app's own control

`viewer.Viewer(ctx, dir, cam)` loads the model, state and mesh tables of DIR onto one DeviceContext. Per frame the app
writes `u_b` (its controller), calls `step(ctx, k)` and `frame(ctx, kc, kr, ks, ksc, kcs)` with kernels it compiled once
(kernel handles cannot live in a struct), and reads `out_h` after copying `img_b`. `view.mojo` is that loop with ctrl held.

## Contacts as a list (`-DCLIST=k`)

`-DCLIST=k` (STAGE >= 6, condim 3) appends 11 rows per listed contact to `smooth.bin`, after the stage's fields: geom1, geom2,
dist, pos 3 (world), frame normal 3 (geom1 to geom2), force normal, |force tangent| (`mj_contactForce`). The first `min(ncon, k)`
contacts of each animal are listed, `ncon` being the stage's own field; order is by pair. At k = 0, the default, the list is
compiled out: same bytes and same time as without it. `model.contact_events(prev, cur, dt, ring, head)` turns two lists into
begin/end records (animal, +1/-1, geom1, geom2, impulse) in a host ring buffer: that is the audio hook, no audio engine.
`kinestride/check.sh clist` checks both against MuJoCo.

Not in this surface yet: a window for game use.

## Dependencies

Mojo 1.2.0, MAX 26.7.0, MuJoCo 3.9.0 (`pyproject.toml`). The engine builds with `-I kinestride` and imports only
`std.*`, `max.*`, `layout` and its own modules in `kinestride/`; it has no dependencies on external Mojo library
collections and vendors no third-party Mojo modules (verified 2026-12-13). The GUI toolkit (`mojo-imkit`) is a
separate repo and is not imported by the engine binary.
