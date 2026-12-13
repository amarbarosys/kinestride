# Rules

Each line: what broke -> rule.

- `perl -pi`/`sed -i` over `git ls-files` turned a symlink into a copy of its target -> drop mode 120000 entries (`git ls-files -s`) before any in-place rewrite; an unbalanced +/- diff stat is the alarm.
- A mutant passed because the gate broke on a missing test body -> `tools/bin/mutant-check` fails on missing-file/module errors; every mutant gate takes the same `BODY` as its main gate.
- `mj-oracle` moved out of `~/iTools` and every build broke -> no check depends on a path outside the repo; vendor or fall back (`tools/bin/`).
- `check.sh cone_hfield | grep | head` truncated the gate (head closed pipe, pipeline exit 0, mutant stage unseen) -> redirect gate output to a log and grep/tail the log; after any truncated gate run, verify `git status` clean (mutant-check edits in place).
- Qwen review prompts with prose spec summaries produced 7 false REAL divergences (missing clear_sm body, birds arg meaning, roll target) -> quote exact source bodies in the prompt or mark UNVERIFIED by construction; driver verifies every verdict against source before applying (failure class prompt_field_error, SINDEX mojo-baro 2026-12-13).
