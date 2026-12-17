# Roadmap (updated 2026-12-17)

Current state: `docs/STATUS.md`. Numbers: `docs/RESULTS.md`. The experiment-by-experiment roadmap of 2026-12-13..16 (arms D2 to D2A01T)
is in `docs/archive/status_log_2026-12-16.md` and RESULTS 2.2.

## Phase A: privileged policy through the JEPA model (done)
Best: D2A01 final checkpoint, held-out .885 (PPO .897, mimic .778), no late collapse, seed 8. D2A01T held .83-.86 in-run to 12k.
D2A01T (+ tile prior) .853 final, stable. Seed 7: best .750 at it 3000, slow decline to .605. Accepted by the user on 2026-12-16 as good enough to move on.

Loose ends (do when a GPU is free; none blocks Phase B):
| ID | What | Why |
|---|---|---|
| A-eval | Held-out + diagnosis of D2A01T and D2A01S7 | **done 2026-12-16** (.853 / .605 final) |
| A-sched | Trust region with a later or level-triggered start (`ac.anchor_start`) on seed 7 | seed 7 peaked when the anchor switched on, then declined slowly; the anchor only slowed it |
| A-wm | World model wider (`wm.pred_hidden` 1024/2048), optionally 2x more updates (`train.wm_updates` 16) | SVM's model is 4x wider and trains ~2x more per transition (we do ~1 window per transition); also PLAN_DEPLOY P7 |
| A-probe | Body/foot terrain probes recomputed from the imagined pose as dynamics input | SVM's largest ablation effect; our weak tiles are step edges |

## Phase B: write-up and deployable policy (now)
1. **Write-up:** `docs/paper/main.tex` (+ `refs.bib`). Results filled; fill the TODO author fields in `refs.bib`.
2. **Deployable policy:** `docs/PLAN_DEPLOY.md` (P1, P2 and the P3/P4 code done 2026-12-16: `jpw/depth.py`, `jpw/student.py`). Order: P0 (= A-eval), P1 depth renderer, P2 observation plumbing (no GPU) -> P3 bounds
   (blind / noisy-heightmap students) -> P4 depth student by distillation -> P6 deployable PPO baseline -> P5 depth student trained
   through imagination (SVM route) -> P8 robustness. P7 (= A-wm, A-probe) alongside.
   Status 2026-12-17: P3/P4/P6 done (blind .642, heightmap .750, depth .750, PPO-teacher depth .823 = the bar). P5 first config .711;
   diagnostic says imagined student inputs drift (not exploitation). Next: P5 horizon 8, then a grounded imagined camera pose.

## Rules
One seed per arm, second seed only if promising; ask before launching training; one overwritten checkpoint per run; HF token per
sandbox with approval; no planners (CEM/MPPI/MPC).
