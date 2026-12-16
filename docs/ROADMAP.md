# Roadmap (2026-12-13)

Current state, results and rules are in `docs/HANDOFF.md`; this file is only the forward plan. It replaces the archived
the 2026-12-10 roadmap in `docs/archive/history.md`.

## Goal and bars
Beat **PPO (0.870, training terrain, 256 eps, one seed)** and **mimic (0.796)** with a policy trained through the JEPA world model whose
input is **non-privileged** (the latent control, not exact state). Proposed win condition (not yet confirmed by the user): held-out 1,024-episode
mean of the last 3 evals of a 6k run >= 0.86 on two seeds, or >= 0.82 on two seeds and better than both baselines on stones.
Candidate to improve: `jepa_base_control_6k_seed7` (held-out 0.745). Realistic near-term milestone: beat mimic (0.796) on held-out terrain.

## Rules (user decisions)
6k iterations, no early kill; one seed per arm, second seed only if the first does well (proposed bar: last-3 held-out mean >= 0.74, unconfirmed);
one overwritten checkpoint per run, delete checkpoints of weak arms (never logs); no CEM/MPPI/MPC planners, no physical-state agent, no PlayWM track,
no RGB-D before the baselines are beaten, hierarchy on the back burner, no 12k extensions for now; HF token only with per-sandbox approval.
Run budget: the original 8-run cap is spent; propose ~8 new runs and ask the user to confirm.

## What the evidence says (so the plan is not arbitrary)
Fall optimism late in episodes was real in the control; R1 fixed it (survival .968 vs .947) but success stayed ~0.68 with ~70% timeouts and
imagined reward 2.86x real. So the next lever is **progress/reward optimism**, not more fall handling. Stones is ~0 for every agent. Every stacked or
data-side change so far hurt (HANDOFF sections 6-7).

## Experiments (in order; none launched yet)
| ID | What | Why | Code | Cost |
|---|---|---|---|---|
| D2-eval | Held-out eval of the L3 checkpoint (`ckpt_best`, 0.797) with its exact-state input vs `ac.decoded_only=true` (input = decode(encode(obs))) | The encoder already reads the privileged obs block, so the control's latent carries the same information as L1/L2's state; L3 and the control differ ONLY in policy input. If decoded ~= exact, the 7-8 pt gap is the latent *representation* (non-stationary encoder, off-manifold imagined latents), not information | `slurm/amd_eval_decoded.sbatch`, no training | ~1 h GPU eval |
| D2 | L2 settings + `ac.decoded_only=true` (`tools/arms_ladder.py D2`), 6k | **DONE: held-out .780/.785** (control .745, L2 .822); the new base | flag added 2026-12-13 | 1 run |
| D2-12k | D2, seed 8, 12k its (second seed + longer run) | Does D2 keep climbing past 6k (its best eval was the last, .789 @5500)? | **done**: peak .857 @6000, held-out best .850; final collapsed .545 | 1 run |
| D2R | D2 + fall-aware imagination (R1 flags + `wm.cont_coef=1`) | D2's losses are falls at obstacles, with imagined survival optimistic early-mid episode (climb_up .73/.58 @t0=64) | flags only | running on sb-48a7 |
| D2F | D2 without absolute foot height (`wm.feet_z_weight=0 ac.mask_feet_z=true`) | decoder check: feet_z unobservable (9-22 cm error), dominates the decoder loss, shifts actions | flags added | running on sb-48a7 |
| D2T (done: held-out best .836, final .820) | D2 + fixed tile prior (`env.type_boost`: climb_up 12.7% -> 24.8%, rough 6.3 -> 8.3%) | weak tiles; not the adaptive curriculum (T1 hurt) | env knob added | next free slot |
| D2H | D2 + finer policy-only heightmap near the robot | step-edge localisation (climb_up, stairs, stones) | `ac.fine_hm` (commit `8ebabbd`) | done: held-out final .831, best .819 (+4.8 over D2, below D2T .836) |
| D2M / D2W | D2 at 12k seed 8 + Muon / + AdamW weight decay 0.1 | late collapse: the policy (not the model) breaks; actor weight norm +40% | flags `train.optim`, `train.weight_decay` | **done, neither fixes the collapse**; held-out best ckpt: **D2M .879 (best JEPA)**, D2W .761 |
| D2I | D2 + INTACT local-intent action head (`wm.intent_coef=0.1`) | action-relevant latent on the hard tiles | coded (`91b3758`) | **done: held-out best .815, final .758 (D2 .783, D2T .836): no clear gain** |
| D2A | D2 at 12k seed 8 + trust region to a slow anchor actor (`ac.anchor_coef=1`) | late collapse (the policy drifts first) | coded (`91b3758`) | **done: held-out best .720, final .700: no collapse, but no learning after it 3000 (coef too strong)** |
| D2MT | Muon + D2T tile prior, seed 8, 6k | combine the best checkpoint (.879) with the best 6k arm (.836) | coded (`603730b`) | done: held-out best .861, final .559 (Muon collapse) |
| D2M7 | Muon, seed 7, 6k | is .879 a seed effect? | coded (`603730b`) | done: held-out best .780, final .257 (Muon's .879 was largely seed) |
| D2A01 | trust region 0.1, 12k seed 8 | stability without freezing the policy | coded (`603730b`) | **done: held-out final .885 (best .878) = best JEPA, PPO .897; no collapse** |
| D2A01S7 | D2A01 on seed 7, 12k | is .885 a seed effect? | coded (`0c9423c`) | **done in-run: flat ~.65 from it 3000, final .600: seed 8's result does not replicate**; held-out pending |
| D2A01T | D2A01 + D2T tile prior, seed 8, 12k | close stairs_up/boxes gap to PPO | coded (`0c9423c`) | done in-run: peak .863, final .854, no collapse; held-out pending |
| SADL | supply-demand regulariser on a from-scratch encoder | encoder collapse | collapse stats logged (`wm/var_share`, `wm/erank`) | only with the future deployable (noisy sensors / depth) encoder |
| G0 | Gap check: split imagined/real reward gap by tile and by quantity (decoded linvel, integrated displacement, reward terms) for control and R1 | Tests whether the 2.86x gap is "model predicts progress while the robot is blocked" before building fixes | `jpw/diagnose.py` extension, no training | ~1 h GPU eval |
| R2a | R1 + pessimistic reward: imagined reward = min(analytic, symexp(learned reward head)) (`ac.reward_min_learned`) | The reward head regresses the real reward, so it is calibrated on stuck states | small change in `_rollout` | 1 run, ~2-5 h on AMD |
| R2b | R1 + multi-step displacement/heading supervision of the decoded velocities | Trains the quantity the reward integrates | new loss in `wm_loss` | 1 run |
| M1 | Capacity probe: `wm.pred_hidden=1024 pred_depth=3` on the control (arm currently says 2048x4; change to 1024x3, ~4x compute) | Tests whether the model is capacity- or data-limited; compare train vs held-out model error | flags only | 1 run (slower) |
| A1 | One architecture change chosen from G0: terrain-FiLM/cross-attention dynamics, per-leg shared structure with mirror loss, or contact-gated heads | Only if G0 localises the error to contacts/terrain | new model code | 1-2 runs |
| H1 | B1 held-out + diagnosis (AMD job 7872), then decide whether the failure bank is worth a second seed | B1 ended 0.686 in-run, unevaluated | none | pending |

Not budgeted: two-phase "big predictor then distill into a small one" (distillation cannot raise accuracy; a frozen early encoder never saw late-policy states);
foot patches; imagination noise; prioritised/faithful start draws; soft penetrable obstacles; foot-edge penalty; Muon; mirror loss alone; the hierarchy.

## Housekeeping before more runs
1. Check job 7872; record B1's diagnosis in `docs/RESULTS.md` and `docs/results/raw_4_*`; delete R1/B1 weak checkpoints on the cluster (approval or standing rule).
2. Re-run `tests/` (not run since the 2026-12-10..13 code changes).
3. Fix `jpw/diagnose.py` for `wm.foot_feat>0` checkpoints or drop foot-patch arms.
4. Baselines: add held-out evals of PPO and mimic (PPO checkpoint loader), and seeds if the user wants a tighter bar.
5. After each batch: table with eval curves, update HANDOFF sections 6, 9, 10.

## Phase C (later): RGB-D
After a win: replace the privileged heightmap by simulated depth in the same env, compare against the heightmap run; reference paper JEPLO (2609.15770, not fully read).
See `docs/PLAN_RGBD.md`.
