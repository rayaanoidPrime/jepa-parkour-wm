> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> The dip is no longer a project goal (user, 2026-12-10).

# Degradation investigation log (started 2026-12-05 ~20:00 UTC, sandbox sb-baf18bd52743717c)

Goal: find the cause of the late-training decline of the imagination-trained Go1 policy, fix it, confirm the fix.

Known (see findings.md section 20): C1L resumed 4k->10k: success 71% @5000 -> 30% @8500; model error at 1/8 steps flat, 32-step
error (tilt) grows; model predicts ~95% survival while real survival of the policy falls 86% -> 51%; curriculum mean level 3.4 -> 2.4.

## Candidate causes (literature report + own reading) and the experiment that tests each
1. Imagination horizon (32) exceeds the model's training window (8): steps 9-32 are extrapolation the policy can exploit.
   Test: branch from the peak checkpoint with ac.horizon 8 / 16 vs 32; or model window 16.
2. Heavy-tailed per-sample gradients through the unrolled model (2611.27648, 2610.41654).
   Test: |dR/dz0| tail ratio (p99.9/median) per checkpoint (jpw.diagnose GRADTAIL).
3. Curriculum forgetting/shift: sampler favours tiles near 80% success; solved tiles vanish from the 2000-step replay.
   Test: per-type / per-level eval per checkpoint; branch with env.curriculum=false.
4. Model not refit on the policy's new states (stale replay: 2000 steps/env = 1000 iterations of lag).
5. Uncalibrated ensemble penalty; termination head overconfident.
6. Optimizer drift (actor lr).
Also: from-scratch baseline must reproduce the decline without a resume (C1L was resumed: replay/curriculum reset).

## Runs
- B1 (seed 1), B2 (seed 2): from scratch, C1 config, 8000 its, ckpt+eval every 500 (/marimo/runs/B1, B2).

## Results so far
- From-scratch baselines reproduce the decline WITHOUT a resume: B1 (seed 1) eval 37.5% @500, 26.6 @1000, 40.2 @1500, 52.7 @2000,
  **57.4 @2500 (peak)**, 50.8 @3000, 48.0 @3500, 33.2 @4000. B2 (seed 2): 1.6, 53.1, 53.5, 59.8, 60.2, 65.2, **70.7 @3500 (peak)**,
  63.7 @4000, 58.2 @4500. (256 episodes; diag with 512x2 episodes in /marimo/diag_all.log.)
- Early diagnostics: per-sample |dR/dz0| (32 steps) is heavy-tailed already at 1500 its (p99.9/median 123, max 393); the imagined
  pose drifts from the real pose over 32 steps by 0.34 m (xy) and 0.5 rad (yaw) on a 1500-it checkpoint.
- Real episodes ending by leaving the tile: 2-8% (tilt 20-40%, belly 11-25%).

## Branch experiments (all resume B1/ckpt_0002500, the peak; 2000 more its to 4500; same seed 1; replay/curriculum reset on resume)
R1 plain resume (control for the resume artifact), H8 ac.horizon=8, H16 ac.horizon=16, CC3 ac.cot_clip=3 (per-sample gradient clip),
NC env.curriculum=false. Pending: TT ac.tile_term=true, W16 wm.pred_horizon=16.

## Sandbox lost (~22:50 UTC): what was and was not recorded
The branch runs (R1/H8/H16/CC3/NC from B1@2500) and all checkpoints were lost with the sandbox before results came in, except
H8's first eval (it=3000, 500 its after the resume): **1.2% success** (collapse right after switching to a horizon-8 imagination
with a critic and actor trained at 32 - not informative about the long run). B1/B2 diagnostics seen before the loss (512x2 episodes):
B1 it=1500: success 43.8%, tilt 40% / belly 13% / left_tile 5%, e32 3.51, gap(imag-real reward) 2.6, surv imagined 0.98 vs real 0.92,
gt32 tail 490; it=2000: 53.4%, e32 3.69, gap 3.6, surv 0.97 vs 0.84, tail 737, xy32 0.59 m, yaw32 0.28. B2 it=1500: e32 3.77, surv
0.986 vs 0.90 (drift xy 0.34 m, yaw 0.5 rad); it=2000: 62.4%, surv 0.98 vs 0.91, gt32 tail 356.

## New hypothesis (from the heavy gradient tails + Adam)
Per-sample |dR/dz0| through the 32-step unroll is heavy-tailed (p99.9/median 100-700; the "Gradients are not all you need" /
nablaMimic picture). The batch-mean actor gradient is then dominated by a handful of rollouts whose model gradients disagree with
the true ones; Adam normalises the step size, so as the true gradient signal shrinks near the policy's optimum, the update becomes
noise-driven and the policy random-walks away: success peaks, then decays while the model error stays flat.
Tests (jpw.diagnose GRADAGREE: cosine between actor gradients on two batches / same batch with new rollout noise; branch arms):
per-sample gradient clip (ac.cot_clip=3), actor lr decay (train.lr_decay_iters), lower actor lr, larger ac.batch.
Code added meanwhile: ac.tile_term (tile-exit termination in imagination), diagnose.py (type/level success, ended-by, gradient tail,
pose drift, gradient agreement), unit tests for both.

## Literature read in full (2026-12-06, no sandbox access)

Read: TGI 2611.41771 (full text), ∇Mimic 2610.41654 (full text, key sections 4-5), BIRD 2010.12142 (sections 1-5 verbatim), DreamerV3 exploitation preprint (single author, unreviewed). None reports our exact symptom (success peak, then decline).

- TGI (H=32, W=8, same as ours): no late-training decline reported (20k 82.6% -> 40k 86.5%). Differences from ours: Muon optimiser, lr decayed 4x->1x over the first 1700 iterations, EMA policy beta=0.995, gradient cut at poorly supported touchdowns (eta=0.3) + likelihood-ratio term, world model REFIT during training (buffer 200 steps/env), no gravity curriculum because the WM "cannot track dynamics that change over training". Horizon table (20k its): H8 56.8, H16 78.0, H32 82.6, H64 78.3 success.
- ∇Mimic: heavy-tailed per-sample action gradient (p99.9 = 25-37x median, max ~1350x) is the same tail we measured (60-700x). Fix is a PAIR: (a) per-sample cotangent clip at kappa=3 x batch median inside the backward pass, (b) PODS-style update: clipped gradient -> action target a + eta*g/RMS(g) with fixed RMS step eta in radians, regressed with separate Adam. Without clipping every seed collapsed within ~100 updates because a few samples dominate the RMS and every other sample's step shrinks to ~0. Window 32 is borderline; 64 stable. Learned-model gradients DAMP the tail (p99.9 16-21x vs 24-31x exact) and agree with exact gradients on the bulk (cos 0.9) but not on the largest 0.1%.
- BIRD (NeurIPS 2020): analytic-gradient policy search exploits compounding multi-step model error; its fix retrains the WM, not applicable to a frozen WM. Dreamer exploitation preprint: weak evidence, KL-collapse indicator not applicable.

Implication: our update (Adam on raw gradients, elementwise clip 0.1, beta2 0.95) is the setting ∇Mimic shows collapses when a few samples dominate. Highest-value test: ac.cot_clip=3 (per-sample, median-relative) and a fixed-radian step size; second: lr decay; third: refit the WM during AC training and horizon 16.

## Round 1 result (AMD job 7466, 8000 iterations from scratch, control recipe; success % on 1024-episode evals every 500 its)

| run | change | peak (it) | 6000 | 6500 | 7000 | 7500 |
|---|---|---|---|---|---|---|
| A0 | baseline, seed 1 | 73.0 (6000) | 73.0 | 60.5 | 61.3 | 42.2 |
| A5 | baseline, seed 2 | 70.3 (2500) | 62.9 | 56.6 | 69.9 | 43.8 |
| A1 | ac.cot_clip=3 | 71.1 (5500) | 68.4 | 49.6 | 54.3 | 43.4 |
| A2 | train.lr_decay_iters=8000 | 60.5 (3500) | 57.8 | 49.6 | 53.5 | 45.7 |
| A3 | ac.horizon=16 | 53.5 (6000) | 53.5 | 48.0 | 52.7 | 50.8 |
| A4 | env.curriculum=false | 79.7 (6000) | 79.7 | 68.0 | 77.7 | 71.1 |

Reading: the decline is late (>= 6500 its), noisy, and appears in the four runs that use the success-guided curriculum with horizon 32
(A0, A5, A1, A2), all ending 42-46% at 7500. Gradient clipping (A1) and lr decay (A2) did NOT prevent it. Horizon 16 is lower overall (about 50%)
and flat. Curriculum off (A4) is the best arm and held 68-80% over 4500-7500 (one seed). Hypothesis: the success-guided sampler drifts to harder
levels as the policy improves (cur/mean_level rises, see logs) and training data / gradients concentrate on hard tiles, while the eval is uniform.
Round 2 (job 7505) tests this: curriculum off seeds 2,3 (B0,B1), baseline seed 3 (B2), uniform mix 0.5 (B3,B4; new env.sgs_uniform_mix), temperature 8 (B5),
plus per-type/level diagnostics of A0/A4 checkpoints (logs/diag_r1.log). Sandbox C1-C3 repeat curriculum off / mix 0.5 / target 0.5 to ~4k its.

## Round 2 so far (2026-12-07): curriculum off holds; clip / lr decay do not help

Success % (1024-episode evals). Round 1 (curriculum on, h=32): A0 42.2, A5 43.8, A1 (cot_clip=3) 43.4, A2 (lr decay) 45.7 at it=7500.

| run | change | 6000 | 6500 | 7000 | 7500 |
|---|---|---|---|---|---|
| A4 | curriculum off, seed 1 | 79.7 | 68.0 | 77.7 | 71.1 |
| C1 | curriculum off, seed 4 | 84.0 | 72.3 | 80.9 | 76.2 |
| C3 | sgs_target=0.5 | 82.0 | 75.0 | 80.9 | 71.1 |
| B4 | sgs_uniform_mix=0.5 | 79.3 | 64.5 | 79.7 | 68.0 |
| C2 | sgs_uniform_mix=0.5 (seed 3) | 76.6 | 61.7 | 72.7 | 66.8 |
| B5 | sgs_temperature=8 | 80.1 | 74.6 | 73.8 | - |
| B1 | curriculum off, seed 3 | at it=5500: 78.1 (slow run) | | | |

Checkpoint diagnostics at it=7500 (fresh 2 x 1024-episode evals): curriculum on A0 46.2, A5 46.8; curriculum off A4 68.6, C1 77.0.
Curriculum-off checkpoints keep stairs_down 85-93, gap 74-94, boxes 74-89, rough 75-81, tilt 11-14%; curriculum-on checkpoints lose these (stairs_down 37-53, gap 35-39, tilt 34-42%).
Model: err@32 2.94/2.90 (off) vs 3.56/3.83 (on); imagined xy drift at 32 steps 0.47/0.38 m vs 0.81/2.12 m; imagined vs real survival 0.979/0.936 and 0.991/0.926 vs 0.937/0.749 and 0.952/0.489.

Conclusion so far: the late degradation tracks the success-guided curriculum (4/4 curriculum-on runs collapse by it=7500; 2/2 diagnosed curriculum-off runs do not).
Gradient clipping and lr decay did not help. Partial mixes / flatter sampling (target 0.5, mix 0.5, temperature 8) give 67-71% at 7500 (single seeds): intermediate.
Open: matched pair D1 (curriculum on, seed 4) vs C1; more curriculum-off seeds (D2 seed 5, B0/B1 on AMD are slow); whether the curriculum acts through the replay/model data mix or directly.
Caveat: round-1 and round-2 baselines come from different machines (AMD vs sandbox); D1 gives the same-machine baseline.
