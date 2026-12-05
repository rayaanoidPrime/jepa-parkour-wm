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
