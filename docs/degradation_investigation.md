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
