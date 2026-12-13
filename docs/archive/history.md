# History (archive): superseded and background documents

> Everything here is historical; current state is `docs/HANDOFF.md`, plan `docs/ROADMAP.md`, numbers `docs/RESULTS.md`. Concatenated 2026-12-13; sections keep their original banners.

- Dip investigation rounds 1-2
- Puppeteer hierarchy design
- NeurIPS 2026 literature search
- Roadmap 2026-12-08 (superseded)
- Roadmap 2026-12-10 (superseded)


##############################################################################################################
# SECTION: Dip investigation rounds 1-2  (was docs/degradation_investigation.md)
##############################################################################################################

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


##############################################################################################################
# SECTION: Puppeteer hierarchy design  (was docs/design_puppeteer_hierarchy.md)
##############################################################################################################

> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> The hierarchy direction is on the back burner (user, 2026-12-10); its tracker checkpoint was lost with its sandbox.

# Puppeteer-style hierarchy for the Go1 tiles task (design, 2026-12-09) - NOT built yet

Source: Puppeteer (Hansen et al., arXiv 2405.18418). Read through its HTML and the repo README only (PDF unreadable), so the details
below marked [paper] are probably right but unverified; the control timestep, H_ref and the CoMic reward formula were not recovered.

## What Puppeteer does [paper]
- A **low-level tracker** (frozen after pretraining) maps (proprioception, command) -> joint actions. Its command is a reference
  (15-d: 5 body points x 3 coords) in [-1, 1]; trained on mocap-derived references with a tracking reward, ~10M steps.
- A **high-level planner** (TD-MPC2, MPPI horizon 3, 512 samples, 8 iterations) emits that command every step (k = 1, no temporal
  abstraction), trained from scratch with the task reward through the frozen tracker, <= 3M steps. Matches flat TD-MPC2 on most tasks,
  more natural gaits, worse on stairs. No evidence in the paper about late-training degradation.

## What our env already gives us (read from jpw/tgi_env.py, jpw/go1_state.py)
- The tiles env subclasses Playground's `go1_joystick.Joystick`. The observation already contains a 3-d velocity command
  `cmd(3) = (vx, vy, yaw rate)` in the proprioceptive block (state [0:48], the last 3), and `state.info["command"]` exists.
- `TilesJoystick.sample_command` returns zeros and `step` REPLACES the joystick reward by the goal reward (the joystick tracking
  reward is computed inside `super().step` and thrown away). So a command-tracking task is a small change on the same sim.
- The agent is hard-wired to 12-d joint actions: `go1_state.LAST_ACT = obs[33:45]`, `Spec.act_dim = 12`, the analytic reward uses
  `a` and `a_prev` (action-rate penalties), the decoder predicts joint state, the dynamics take the 12-d action.

## Quadruped analogue (my inference, not from the paper)
- Command = body velocity command (vx, vy, wz) in [-1, 1] (scaled to the joystick ranges), maybe + body height later.
- Tracking reward for the low level = Playground's joystick tracking terms (exp(-|v_cmd - v|^2 / sigma) for linear and yaw velocity)
  + its regularizers, termination as in the tiles env (tilt, belly, fell, left tile).

## Stages
1. **Low-level tracker (PPO, jpw/ppo.py exists, PPO P3 reached 0.818 on the goal task).** New env variant `TilesCommandJoystick`:
   `sample_command` draws (vx, vy, wz) uniformly in the joystick ranges, resampled every 3-5 s, joystick reward restored (call the
   parent reward instead of the goal reward), same terrains incl. stairs / boxes / gaps, with the heightmap in the observation
   (a blind tracker cannot do stairs). Train ~2-3k PPO iterations on all tiles, freeze. Success = tracked-velocity error < x and survival
   per tile type. Needs: new env class + PPO observation without the 5 goal features + checkpoint format.
2. **`HierEnv` wrapper:** action = 3-d command in [-1, 1]; per step: write it into `state.info["command"]` and the obs command slot,
   run the frozen low-level policy on (obs, heightmap) to get the 12-d joint action, call `env.step`. Reward = the existing goal reward
   with the joint-action penalty weights zeroed (so real and imagined rewards agree) plus a command-rate penalty. Replay stores the
   COMMAND as `act` (3-d) and the joint action as extra aux.
3. **JEPA agent with `act_dim = 3`:** the dynamics fold the frozen low-level policy into f(z, command) (it is part of the "environment");
   `check_layout` and the `a_prev` source must be relaxed (`LAST_ACT` stays the joint action in the observation but the reward's
   `a / a_prev` become commands). The decoder, ensemble, failure bank and critic are unchanged. The TD-MPC2-style MPPI planner is much
   cheaper over a 3-d action (many more samples at the same cost).
4. Arms on top: `hier_jepa` (PODS actor over commands), `hier_jepa_mppi` (planner over commands), each with the failure bank.

## Why it might help the late dip (hypothesis, untested)
The failure we see is the model + critic being over-optimistic about falls on contact-rich tiles. A command-space policy cannot exploit
joint-level model errors (the real low-level controller handles contacts against real physics), and the model only has to predict
body-level motion. It does not remove the need to know when a stair descent fails, so it may only shift the problem.

## Cost and risks
- Stage 1 alone is a new training run plus new env code (est. a day including debugging); nothing here can be verified without it.
- The low level can fail on tiles where the old agent succeeded (stones fail for every agent so far), capping the hierarchy.
- k = 1 (command every step) as in the paper; longer holds are a later variant.
- Do not start Stage 2-4 before Stage 1 passes: per-tile tracking success on stairs/boxes/climb comparable to PPO P3.

## Decision gate
Run the failure-bank arms first (`tools/arms_failurebank.py`). If the bank alone holds the peak past iteration 7,000 on two seeds, the
hierarchy is not needed for the dip and becomes a Part 2 (RGB-D) concern; if the bank only delays the dip, Stage 1 is the next build.


##############################################################################################################
# SECTION: NeurIPS 2026 literature search  (was docs/research_neurips2026_search_2026-12-12.md)
##############################################################################################################

> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> No paper in it could be confirmed as NeurIPS 2026; see HANDOFF section 12.

# NeurIPS 2026 literature search (2026-12-12): ideas worth testing for the latent-input JEPA agent

Method: three research agents searched arXiv / Hugging Face / project pages (OpenReview NeurIPS 2026 listing NOT reached; the unofficial
hongsong-wang.github.io/NeurIPS2026 page exceeded the fetch size limit). RESULT: no paper could be confirmed as NeurIPS 2026 (every arXiv page
read showed no venue line; SuperMimic is CoRL 2026 oral, DAWN is IROS 2026, Dream-MPC is ICML 2026). All numbers below come from abstract pages or
arXiv HTML summaries, not from independently checked tables unless stated. IDs resolved on arxiv.org but are unaudited.

## Candidate ideas, mapped to what we already have
| Source (arXiv, preprint) | Idea | Status in our code |
|---|---|---|
| Trust What Repeats 2611.27648 | cap each rollout's action-gradient at k x batch median; sample imagination start states by predicted gradient norm; reset to lowest predicted return | cap = ac.cot_clip (already, kappa=3). Start-state prioritisation NEW -> arm P1 (ac.start_prio) |
| LuBan 2612.08572 | soft survival weight, smooth belly-clearance penalty, PPO-initialised actor | soft termination + belly event already in goal_task.soft_termination (TGI form). PPO-init not tried |
| TGI 2611.41771 | contact-force head, terrain-query rewards/terminations, gradient cut at terrain edges | analytic soft termination already; ac.cut_eta exists (tgicut arm did not learn); force group already decoded |
| XMimic/XSoma 2611.20452 | exact foot height above terrain computed analytically, not learned | similar to wm.foot_feat patches (T2 was weak at 6k) |
| DA-LeWM 2608.18746 | inverse-dynamics head, weight 0.1 (alpha), goal head 0.1; PushT CEM success 49->93 after 1 epoch; no RL results | NOT implemented -> next candidate (I1) |
| Spectral-target latent structuring 2609.04264 | training-only Fourier aux head on physical targets at z_t and predicted z_t+1, lambda 0.1; planning-only results | NOT implemented (feet z/pos aux head variant) |
| RWM audit 2611.23118 | ensemble disagreement overconfident (4.6% coverage at 1 sigma); policy-in-the-loop checkpoint selection | audit already used in our diagnosis; calibration of unc penalty not done |
| UA-WMP 2612.04822 | feed latent disagreement into the policy features | NOT implemented |
| Trajectory-level / progress-aware curricula 2608.16164, 2611.39105 | reallocate envs by (1 - success), randomise approach direction | env.curriculum (T1) is the tile-level version; ended 0.70 |
| NablaMimic 2610.41654 | median-relative per-sample clip, window reuse | clip already; window reuse is PODS-like |

## Decision
Only one idea was both new and aimed at the diagnosed failure (imagination over-optimistic late in episodes near failure states): prioritised
imagination start states (P1). It replaced LR1 (generic cosine LR decay) in the queued AMD job. Evidence is one humanoid-tracking abstract, so P1 is
a test, not a recommendation. Next candidates if P1/D1/R1/B1/N1 do not help: I1 (inverse-dynamics head), feet aux head, disagreement as policy input.


##############################################################################################################
# SECTION: Roadmap 2026-12-08 (superseded)  (was docs/archive/roadmap_2026-12-08.md)
##############################################################################################################

> **STATUS (2026-12-13): archived roadmap.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.

# Roadmap (2026-12-08): (1) fix the late-stage dip of the JEPA agent, (2) a quadruped world model for parkour from RGB-D

Built from docs/findings.md (sections 17-20), docs/degradation_investigation.md, docs/plan_quadruped_rgbd_parkour.md and the runs of
2026-12-07/08 (docs/results/). Evidence tags: [M] measured by us (single seed unless stated; 256-episode evals swing +-10-15
points, 1,024-episode evals +-2-3), [L] read in a paper's full text, [H] hypothesis, not tested.

---------------------------------------------------------------------------------------------------------------------------

## Part 1. The late-stage dip of the JEPA agent

### 1.1 What we know

| # | Fact | Tag |
|---|---|---|
| 1 | Success peaks, then falls 30-40 points after ~5,000-9,000 iterations; same iteration range on three machines and many seeds. | [M] |
| 2 | Real episode return falls while imagined return stays flat; every world-model loss (JEPA, physics, contact) stays healthy. Nothing logged warns of it. | [M] |
| 3 | Model error is flat at 1 and 8 steps and grows only at 32 steps; the model is trained on 8-step windows, the actor on 32-step imagination. | [M] |
| 4 | Imagined survival stays ~0.97-0.98 while real survival of the same policy falls (E4: 0.90 -> 0.82 -> 0.76 at it 3500/7000/7500; C1L: 0.86 -> 0.51). The model does not predict the tilt/belly terminations the policy runs into. | [M] |
| 5 | The plain-state agent shows the same signature at eta 0.1 (imagined 0.966 vs real 0.887) and not at eta 0.05 (0.989 vs 0.988); eta 0.05 holds 0.79-0.86 through 12k iterations. | [M] |
| 6 | Per-sample actor gradients are heavy-tailed (p99.9/median 100-700) and two batches' actor gradients are uncorrelated (cos ~0). | [M] |
| 7 | Curriculum on: 4/4 runs end at 42-46% at it=7500; curriculum off: 68-77% (3/3 held) but E4 (off) still dipped 0.72 -> 0.61 by it=8000. So the curriculum accelerates the dip but is not the whole cause. | [M] |
| 8 | Did NOT help: element-wise or per-sample cotangent clip (alone), lower actor lr, lr decay, horizon 16, 300-step replay, wm.pred_horizon=32 (prevents learning), imagination noise (delays only). Slowed: 16 world-model updates, ensemble penalty + latent noise (milder, peak lower). | [M] |
| 9 | Methods that avoid the dip in the literature: TGI (Muon, lr decay, gradient cut at poorly supported touchdowns, WM refit on a 200-step buffer) [L]; NablaMimic (per-sample cotangent clip AND PODS-style bounded update together; without both every seed collapsed) [L]. | [L] |
| 10 | Our plain-state agent with exactly that pair (clip kappa 3 + PODS, fixed-radian step eta) is stable at eta 0.05; JEPA agent still uses Adam on raw gradients. | [M] |

### 1.2 Causal model (what the evidence supports)

The actor is trained on 32-step analytic gradients through a model that is only supervised for 8 steps. Steps 9-32 are
extrapolation. As the policy improves it moves to states where long-horizon rollouts are wrong in a direction that
looks good (the model keeps predicting survival), so the actor gradient points into the model's blind spot. Because the
gradient is heavy-tailed and noise-dominated near the optimum, a step-size-normalising optimiser (Adam) takes large noisy
steps and finds the blind spot; a bounded trust-region step (PODS eta 0.05) does not. The curriculum shifts the state
distribution toward hard tiles where the blind spot is wider, which is why it speeds the dip up. [H, consistent with
facts 3-8 and 10; the causal link is not yet tested on the JEPA agent.]

What would falsify it: JEPA + PODS(eta 0.05) + clip still dips with the same imagined-vs-real survival gap; or the plain-state
agent at eta 0.05 begins to dip when run past 20k iterations.

### 1.3 Experiments (from scratch, curriculum off, `wm.ens=4 unc=1.0 latent_noise=0.02 wm.pred_horizon=8`, 12k iterations)

Decision metric: dip D = (best success over it<=6000) - (mean success over it 9000-12000), 1,024-episode evals every 1,000
iterations; "fixed" means D <= 0.05 on both seeds AND imagined-minus-real survival <= 0.03 at it=12000. Two seeds per arm
(seed 7 and a new seed; E4 gives a third curriculum-off JEPA control up to 8,000). Same-machine controls only.

| arm | change vs control | tests |
|---|---|---|
| J0 | control (E4 config, extended to 12k) | reproduces the dip without curriculum |
| J1 | J0 + PODS actor update (`ac.pods_eta=0.05, pods_steps=4`) + `ac.cot_clip=3` | main hypothesis: bounded update + clipped cotangent |
| J2 | J1 + eta 0.1 | dose check: should show the gap/dip like the plain-state eta 0.1 run |
| J3 | J0 + termination-focused fix: cont-head loss reweighting on tilt/belly + imagined-survival penalty from ensemble disagreement on the cont head | tests fact 4 directly |
| J4 | J1 + WM refit on recent data (replay_capacity ~300-500 steps/env, TGI) | stale-model contribution |
Implementation needed: port PODS into `jpw/agent.py` (reuse `ac_update` from `jpw/mimic.py`; the JEPA actor acts on z instead of state);
log imagined-vs-real survival online every 500 iterations (reuse `diagnose.py` IMAGINE as a fast 128-env probe) so the dip is visible
in the training log before the eval drops.
Order: J1 first (answers the main question), J0 extension in parallel, then J2/J3/J4 only if J1 works or fails informatively.
Compute: JEPA ~5.5 h per 8k iterations per run; sandbox runs 3-4 in parallel at XLA fraction 0.2; AMD 2 GPUs.

### 1.4 Decision tree

- J1 fixes it (D <= 0.05, gap small) -> adopt as default; run J2 as the dose confirmation; 3-seed replication -> "fix confirmed".
- J1 helps but gap remains -> add J3/J4 stacked; report which component matters.
- J1 does not help -> the update rule is not the cause; the plain-state agent differs in the model (explicit state, no latent) not the optimiser. Then Part 1 becomes
  "which JEPA component creates the blind spot": ablations from Phase 5 (ensemble 1, SIGReg, shrunken decoder, 2-6 step loss, model-only warmup) each against J0.
- Always: if eta 0.05 plain-state also dips beyond 20k iterations, the cause is general to analytic-gradient imagination and the fix is a model refit + conservative checkpoint selection.
Cheap safeguards regardless of cause: keep EMA/best checkpoint by 1,024-episode eval; stop when imagined-minus-real survival exceeds 0.05.

Status: E1/E4 diagnoses (AMD job 7563) in progress; E4 done (fact 4).

---------------------------------------------------------------------------------------------------------------------------

## Part 2. A quadruped world model that generalizes and does parkour from RGB-D

### 2.1 Position today
- Privileged-heightmap agents reach ~0.8 on Go1Tiles with two different recipes: plain-state PODS agent (`mimic_eta0.05`, 0.79-0.86, ~2.3 h) and model-free PPO (0.818, ~1.9 h, 221M steps). [M]
- Both fail stepping stones (0.02-0.04) and are mid on climb_up (0.71-0.78); the world model solves gaps far better than PPO (0.96 vs 0.48). [M]
- JEPA agent: ~0.7-0.8, 5.5 h, late dip (Part 1). Literature has no analytic-gradient legged policy through a learned JEPA model and no JEPA vision-parkour [L].
- Standard vision recipe: privileged teacher -> depth student via DAgger (CNN + GRU, ~10 Hz) [L].

### 2.2 Architecture decision
Two-track, so that the goal does not wait on the JEPA question:
1. **Control track (plain-state PODS agent)**: the policy-training engine; teacher for all later stages.
2. **Perception/world-model track (JEPA)**: the latent lives on the depth side (encoder grounded to the state/heightmap latent, PSG-JEPA style); dynamics may be explicit state until Part 1 is closed. If J1 makes the JEPA agent match the plain-state agent, merge the tracks (latent dynamics + analytic gradients).

### 2.3 Phases with gates (each gate is a pass/fail on a fixed held-out tile set, 3 seeds before it counts)

**Phase 0 - baseline closed (mostly done).** Defaults `train.agent=mimic ac.pods_eta=0.05 env.curriculum=false ac.cot_clip=3.0`; PPO reference 0.818. Open: 3-seed replication of eta 0.05/0.1 (deferred), E1/E4 diagnoses.
Gate: mean over 3 seeds within the single-seed range (0.79-0.86) and PPO at matched wall-clock within error.

**Phase 1 - agile skills from reward only.** Targets: stepping stones (0.04), climb_up (0.78), gap for PPO (0.48, only if PPO stays the teacher), stairs_down for mimic (0.86).
Levers (from 2309.05665 / 2306.14874): soft-penetrable-obstacle pre-training, edge-clearance penalty, foot-impact termination, energy term, velocity-scaled penetration penalty; raise the stones data share above 5%; finer terrain input (0.05 m) for stones; new tiles (hurdle, higher box, wider gap).
First step: diagnose stones failures (where do episodes end? foot-hole vs tilt vs timeout) on `mimic_eta0.05` and PPO checkpoints.
Gate: held-out per-skill success >= 0.7 on stones and climb_up, no regression > 0.05 elsewhere. If stones stay ~0 with the shaping tricks, add a stones-specific foothold reward.

**Phase 2 - heightmap to depth.** Ray-march depth from our heightfield in JAX (measure throughput first); noise model (Gaussian, edge dropout, latency, pose jitter).
(a) Teacher-student: DAgger a CNN+GRU depth student from the Phase-1 teacher. (b) Depth encoder trained to match the heightmap latent inside the world model; imagination training unchanged.
RGB deferred; depth first, RGB adds appearance only.
Gate: depth student >= 90% of teacher success on the held-out set, and depth world-model error within 20% of the heightmap model at 8 and 32 steps.

**Phase 3 - generalization.** Held-out terrain generator/agent never sees; separate validation set for checkpoint selection; coding-agent terrain generator over a fixed primitive library with validity filter and scripted-policy check, 50% rehearsal; compare curricula with 5 seeds.
Gate: success on unseen tile families >= 0.6 of seen-family success; generated terrains do not outrun the model (gate on model error).

**Phase 4 - gait quality (optional)**: energy penalty first; one small AMP term only if gaits stay jittery.

**Phase 5 - JEPA research track**: runs inside Part 1 (J1-J4) then ablations (ens 1, SIGReg, shrunk decoder, 2-6 step loss, model-only warmup).

### 2.4 Cross-cutting rules
- Decisions from 1,024-episode evals and >= 3 seeds; single 256-episode evals are for monitoring only.
- Every run gets a descriptive name (e.g. `mimic_eta0.05_seed2`, `jepa_pods0.05_seed7`) and its checkpoint goes to HF the same day; one-line prediction written before each run, compared on success/velocity and not total reward.
- Log the imagined-vs-real survival gap in every training run.
- Order of work now: (1) finish E1 diagnosis, (2) implement and launch J1 + J0 extension, (3) stones failure diagnosis on the sandbox in parallel, (4) Phase 1 levers one at a time against the mimic_eta0.05 default.

### 2.5 Risks
- Horizon 32 exceeds every JEPA setup in the literature; contact-rich analytic gradients are untested in JEPA work [L].
- Depth sim-to-real gap and rendering throughput dominate cost.
- Generated terrain can be made easy; the held-out set and evaluator are frozen.
- Our fix hypothesis (1.2) rests on correlations from 3-4 runs; J1/J2 are the real test.

---------------------------------------------------------------------------------------------------------------------------

## Addendum (2026-12-08): what three further research passes changed in Part 1

Sources: three subagent reports (JEPA/latent WM papers; model exploitation under analytic gradients; blogs/issues/reviews, which found
almost no non-paper material). Tags as above; many papers were read only in sections, not every page.

New or sharpened points
- Our imagined termination is already analytic: `Agent._rollout` calls `gr.reward(...)`, which computes the done flag from the DECODED
  physical state (`goal_task.terms`); the learned continue head is only an auxiliary. So "survival 0.97 imagined vs 0.65-0.75 real"
  means the decoded gravity/height are not accurate enough near the tilt/belly thresholds at 16-32 steps (decoded gravity err@32 1.7 -> 3.0).
  The cheap discriminating test suggested by the literature (analytic termination) is therefore already in place and the dip persists. [M + code]
- 1- and 8-step error is not a health indicator (2610.19375: r=-0.01 between one-step error and control quality over 15 checkpoints; RWM audit
  2611.23118: 13 of 18 models with better 1/8-step error gave failing policies). Monitor 32-step decoded-state error and imagined-vs-real survival. [V]
- SuperMimic/TGI use the same 8-step window vs H=32 imagination and report no dip, so the window mismatch alone cannot be the cause; what they
  add: per-sample median-relative cotangent clip + bounded step (Mimic), small FIFO replay (SuperMimic 1000 steps/env, TGI 200; ours 2000),
  collection action noise, gradient cut at touchdown, Muon + lr decay. [V]
- Ensemble disagreement ranks rollout error well (Spearman 0.90) but is badly under-scaled (4.6% 1-sigma coverage vs 68%); the penalty at
  lambda=1 may be too weak late (RWM audit). [V]
- JEPA-specific risks: residual latent dynamics with LayerNorm has Lipschitz constant > 1, errors grow like L^H (JEPA-WMs App. D);
  our LN-latent + EMA + VICReg is the pre-LeWM recipe whose final LayerNorm LeWM says blocks the anti-collapse objective. [V]
- No paper reports a late peak-then-decline with healthy model loss for first-order imagination training on legged robots, and none studies
  conservative (pessimistic) termination under analytic gradients. [absence, not exhaustive]

Revised experiment order for Part 1 (after J1; J0 dropped, E4 is the control)
1. J1 (running): bounded PODS step + cotangent clip. Log 32-step decoded-state error and imagined-vs-real survival.
2. If the dip remains: J5 contraction/spectral norm on the latent dynamics (new, from JEPA-WMs) and J6 JEPA with the plain-state 8-step
   open-loop state loss (isolates the JEPA objective). Run as a pair with "mimic + latent bottleneck".
3. J4 refit on recent data (replay 300-1000 steps/env, noisy collection) - earlier replay=300 test alone did not help (45.6 vs 47.9), so only in combination.
4. J7 gradient cut at model-error / near-threshold events (TGI), and a calibrated, larger ensemble penalty.
5. J3 termination-focused fixes are demoted: termination is analytic here; instead improve decoded gravity/height accuracy at the thresholds
   (loss weight on tilt/height error, hard-example weighting).
6. Horizon sweep H in {16, 24, 32} only as a sanity check (TGI: H=32 best).

---------------------------------------------------------------------------------------------------------------------------

## Revision 2 (2026-12-09): Part 1 after the first round of arms

Results so far (curriculum off, bounded PODS step 0.05 + clip 3 unless noted; 1,024-episode evals; single seeds except J1/noens)
- J1 (JEPA + PODS + clip), seeds 7/8: peaks 0.70/0.75 at it=3000, collapse to 0.35/0.29 at it=9000. FAILED.
- J4 (+ replay 500): 0.63 -> 0.36 by it=5000. FAILED.   J6 (phys_coef=5): 0.60 -> 0.08 at it=7000. FAILED.
- No ensemble / penalty / noise, seeds 7/8: 0.63 -> 0.39 and 0.68 -> ~0.55. FAILED (seed 8 milder).
- Diagnoses (J1 seed 7): (i) the early-window survival gap is absent at the peak and opens later (0.965 imagined vs 0.656 real at it=9000);
  (ii) per tile and deep into the episode the model is already over-optimistic at the peak on stairs, boxes, rough, stones, climbs
  (it=3000, t0=128: stairs_up 0.83 imagined vs 0.56 real), and the optimism spreads to earlier windows and to flat/slopes as the policy degrades.
Corrections to earlier text: the bounded step does NOT remove the exploitation signature on the JEPA agent, and window metrics from episode starts
alone cannot see the failure (use `jpw.diagnose --late`).

Plan from here (each arm: curriculum off, PODS 0.05 + clip 3, written prediction, 2 seeds before any claim; pass = peak-to-(9k-12k mean) drop <= 0.05
and late imagined-vs-real survival gap <= 0.03 per tile type at depth)
1. Running now: `jepa_pods0.05_done5_seed7` (windows ending in a fall weighted 6x; targets the model's optimism near falls) and
   `jepa_pods0.05_nojepaloss_seed7` (component ablation: latent-prediction loss off, latent trained by the decoded-state/reward/contact heads + VICReg).
2. Next component ablations (new code or flags, in order): no VICReg/EMA target; no decoder gradient into the dynamics; contraction (spectral norm) on the
   latent dynamics; plain-state agent with an encoder in front. Decision rule: if the no-JEPA-loss arm holds, the objective is the culprit; if not, test the latent itself.
3. Training-data fix aimed at the diagnosis: imagination/model windows from deep in the episode and hard tiles (stairs, boxes, rough, stones, climbs); per-tile model-error logging.
4. Clean control: JEPA without PODS on this machine with the same eval protocol (J0 was dropped; E4 on AMD is the only control, 256-episode evals).
5. Fallback if no JEPA variant holds by the end of this round: plain-state PODS agent (mimic_eta0.05) as the control engine, latent only on the depth side.
Part 2 (RGB-D quadruped): unchanged except Phase 1 (stones, climb_up) is blocked behind Part 1 only for the JEPA track; the plain-state track can start it.


##############################################################################################################
# SECTION: Roadmap 2026-12-10 (superseded)  (was docs/archive/roadmap_2026-12-10.md)
##############################################################################################################

> **STATUS (2026-12-13): archived roadmap.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> Its experiment list (X1-X5, S1) was run only partly (X1, X2 failed); the control/ladder/round-2 arms are not in it.

# Roadmap (2026-12-10, revised): beat the baselines with a trained policy, then RGB-D

Supersedes docs/roadmap_2026-12-08.md (kept for history). Decisions by the user on 2026-12-10:
- **The goal is a JEPA-model-trained policy that beats PPO and the mimic (NablaMimic/PODS) agents.** The late-training dip is no longer a goal in itself.
- **Constraints:** we train a policy (no CEM / MPPI / MPC planners), no physical-state world model (TGI-style) for now.
- **Run policy:** every run goes to 6k iterations (no early kill rule); one seed per arm; **no second seed until the first seed does well** (defined in 4.3).
- **Storage:** one overwritten `ckpt_latest` + `ckpt_best` per run (`train.ckpt_overwrite=true`), synced to a private HF repo; weak arms' checkpoints deleted, logs kept.

Evidence tags: [M] measured by us, [L] read in a paper (all 22 papers are in Downloads/jepa_parkour_papers, with .txt extractions), [I] my inference from a paper, [H] hypothesis.
Eval noise: 256 episodes = +-10-15 points, 1,024 episodes = +-2-3.

---------------------------------------------------------------------------------------------------------------------------

## 1. Target

| Baseline (privileged heightmap, single seed, 256-ep evals) [M] | Success | Its to peak | Wall-clock | Weak tiles |
|---|---|---|---|---|
| PPO, curriculum on (P3) | 0.818 | ~4,000 | ~1.9 h, 221M steps | stones .02, gap .48, climb_up .71 |
| mimic eta 0.05 (R2) | 0.79-0.86 | ~3,000 to 0.77, 6,000 to 0.82 | ~2.3 h | stones .04, climb_up .78, stairs_down .86 |
| mimic eta 0.1 (M1) | 0.859 at it 5,500 | - | - | its R4 variant ended at 0.69 |

Our best JEPA so far: **0.799 at it 3000** (`jepa_pods0.05_noauxheads_noema_seed7`, AMD, 1,024 eps), then slid to 0.435 by it 9000; others peaked 0.70-0.75 [M].
For scale: TGI reports 91.0% (Newton) / 81.6% (PhysX) goals reached on ANYmal-D vs PPO 81.2 / 76.4, after 30k iterations [L]; not the same task.

**Win condition:** on held-out terrain (an `env.terrain_seed` never used for training or selection), 1,024 episodes, mean of the last 3 evals of a 6k-iteration run:
**>= 0.86 on two seeds**, or **>= 0.82 on two seeds and better than both baselines on stones**. Baselines are re-measured with the same protocol (Phase A); if they differ from the table by more than 0.03 the bar moves to the re-measured numbers.

## 2. What the 22 papers say we are probably doing wrong

The model is not buggy: it already trains on its own 8-step rollouts (verified in `wm_loss`), the latent is not collapsed (std ~0.99), and an ensemble penalty exists. The risk is that our setup sits outside every regime the papers show working. [L]/[I]

| # | Finding | Source | Consequence for us |
|---|---|---|---|
| 1 | Every JEPA paper uses a sampling planner with 3-6 step horizons and replanning, or a frozen encoder; gradient use is "future work" (V-JEPA 2) or fails (DINO-WM CEM 0.86 vs gradient 0.28; LeWM 96 vs 26). | DINO-WM, LeWM, V-JEPA 2, JEPA-WMs | Our 32-step analytic-gradient actor is the most exploitable consumer of a model. |
| 2 | Reward/termination from a decoded state has no precedent; decoder gradients into the predictor hurt (0.92 -> 0.80). | DINO-WM, LeWM | The decoder is a second channel the actor can exploit. |
| 3 | Train 8 steps / imagine 32: only the 8-step regime is validated for damping error growth; error compounds as L^H. | RWM audit, JEPA-WMs | Horizon mismatch. Tried before: `wm.pred_horizon=32` prevented learning, imagination 16 alone did not help [M]; matched 16/16 is untested. |
| 4 | One-step error does not predict control quality (r = -0.01); a trusted policy run inside the model does. | One-step-error paper, RWM audit | We need a reference-policy gate, not losses. |
| 5 | A model trained without falls almost never imagines one (<= 0.2% of imagined episodes); failed policies' imagined states sit 6.6-7.9x further from data; ensemble spread is far too small (1-sigma coverage 4.6% vs 68%). | RWM audit | Our optimism pattern. Recalibrate the ensemble; keep fall data. |
| 6 | Value-shaped, frozen encoder + hindsight goal-conditioned critic + practice rounds; the cost, not the predictor, decided success. | PlayWM (article, Push-T) | Dropped by the user (2026-12-10); kept here for reference. Its own regression policy alone solves 3/500; planning carried the score. |
| 7 | Parkour recipes: soft penetrable obstacles (climb/leap 0% without them), 5 cm foot-edge clearance penalty, privileged teacher -> DAgger depth student. | Robot Parkour, Extreme Parkour | Targets stones and climb_up; the later RGB-D phase. |
| 8 | TGI/NablaMimic stabilisers: Muon + lr decay 4x->1x, policy EMA, action noise 0.1-0.2, mirror loss; TGI scale ~0.23B steps vs our ~8M in a 4k-it run. | TGI, NablaMimic | Several are absent or default-off in our code (no Muon, no mirror loss, `lr_decay_iters=0`, `ac.ema=0`). |
| 9 | Horizon disagreement: TGI finds H=32 best, NablaMimic H=64 best (16 diverges), chunk-wise MBPO 2-4 chunked steps. | TGI, NablaMimic, MBPO | Shorter is not automatically safer; keep 32 as one arm option. |

## 3. Phase A - infrastructure, fair baselines, diagnostics (do first, no JEPA runs)

1. **Sandbox**: built (`/marimo/ve5`, repo at `/marimo/jpw-repo`) via `tools/sandbox_setup.sh`; launches via `tools/run_detached.sh`; HF token on the sandbox only with the user's approval (granted 2026-12-10; mode 600; delete after).
2. **Baselines on AMD (`iisc_amd`)**: PPO P3 recipe (4,500 its) and `mimic_eta0.05` to 6,000 its, then `jpw.eval` on the validation and test terrain seeds. Started only on the user's go. Old checkpoints are gone, so this is required for a fair bar.
3. **Diagnostic tooling (code only, no GPU)** logged for every run from now on:
   - reference-policy gate: run a fixed good policy inside the model and compare imagined vs real survival per tile type (the RWM audit's best predictor);
   - termination recall on real falls and calibration per tile;
   - open-loop decoded-state error at 1 / 8 / 32 steps on held-out real rollouts under the current policy;
   - ensemble disagreement vs true error by horizon (rank correlation and coverage).
4. **Held-out protocol**: `tools/select_checkpoint.py` (selection on terrain seed 1), final number on a third seed; `tools/summarize_evals.py` for windowed summaries.

## 4. Phase B - experiments (budget: 8 JEPA runs, 6k its each, 3 in parallel per GPU at XLA fraction 0.3)

### 4.1 Rules
- One factor per arm; a written prediction before each run; per-tile table after each.
- First seed only (seed 7). **A second seed is run only for an arm whose first seed "does well" (4.3).** Never earlier.
- No early kill: every run goes to 6k its. Report windowed (last-3) numbers, never a single eval.
- Cap: 8 runs total (5 planned, 3 spare for follow-ups). If the cap is reached without a win, stop and report.

### 4.2 Experiment list

The existing flat JEPA agent, changing one factor at a time. No separate matched-control run (user decision 2026-12-10): arms are compared with our earlier results (peaks 0.70-0.80, mixed machines/protocols), so differences under ~0.05 are not conclusive. Base stack: `tools/arms_failurebank.py` BASE flags (curriculum off, PODS 0.05, clip 3, ens 4, unc 1.0, `train.ckpt_overwrite=true`).

| ID | Arm (descriptive run name) | Factor changed | Flags / code | Prediction | Batch |
|---|---|---|---|---|---|
| X1 | `jepa_horizon16matched_seed7` | training window and imagination both 16 | `wm.pred_horizon=16 ac.horizon=16` (existing) | smoother late curve; peak not clearly higher than our earlier 0.70-0.80 | 1 |
| X2 | `jepa_decoder_stopgrad_seed7` | decoder trained on detached latents; it can no longer reshape the dynamics | new flag `wm.phys_stopgrad` | smaller imagined/real survival gap; may lose state detail (PSG-JEPA gap) | 1 |
| X3 | `jepa_contstopgrad_riskhead_seed7` | continue probability a constant weight in the actor loss (no gradient through the head) + risk-horizon head ("fall within k=10 steps", k labels before each fall) | `ac.learned_cont` + new `ac.cont_stopgrad`, `wm.risk_k` | fewer optimistic falls on stairs/boxes; higher peak | 2 |
| X4 | `jepa_footedge_clearance_seed7` | 5 cm foot-edge clearance penalty in the goal reward (Extreme Parkour) | new reward term | stones above 0.05 and climb_up improved | 2 |
| S1 | `jepa_stack_winners_seed7` | combination of the arms that improved on the earlier results | from results | highest of the list | 3 |

Backlog (not budgeted; run only if a result above points at them): Muon + lr decay 4x->1x + policy EMA 0.995 + action noise 0.1-0.2 (TGI/NablaMimic stabilisers, one bundle); mirror/symmetry loss; curriculum on (success-guided, TGI/ACP style); dropout 0.1 in the dynamics (LeWM: 78 -> 96); soft penetrable obstacles for climb_up; stones data share 0.15; per-horizon ensemble recalibration with independent heads (RWM audit); old-policy/perturbed envs to keep falls in the buffer; hierarchy arm (JEPA commanding the frozen PPO tracker; needs a tracker retrain, about 30-50 min); finer foothold-level terrain patches (`wm.foot_feat`) for stones.

### 4.3 When does the first seed "do well"?
Last-3 mean >= 0.74 on the held-out terrain eval (within ~0.08 of the baseline range), 1,024 episodes. Only then is a second seed run, and only for that arm. The win condition (section 1) needs two seeds.

### 4.4 Order
Batch 1: X1, X2 (2 runs in parallel, ~4-5 h each, to be replaced by measured timing). Batch 2: X3, X4. Batch 3: S1 and follow-ups. After each batch: windowed summary, held-out selection, per-tile table, then decide the next batch.

## 5. Phase C - RGB-D (after a win condition is met)

Same environment and tiles, heightmap replaced by simulated depth so only perception changes.
1. Ray-marched depth from the heightfield in JAX; throughput measurement; noise model (Gaussian, edge dropout, latency 0.2-0.26 s as in Robot Parkour, pose jitter).
2. DAgger a CNN+GRU depth student from the Phase-B teacher; depth encoder grounded to the heightmap latent. Gate: depth student >= 90% of the heightmap agent on held-out terrain; depth-model 8- and 32-step error within 20% of the heightmap model.
3. Generalisation to unseen tile families (frozen validation set), then gait quality.
Optional scoping with no GPU budget while Phase B runs: rendering feasibility, multi-resolution/memory perception (ANYmal Parkour).

## 6. Rules
- Judge by windowed, held-out, 1,024-episode numbers; monitoring evals (256 eps) are not evidence.
- Descriptive run names (as in the tables); logs and results in `docs/results/`; commit after each batch.
- Poll reports as a table with the roadmap stage; one seed per arm; stagger launches (asset-clone race); XLA fraction 0.3 per JEPA run.
- Never commit sandbox tokens; the HF token lives only on the sandbox (mode 600) and is deleted afterwards.

## 7. Risks
- JEPA may stay below 0.82 whatever we do; stones is the main route to a defensible win.
- Baselines may re-measure differently on held-out terrain; the bar then moves.
- Sandboxes are ephemeral (four lost): HF sync and clone-from-GitHub setup are the mitigation.
- The reference-policy gate and recalibrated ensemble may show the model is the limit, not the policy update.
