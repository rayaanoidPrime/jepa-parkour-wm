> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> **Warning:** evaluation numbers in sections 11-16 (and earlier evals) were produced by a biased eval loop fixed in commit `415516a`; see HANDOFF section 11. Some causal explanations in sections 17-18 were later contradicted by failed fixes.

# Findings from the exploration phase

> **Note (repo cleanup).** This document is the history. The code it names for setups that are no longer in the tree
> (the corridor `Go1Parkour` env and its presets, the deployable student actor, rollout export, `ac.cot_clip` /
> `ac.pods_*`, `env.hmap_step`, `env.goal_max_speed`, the diag / bench / exp scripts) lives at git tag `pre-cleanup`.
> The big-run code is `python -m jpw.train --preset tiles` (see README.md).
> Also: before the cleanup `jpw.eval` started the *first* episode of every env on a tile drawn from the training prior,
> ignoring `--types / --levels`; with `--episodes` equal to `--num-envs` (the stones / gap probes) the type restriction
> therefore did not apply, and the per-type counts in the evals above are prior-weighted for that first batch.
> The per-type success rates themselves are still right (they are counted per finished tile). Fixed in the cleanup.

Everything learned before the large parkour run, from two autonomous exploration windows. Numbers come from
short runs on one MI300X unless stated; flat-terrain comparisons are 1-2 seeds and the parkour goal-task results are
a single seed, and single evals are noisy (the same checkpoint varied by 10-45% in episode length), so read them as
strong hints, not proof. No large run has been launched.

## TL;DR

1. **Playground's Go1 reward is clipped at 0.** For an untrained policy it is exactly 0 on 99.7% of steps. A
   world-model learner (learned reward head / analytic gradients) then gets no signal. This is why the first
   100M-step parkour run learned nothing. Unclipped reward + a per-step alive bonus (0.05) was the biggest win.
2. **What works on flat Go1 so far** (flat-terrain survival + a positive task reward early in training):
   unclipped reward, alive bonus 0.05, fixed action noise 0.1 with no entropy bonus, decoder heads that decode
   the exact physical state from the JEPA latent with the reward and termination computed by formula, and
   stabilisers (EMA actor, cosine LR decay, element-wise gradient clip).
3. **Not solved:** the gait. Velocity tracking never improves (about 24% of its maximum) and the penalties grow;
   the model-gap diagnostic shows the imagined penalties are 3-8x too small, so the actor drifts to jerky,
   energetic motion.
4. **The terrain-grounded goal-reaching agent (TGI-ANYmal style) works on our parkour course.** Single seed, 1 GPU,
   46 minutes of training (4000 iterations, 8.2M env steps): **80% goal success** (within 0.5 m of a goal 2.5-3.5 m
   ahead at the 8 s limit; 99% on flat goals, 69-76% across obstacles), and **82-97% on three held-out courses** it never
   trained on. 78% was reached after about 2000 iterations (about 23 minutes). **Domain randomisation is essential:** the
   same policy trained without it collapses to 0% (falls in about 45 steps) under randomised physics, while the one trained
   with randomisation + 1 cm heightmap noise (g4) reaches 84% clean and keeps 66-92% under randomised physics and 2 cm
   heightmap noise. See findings 11-13.
5. **Speed:** about 0.69 s per iteration at 1024 envs on one GPU; two GPUs with twice the envs and batch cost the same
   per iteration (tested, replicas in sync), so a 20k-iteration run is about 3.8 h. XLA Triton GEMM must be off on this
   ROCm stack (it produces NaNs) and that costs nothing.
6. **Still missing for the full plan:** a deployable actor (proprioception + depth, no privileged heightmap / state),
   a success-guided curriculum, harder / more varied terrain (stepping stones, higher stairs), multiple seeds.

## What was built (code map)

| piece | where |
|---|---|
| JEPA world model, actor, critic, heads | `jpw/models.py`, `jpw/agent.py` |
| Replay with heightmap / contact / aux (pose, feet) | `jpw/replay.py` |
| Unclipped Go1 reward + alive bonus | `jpw/go1_reward.py` (`env.unclipped_reward`, `env.alive_bonus`) |
| Decoder heads + analytic reward / termination | `jpw/go1_state.py`, `wm.decode_state`, `ac.analytic_reward` |
| Stabilisers (EMA actor, LR decay, element-wise clip, beta2) | `ac.ema`, `train.lr_decay_iters`, `ac.grad_clip_value`, `ac.beta2` |
| Fixed action noise | `ac.fixed_std` (set `ac.ent_coef=0` with it) |
| Go1 parkour env: procedural stairs / boxes / gaps hfield, heightmap obs | `jpw/parkour.py` |
| Goal-reaching task (AME2 reward, pose integration, goal features) | `jpw/goal_task.py`, `env.goal_task`, `env.episode_length=400` |
| TGI terrain grid (11 types x 10 levels, 8 m tiles, Go1-scaled), `TerrainField` lookups | `jpw/terrain_grid.py` |
| Go1Tiles env: goals at random bearings, per-episode respawn (`FreshAutoReset`), tile-exit / fall termination | `jpw/tgi_env.py` (`env.name=Go1Tiles`) |
| Success-guided terrain curriculum (TGI's sampler) | `jpw/curriculum.py`, `env.sgs_*` |
| Domain randomisation + heightmap noise | `jpw/randomize.py`, `env.domain_randomization`, `env.hmap_noise` |
| Multi-GPU data parallel | `jpw/parallel.py`, `train.num_devices` |
| Rollout export, full checkpoints, resume, eval | `jpw/export.py`, `jpw/checkpoint.py`, `jpw/eval.py` |
| Diagnostics | `scripts/diag_reward.py`, `diag_mjx.py`, `diag_std.py`, `diag_gap.py`, `bench.py` |
| Experiment jobs | `slurm/exp_*.sbatch`, `slurm/bench_*.sbatch`, `slurm/diag*.sbatch` |

## Findings, in order of importance

### 1. The reward clip (root cause of the failed 100M parkour run)
`diag_reward.py`: Playground returns `clip(sum(terms) * dt, 0, 1e4)`. On a random policy the clipped reward is 0
on 99.7% of steps (mean +0.00002); the unclipped reward has mean -0.091 and range -0.69..+0.02. The clip is
harmless for a standing robot (3.8% zeros), which is why PPO survives it. The first 100M-step parkour run
(old recipe) ended with eval episodes of 69 steps, 0.96 m progress, 0% success.

### 2. Alive bonus
Unclipped reward with no bonus: the policy learns to terminate (episode length 10). Bonus 0.05: length 849-935;
bonus 0.10: 298-552 (noisy). Use 0.05 as the starting point.

### 3. Fixed action noise
The learned std was already small (0.167 after 12k updates, 0.105 after 48k), so I predicted fixed noise would
change nothing. Wrong: fixed std 0.1 / 0.2 with `ent_coef=0` reached full 1000-step survival and the best task
reward of the learned-std family (about -0.004 vs best -0.0095), but unstable across checkpoints
(F0: 28 / 47 / 1000 steps, F1: 816 / 1000 / 29).

### 4. Decoder heads + analytic reward (same privileged observations in both arms, 2 seeds)
Eval episode length (of 1000) at 12k / 24k / 24.5k updates:

| arm | 12k | 24k | final |
|---|---|---|---|
| G seed 0 (decoder + analytic reward) | 1000 | 861 | 665 |
| G seed 1 | 951 | 798 | 966 |
| B seed 0 (learned reward / continue heads) | 21 | 68 | 991 |
| B seed 1 | 11 | 657 | 73 |

G survives far more reliably (mean 874 vs 304 steps; wins 5 of 6 pairings) and gave the first positive task
rewards (+0.017 and +0.006 per step at 12k updates; standing still is +0.013). Task reward then drifts to
-0.003..-0.010 by 24k updates. Decoder rollout error after 8 open-loop steps: linvel about 0.05 m/s, gravity about
0.02, joint pos about 0.05 rad; high-frequency quantities are poor even at step 1 (joint vel 1.6 rad/s, gyro 0.36,
actuator force 1.6).

### 5. Stabilisers (EMA 0.995, cosine LR decay to 0.1x, element-wise clip 0.1, Adam beta2 0.95), EMA actor evaluated
S seed 0: 1000 / 1000 / 967, S seed 1: 993 / 934 / 920 (G without them: min 665). Raw vs EMA at the final
checkpoint: 816 vs 967 and 877 vs 920. Task reward unchanged (about -0.007): they fix falling, not the gait.

### 6. Why the gait does not improve
- Per-term breakdown (S seed 0, 12k updates -> final): tracking_lin_vel +0.0048 -> +0.0047 (flat), energy -0.0010 ->
  -0.0065, feet_clearance -0.0048 -> -0.0079, orientation -0.0005 -> -0.0029, body roll/pitch rate -0.0005 -> -0.0027.
  The policy moves more without tracking better.
- `diag_gap.py` (imagined vs real reward of the same policy from the same start states): tracking terms agree
  (imagined +0.0035 vs real +0.0032), but the imagined penalties are far too small: energy -0.0012 vs -0.0068,
  ang_vel_xy -0.0004 vs -0.0030, feet_slip -0.0004 vs -0.0023, orientation -0.0010 vs -0.0028. Explanation: a
  deterministic model / decoder regresses to the mean on noisy high-frequency quantities, so squared penalties
  built on them are underestimated and the actor exploits that (hypothesis consistent with all data, not proven).
- Fix designed into `jpw/goal_task.py`: build penalties from smooth, well-predicted quantities (PD-law torque from
  decoded joint positions + the known action, joint velocity from finite differences of joint positions, roll/pitch
  rate from finite differences of the gravity direction).
- Also untested: action-rate weight (TGI-G1 uses -0.1, Playground -0.01), Muon.

### 7. Update vs data ratio (flat, clipped reward, so all weak; useful for speed only)
Same number of updates with 11x less simulator data (2 steps per iteration instead of 24) was no worse and 35%
faster. Updates cost about 60 ms per (world-model + actor) step; more updates per sample did not help by
themselves.

### 8. Speed and systems
- `bench.py`, 2048 envs, parkour: env step 55.8 ms (about 37k steps/s); 24-step collection 1255 ms; update (8 wm + 8
  actor steps) 970 ms. Triton GEMM on: update 1043 ms and NaN rewards on 1024 of 2048 envs; `highest` matmul
  precision: 913 ms. Keep Triton GEMM off (`--xla_gpu_enable_triton_gemm=false`, already in `slurm/*.sbatch`).
- `MUJOCO_GL=egl` segfaults on import here; use `disable`. XLA command buffers are disabled (AMD MJX guidance).
- 2-GPU data parallel works (replicas bit-identical). A 100M-step parkour run (old recipe, 2 GPUs, 4096 envs)
  took 1 h 10 min; throughput fell from about 31k to 12-17k steps/s late in the run (cause not diagnosed).
- Untested speed levers: Muon, bf16 / TF32 matmuls, enabling XLA command buffers for the learner, fusing an
  iteration into one program, overlapping collection with updates, 4+ GPUs.

### 9. What the reference work does (read in full: SuperMimic paper + code, BlinkMimic paper, TGI code)
- **SuperMimic / BlinkMimic:** physical-state dynamics (predict accelerations, integrate), reward and termination
  by formula, deterministic actor with action noise 0.1, no entropy bonus, no EMA critic, Muon (BlinkMimic ablation:
  without it the target is never reached), 4x policy step size decaying to 1x, element-wise grad clip 0.1, running
  normalisation of inputs, CUDA-graph captured updates, bf16, 10 world-model steps of 2048 windows per update. Task:
  dense tracking reward, reference-state resets, flat ground only. The paper's table says Adam but the released
  code defaults to Muon + Adam.
- **TGI (ETH):** terrain is not learned. The world model predicts the physical state; every terrain question is
  answered by a differentiable lookup in the exact heightmap at the predicted pose; reward, termination, critic and
  perception use the same lookups. Gradient cut at imagined touchdowns on unsupported terrain; a small
  likelihood-ratio term; success-guided terrain curriculum; foothold prediction model; policy EMA. Budget: 8192
  envs x 40k iterations (about 820M steps, 7.5 h on an RTX PRO 6000) for G1; 4096 envs x 30k iterations (5.6 h) for
  ANYmal-D.
- **ANYmal variant reward** (the template we chose): goal reaching (AME2): reach a goal 2.5-3.5 m away within 8 s;
  100 x position closeness (last 4 s) + 50 x heading (last 2 s) + 5 x moving-to-goal + 5 x standing-at-goal;
  events (spin, belly contact, slip) -1; roll, joint, action-rate, joint-limit, power penalties; facing the goal +2;
  lateral velocity -1; foot impact -3; termination -500 per second.

### 10. Validation of the flat recipe on the existing parkour env (jobs 6435 / 6436, 1 GPU, 11 min, 2.2M env steps)
Setup: `Go1Parkour` (velocity command + progress reward, difficulty 0.5, no DR, no student), unclipped reward,
alive bonus 0.05, fixed noise 0.1, stabilisers, learned heads. Eval of the EMA actor: **episode length 997 of 1000, but progress
only 0.13 m and 0% success.** The policy survives the whole episode by standing still: the alive bonus (0.05 per step,
about 50 per episode) is worth far more than the progress reward (1.0 per metre, about 0.02 per step at 1 m/s) and the
tracking terms (about 0.005 per step). This is reward hacking by the bonus, and it likely explains the flat-terrain
results too: tracking never improved because it is a 10x smaller signal than the bonus. Hypothesis (untested): use a
much smaller bonus (e.g. 0.005-0.01) or none with a strong termination penalty instead, as AME2 / TGI do (-500 per
second on termination, no alive bonus), and keep the progress / goal terms large relative to any survival term.

### 11. Terrain-grounded goal-reaching agent (window 2; single seed; Go1Parkour goal task)
Built: world-model dynamics conditioned on the heightmap at the pose; actor / critic input = latent + goal features +
heightmap computed at the pose integrated in imagination; imagined states scored with the AME2 goal reward (no alive
bonus, termination penalty -500/s); goal-task eval (success = within 0.5 m at the 8 s time limit).

- **g1 (course with obstacles everywhere, 3000 iterations, 1024 envs, 36 min):** survival solved (episodes run to the time
  limit, 99-100% timeouts, vs 69 steps for the first parkour run) but 0% goal success, final distance 1.8 m of about 3.
  A CPU eval split showed why: in that course *every* spawn-to-goal path crossed an obstacle (flat_n = 0 of 128), and the
  course had only 8 safe spawn positions. There were no easy goals to learn from or to measure walking on.
- **Fix:** graded course (`env.course_ramp=true`: flat start of 6 m, obstacle difficulty ramps from 0.05 to 1.0 along
  the course) and a fixed mixture with 30% flat-goal spawns (`env.flat_goal_frac=0.3`); finer spawn grid (61 safe
  positions instead of 21). Each env keeps one spawn for the whole run (Playground's auto-reset restores the first
  state), so this fixed mixture is the curriculum; a success-guided curriculum like TGI's would need custom reset logic.
- **g3 (graded course, 4000 iterations, 1024 envs, 46 min training, 8.2M env steps, 1 seed):**

| checkpoint | goal success | flat goals | obstacle goals | final dist | episode length (of 400) |
|---|---|---|---|---|---|
| 1000 it | 24% | 54% | 11% | 0.71 m | 223 |
| 2000 it | 78% | 99% | 64% | 0.30 m | 347 |
| 3000 it | 83% | 94% | 76% | 0.24 m | 356 |
| 4000 it (final) | 80% | 99% | 69% | 0.36 m | 339 |

  Training episode return rose from 11 to about 140-160 (the goal-proximity reward). About 80% of eval episodes reach the
  time limit; the rest end early (fall, pit, lane).

### 12. Held-out courses, speed versus the reference work
`slurm/eval_heldout.sbatch` on the g3 final checkpoint (other terrain seeds = other random obstacle sequences from the
same generator and difficulty ramp):

| course | goal success | flat goals | obstacle goals | final distance |
|---|---|---|---|---|
| training course (seed 0) | 78% | 96% | 66% | 0.31 m |
| held-out seed 1 | 97% | 99% | 95% | 0.15 m |
| held-out seed 2 | 85% | 98% | 77% | 0.26 m |
| held-out seed 3 | 82% | 98% | 72% | 0.34 m |

It does at least as well on unseen courses as on the training one (which happens to be among the harder layouts), so it is
reading the terrain, not memorising a layout. It has not been tested on obstacle types or sizes outside the generator.

Two-GPU smoke (200 iterations, 2048 envs, wm.batch 1024 / ac.batch 2048, domain randomisation + heightmap noise on):
runs, finite, replicas bit-identical, about 5.9k env steps/s, i.e. 0.69 s per iteration (same as one GPU at 1024 envs).

How this compares with the reference work (not a like-for-like comparison):
- TGI-ANYmal: 30k iterations at 4096 envs, 5.6 h, to its final policy on a much harder multi-terrain suite (stepping
  stones, pits, boxes, stairs) with a success-guided curriculum that aims for 80% success. We reach 80% success in about
  0.4-0.8 h on one GPU, but on a single corridor of stairs / boxes / gaps with forward goals only.
- SuperMimic: 1.2 h on one H100 to a tracking return of 0.82 on LAFAN1; BlinkMimic 3.4 min on 40 clips. Different task and
  metric.
- Our iteration rate (1.45 it/s) is about TGI's (1.5 it/s: 40k iterations in 7.5 h); the difference is how many iterations
  each needs, and TGI's tasks are harder.
Caveats: single seed; evaluation uses the exact heightmap and exact physical state (privileged, simulation only); no
deployable (proprioception + depth) actor; the obstacle success is not monotonic across checkpoints (64% / 76% / 69%);
about 20% of evaluation episodes end early (fall, pit, lane).

### 13. Domain randomisation: g4 and the robustness test (single seed)
g4 = g3's recipe + `env.domain_randomization=true env.hmap_noise=0.01` (Playground's Go1 randomiser: floor friction, link and
torso mass, COM, joint friction / armature, nominal pose, plus per-env motor strength +-15%), 4000 iterations, 1 GPU, 45 min.
Clean evaluation (randomisation off), training course:

| checkpoint | goal success | flat | obstacle | final dist |
|---|---|---|---|---|
| 1000 it | 63% | 97% | 45% | 0.52 m |
| 2000 it | 66% | 95% | 52% | 0.48 m |
| 3000 it | 80% | 95% | 71% | 0.24 m |
| 4000 it (final) | **84%** | 100% | 74% | 0.19 m |

Randomisation did not hurt (g3, no randomisation: 80% at the same budget); it was slower early and still rising at the end
(unlike g3, which plateaued around 78-83% from 2000 iterations).

Robustness (`slurm/eval_robust.sbatch`: randomised physics + 2 cm heightmap noise, i.e. twice g4's training noise), final
checkpoints:

| policy | training course | held-out seed 1 | held-out seed 2 |
|---|---|---|---|
| g3 (no randomisation in training) | 0% (43 steps) | 0% (43 steps) | 0% (39 steps) |
| g4 (randomisation + noise in training) | 66% | 92% | 70% |

Decomposition on g3: heightmap noise alone (2 cm, no physics randomisation) leaves 72% success (vs about 80% clean); physics
randomisation alone gives 0% success (46-step episodes). So it is the dynamics randomisation that breaks a policy trained
without it, and training with it fixes that. Which individual parameter (friction, mass, COM, joint friction, nominal-pose
jitter, motor strength) matters most was not isolated. The evaluation randomisation is the training distribution, not
out-of-distribution physics.

### 14. Port of TGI's terrain set and curriculum (`env.name=Go1Tiles`, presets `tiles` / `tiles_smoke`)
Why: TGI's environment is Isaac Lab / Newton (NVIDIA-only, ANYmal-D or G1), so it cannot run on this cluster; what our
corridor course lacked relative to it was terrain variety and a curriculum, not the physics engine. Ported:
- **Terrain** (`jpw/terrain_grid.py`): one MuJoCo heightfield of 10 difficulty levels (rows) x 11 terrain types (columns) of
  8 m tiles at 5 cm resolution (1600 x 1760 cells): pyramid stairs down / up, random boxes (0.45 m grid), rough ground,
  pyramid slopes down / up, flat, Stones-Everywhere stepping stones (TGI's own generator, Go1-scaled), and the ANYmal
  parkour families climb-up (pit), climb-down (box) and gap. Every tile is radial around a 2 m start platform.
  Go1-scaling is my choice, not TGI's: stair / box / slope heights x0.55 (stairs 0.055-0.14 m, climbs 0.04-0.36 m, gaps
  0.035-0.35 m, slopes up to 0.44), stone sizes and gaps x0.65. Stepping-stone and gap floors are 0.8-1.5 m deep and the
  episode ends below z = -0.5 (Go1 version of TGI's floorless-gap termination).
- **Task**: spawn on a tile's platform with a random heading, goal 2.5-3.5 m away at a random bearing, 8 s, AME2 reward;
  leaving the tile, tilt, belly on the terrain or falling ends the episode.
- **Respawn**: Playground restores every env's first state on auto-reset, so `FreshAutoReset` really resets finished envs
  (fresh tile, spawn and goal each episode). Verified on Go1: finished envs land in a different tile, `ended_cell` records
  the finished episode, the timeout flag survives, the time-left feature restarts.
- **Curriculum** (`jpw/curriculum.py`): TGI's success-guided sampler (per-tile success EMA, weight
  (p+eps)^(kappa t)(1-p+eps)^(kappa(1-t)), neighbour lower bound 0.25, softmax over levels per type, type prior shares).
  Success = within 0.5 m of the goal at the time limit. Weights are written into the envs every iteration.
- **Not ported**: the foothold prediction model, "virtual floors" (visible, non-colliding), travel-direction bins in the
  sampler, TGI's G1 / ANYmal-specific kinematics and actuator model, the pallet / wave / corridor terrains.

### 15. Go1Tiles results (single seed, 1500-6000 iterations, 1024 envs, no long run yet)
All numbers are goal success (within 0.5 m at the 8 s limit) over 256-313 eval episodes drawn equally from all tiles, so
per-type counts are 14-35 (stones 73-90): treat differences below ~20 points as noise.
- **t1 (first run, 6000 iterations).** 47 / 30 / 45 / 42% at the four checkpoints, flat after ~1500 iterations. Stepping
  stones ~0% at every level, and episodes there ended after ~95 steps (belly 59-66%, tilt 38-48%, fell 0%).
- **A bug in my spawn contaminated t1.** Tiles spawned the robot 0.35 m above the terrain (0.1 m above standing height)
  with random base velocities of +-0.5. A zero-action robot landed rolling and slowly tipped over: 12-25% of envs were
  tilt-terminated within 2 s even on flat tiles (`scripts/diag_stand.py`, `diag_stand3.py`). Fix: spawn 0.29 m, velocities
  +-0.1. After it a standing robot survives 100% over 2 s on every tile type / level tested. All results below use the fix.
- **t2 @1500 iterations (coarse 12 x 8 heightmap):** overall 36%. By type: slopes 87-89%, rough 59%, stairs down 57%,
  boxes 57%, climb down 59%, stairs up 24%, climb up 26%, gap 5%, stones 0%. Timeouts 65% (early terminations are now
  mostly tilt 25%, belly 9%).
- **t3fine (5 cm, 29 x 21 heightmap, `env.hmap_step=0.05`):** overall 40%, stones 0%, gap 0%. A finer map alone does not
  help stones. Per-type numbers moved by +-30 points both ways, which shows the noise level of a 1500-iteration eval.
- **Stones trace (`scripts/diag_stones.py`, t3fine, level 0):** all 16 episodes survive 400 steps, feet are almost never
  over a slit, but the robot barely moves (goal distance 3.3 -> 3.2 m): it freezes. Hypothesis (not proven): the deep
  pits (0.8-1.5 m) put values far outside the range the heightmap has elsewhere, and the policy learns not to move.
- **t4shallow (5 cm map + `env.pit_scale=0.2`, pits 0.16-0.30 m deep):** gap 0% -> 54%, overall 41%, stones still 0%.
  The stones policy now walks to the goal (final distance 0.1-1.3 m, 3 of 16 within 0.5 m) but all 16 episodes end early
  (tilt 12, belly 3, left tile 1; steps 69-279 of 400), so none count as successes. Why it tips over is not diagnosed.
- **Curriculum waste.** Terrain types keep fixed prior shares, so stones (prior 0.25, the largest) take ~29% of episodes
  at ~0% success. Not yet changed. Gap works only with shallow pits (easier than TGI's); stones unsolved.
- **Added:** `env.hmap_step` (heightmap spacing, 0 = old 12 x 8), `env.pit_scale` (pit depth multiplier, default 1 =
  unchanged), `scripts/diag_stand*.py`, `diag_stones.py`, `slurm/eval_tiles_probe.sbatch`; ENDED-BY termination reasons in
  `jpw.eval`.
- **Open for the long run:** lower the stones prior (e.g. 0.05-0.10) or drop stones; keep `pit_scale=0.2` for gap; decide
  whether the 5 cm heightmap is worth it (no measured benefit yet, 6x the heightmap input). Untested: more than 1500
  iterations with the spawn fix, multiple seeds, 2 GPUs on Go1Tiles.

### 16. Reading list: NablaMimic, "better world models" post, ACP, and a first test of two NablaMimic options
- **NablaMimic (arXiv 2610.41654, Lu and Chen):** exact gradients from a hand-written differentiable G1 simulator (not a
  learned model), windowed first-order actor-critic. Its stabilisers: per-sample clip of the action cotangent to 3 x the
  batch median norm inside the backward pass (without it all 3 seeds diverged), regression onto gradient-derived action
  targets (PODS: y = a + delta g / RMS(g), 8 Adam steps), H = 64 windows, freezing unbounded contact derivatives. The paper
  itself reports these did not give a lasting gain on world-model gradients (single seeds), and says MJX cannot do reverse
  mode on its model, so the engine itself is not portable to our MJX setup.
- **"How much better can world models get" post (MetaCircle AI):** its locomotion result changes the SuperMimic *policy*
  network (history and reference-motion tokens with attention), which needs reference motion we do not have. Not implemented.
- **ACP:** the matching paper is ETH RSL's "Humanoid Mobility via Attention-based Contacts" (arXiv 2610.31608): a G1
  contact planner, no world model, no action-conditioned contacts, no code. The transferable part is hindsight contact
  labelling (force > 1 N, segments >= 10 steps, 1.5 s lookahead) for a contact head. Not implemented. (If you meant a
  different paper, I could not find an action-conditioned contact world model.)
- **Implemented, off by default:** `ac.cot_clip` (per-sample median-relative clip of the action cotangent, kappa 3) and
  `ac.pods_delta` / `pods_steps` / `pods_batch` (regression onto gradient-derived action targets; delta 0.05 in action
  units is my conversion of 0.03 rad, not tuned). Unit tests cover both (48 tests pass).
- **Test (corridor `goal` preset, DR on, single seed, 500 iterations, jobs 6610-6612 vs baseline nb0):** all arms 0%
  success at 500 iterations, and the baseline is also 0% at 1000. Return at 500 iterations: baseline -7.0, cot_clip -37.0,
  pods -19.0, both -26.7; final goal distance 1.43 / 1.72 / 1.12 / 1.74 m. Training time per iteration unchanged.
  **No speedup found; the test was too short and too noisy to say either way.** The corridor preset ran at ~650 steps/s
  here (a 1500-iteration arm needs ~80 min), which is why the comparison was cut to 500 iterations.
- **Open:** repeat on the faster `tiles` preset or run 3000+ iterations; neither was done.

### 17. Big run `tiles-long` (job 7148), the evaluation bug, and late-training degradation
- **EVALUATION BUG (fixed in commit 415516a, present in every evaluation before it).** `jpw.eval` counted episodes as
  they finished and stopped at `--episodes`. Early failures respawn and fail again, so the first `episodes` finished
  episodes were dominated by short failures, and successes (which need the full 400 steps) were never counted whenever the
  number of early failures reached `--episodes` (typical with `--episodes == --num-envs`). Signature: 0% success on every
  type, no timeouts, mean length 50-110. Now every env plays exactly one full episode per round. **All evaluation numbers
  reported in sections 11-16 and in earlier messages were biased downward (some to 0%) and should be disregarded**,
  including the stones / gap probes, the t1-t4 and nb/tn/sp arm evaluations and the "GPU vs CPU" artifact (the CPU
  rechecks only looked right because they used 32 envs / 64 episodes). Training-curve comparisons (episode return, reward
  per step, imagined return) never used this loop and still stand. GPU physics, actor numerics, autotuning and memory
  preallocation were all tested and are not the cause.
- **Run:** `--preset tiles` (pit_scale 0.2, stones_share 0.05), 2 GPUs, 2048 envs, 20000 iterations, 4 h 17 min,
  W&B run uovom97z. Training went NaN at iteration ~17200 (abruptly, no warning in the logged losses or gradient norms);
  cause not found. Fix added (commit 5059a42): a non-finite simulator state ends the episode (zero reward, clean respawn),
  and an update that leaves non-finite parameters is skipped (`train/skipped`).
- **Corrected evaluation of the saved checkpoints (512 episodes, uniform tiles):** success 75% @2000, 77% @6000,
  46% @10000, 54% @14000, 43% @16000. By type @6000: flat/slopes 100%, stairs down 83%, stairs up 84%, boxes 92%,
  rough 79%, climb down 76%, gap 58%, climb up 43%, stones 2%. @16000: stairs up 12%, boxes 20%, rough 23%, climb up 7%.
- **Late-training degradation is real, not an evaluation artifact.** Training curves agree: the curriculum's mean
  training success peaks at ~0.71 (iteration 4000) and falls to ~0.19 by 17000; imagined return falls 72 -> 52; the
  termination rate rises from ~0.002 to ~0.012 per step, while the world-model loss keeps improving (5.9 -> 4.9) and the
  mean curriculum level stays ~2-4. Most likely cause (untested): as the dynamics model sharpens, gradients through it get
  harder to use (the problem NablaMimic's per-sample clipping targets). The best checkpoints are early (2000-6000).
- **Not done / open:** the cause of the degradation (candidates: actor lr / decay, per-sample gradient clipping
  (`cot_clip` was removed in the cleanup, see tag pre-cleanup), world-model update ratio); the NaN cause; stones remain
  ~0-2% even with the unbiased evaluation.

### 18. Degradation reproduced on an RTX 6000 Pro; cause measured; optimiser-side fixes fail, model-side fixes in test (molab sandbox, 1 GPU, 2048 envs)
- **Speed:** one RTX PRO 6000 Blackwell (JAX 0.11.2, CUDA 13) runs `tiles` at ~5,100 env steps/s alone, the same as the
  2x MI300X run (5,640). Three runs sharing the GPU each get ~0.4-0.6 iterations/s. The cluster node was ~10x slower for
  the `cot_clip` test (7239, median 540 env_sps); a `cot_clip=0` benchmark showed the same slowness (1,205 env_sps), so it
  was the shared node, not the code.
- **Reproduced:** the baseline (same config as `tiles-long`, 1 GPU, different seed, 512-episode uniform eval) is flat at
  69-79% through iteration 9,000, then collapses: 55% @10000, 25% @11000, 33% @12000. The cluster run fell in the same
  window (46% @10000). Same iteration on different hardware and seeds argues against pure noise.
- **Evidence for the cause (model exploitation):** over the whole run the imagined return stays flat (68-78) while the real
  training episode return falls (131 @3000 -> 24 @10000), and every world-model loss (JEPA 0.30 -> 0.24, physics error
  4.9 -> 4.3, contact accuracy 0.86 -> 0.88, latent_std ~1.0) stays healthy or improves. The model fits its data as well as
  ever; the policy it trains stops working in the real env, and nothing logged warns of it. (Part of the fall in training
  return is the curriculum moving to harder tiles, but the uniform-tile eval fell on easy tiles too.)
- **Fixes tested (single seeds, eval = goal success, 512 episodes, +-2 points):**

  | arm | 9,000 / 9,500 | 10,000 | 10,500 | ~11,000 |
  |---|---|---|---|---|
  | baseline (horizon 32, 8 wm updates) | 72.5 | 55.3 | - | 24.6 |
  | `ac.cot_clip=3` | 68.8 | 49.0 | - | - |
  | `ac.actor_lr=1e-4` | 68.0 | 61.7 | - | - |
  | `ac.horizon=16` (from the 9,000 ckpt) | 73.6 | 64.7 | 53.7 | 18.8 |
  | `train.wm_updates=16` (from the 9,000 ckpt) | 69.5 | 71.5 | 63.9 | 48.4 |

  `cot_clip` does not help (slightly worse); a lower actor lr and a shorter horizon only slow the decline; doubling
  world-model updates slows it most but it still falls (last column = `ckpt_final`, iteration 10,999).
- **Direct measurement of the model-vs-reality gap (A-base checkpoints; 512 envs from random tiles; the EMA actor run for
  32 steps in imagination and in the real env; summed reward):**

  | checkpoint | step 8 imag / real | step 16 imag / real | step 32 imag / real |
  |---|---|---|---|
  | 3,000 | -0.24 / -0.14 | -0.13 / -0.25 | +0.69 / -0.27 |
  | 9,000 | -0.39 / -0.36 | -0.25 / -0.63 | +0.86 / -1.35 |
  | 12,000 | -0.45 / -0.49 | -0.27 / -1.41 | +0.78 / -5.97 |

  Imagination and reality agree within the first 8 steps, the world model's trained prediction horizon
  (`wm.pred_horizon=8`), at every checkpoint. After that the imagined reward turns positive while the real reward
  collapses (step-32 gap: 1.0 -> 2.2 -> 6.8). The actor is trained on 32-step imagined rollouts, so steps 9-32 are never
  supervised and the policy learns to exploit them. This explains why `cot_clip` and a lower actor lr do not help, why a
  16-step horizon only slows the decline, and why more model updates help a little.
- **Direct fix tested once, inconclusive:** world model trained on 32-step open-loop predictions, resumed from the 9,000
  checkpoint (G-k32; it also used `wm.batch=512`, a confound). Success 72% at 9,000 -> 9.6% at 9,500; the run ended
  before the actor could re-adapt and the 16-step arm (F-k16) never reached an evaluation (the sandbox reset). Neither
  result says whether the fix works. It has to be tested from scratch (below).
- **Conclusion:** the degradation is model exploitation beyond the world model's trained horizon (K=8 open-loop
  steps against 32 imagined steps), and it grows with training because the actor keeps searching the unsupervised
  region. Optimiser-side fixes (`cot_clip`, actor lr, shorter horizon, more model updates) cannot remove the cause.
- **Literature on the remedy (read in full: RWM-U 2504.16680, chunk-wise MBPO 2610.14564; abstract / search snippets
  only: TGI 2611.41771, PWM 2407.02466):**
  - RWM-U trains its world model on 8-step forecasts and rolls policies out for 100 steps, the same mismatch as ours.
    Its only remedy is an ensemble-disagreement penalty `r - lambda*u` (5 heads, `u` = variance of the head means,
    lambda = 1.0; 0.5 or less exploits the model, 2.0 or more is too conservative; the evidence is qualitative). It uses
    model-free PPO, so its penalty has not been shown with analytic gradients through the model.
  - Chunk-wise MBPO keeps model and policy horizons equal and short (chunk 2-4, worse at 5) and reports unstable
    gradients through long recurrent rollouts. It has no fix for late-training collapse.
  - Neither paper tests training the world model to the imagination horizon, so `wm.pred_horizon=32` is our hypothesis,
    not a literature result. TGI reports H=32 best and H=8 myopic, so shortening the actor horizon is not recommended.
- **Implemented and run end to end (smoke test), effect on the degradation NOT yet measured:**
  `wm.pred_horizon=32` (model trained as far as it is imagined; later found to prevent learning), `wm.ens=4` + `ac.unc_coef` (ensemble-disagreement
  penalty on imagined rewards; unc_coef=1.0 after RWM-U), `ac.latent_noise` (noise on imagined latents, PWM-style
  smoothness), and `train.eval_every` (real-env eval every N iterations, best checkpoint kept as `ckpt_best.pkl`).
  The baseline to beat is a peak of about 75% falling to 45-55% by iteration 10,000.
- **Results of the model-side fixes (molab, 1 GPU, 2048 envs, from scratch, eval every 500 iterations, 256 episodes):**

  | iteration | `wm.pred_horizon=32` only (armA) | `pred_horizon=8` + ens 4 + `unc_coef=1.0` + `latent_noise=0.02` (armB, resumed at 3,000) |
  |---|---|---|
  | 500 | 0.0% | 32.0% |
  | 1,000 | 0.0% | 57.4% |
  | 1,500 | 0.0% | 61.7% |
  | 2,000 | | 69.1% |
  | 3,000 / 3,500 / 4,000 | | 70.3% / 69.5% / 66.4% |
  | 4,500 / 5,000 | | 69.9% / 68.0% |

  - Training the world model to 32 open-loop steps (armA, and the first attempt `big1` with all fixes: 0.8% at 2,000)
    prevents learning from the start, so `wm.pred_horizon=32` is dropped from the recipe. Why is not known.
  - The ensemble penalty plus latent noise (armB) learn at the baseline's speed (the baseline had 75% at 2,000) and hold
    steady at 66-70% through iteration 5,000. Measured penalty: ensemble disagreement about 0.05 per step against imagined
    rewards of about 0.3 per step, stable over training.
  - **Not answered:** whether this stops the collapse after about 9,000 iterations. The long run (`armB2`, resumed from
    the 3,000 checkpoint to 12,000) was lost at about iteration 5,000 when the molab sandbox connection dropped.
    The two arms are also not an ablation of penalty versus noise.
- **Still untested:** real-simulator gradients for the first steps (SHAC/NablaMimic hybrid), a recent-data replay mix.
  AME-2 (2601.08485) and DELTA (2608.22033) are model-free PPO terrain encoders: relevant for stones, not for the
  degradation.
- **Code cleanup (no behaviour change):** dict-based replay buffer, `wm_loss` split into helpers, `cot_clip` removed.
  Checked against the pre-change code on a fixed batch: 116 metrics (world-model loss and update, actor update, with and
  without the ensemble) agree to 2.6e-7 relative; the full test suite (47 tests) passes. Whole runs are not bitwise
  reproducible (simulator nondeterminism), but world-model losses at matched steps agree within about 1-3%.


### 18b. Long run of the model-side recipe, and four degradation tests (molab, 1 GPU, 2048 envs)

- **`long1`:** from scratch, 12,000-iteration plan, `wm.pred_horizon=8 wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02`, eval
  every 500 iterations (256 episodes), stopped at 10,000. It rose to 64.5% at 3,000 (best), stayed at 56-65% to 7,000, fell
  to 47-53% at 7,500-9,000, dipped to 34% at 9,500 and recovered to 52.7% at 10,000. So the ensemble penalty plus latent
  noise did **not** prevent the late degradation: it is milder than the baseline's, but the peak is also lower (about
  65% against about 75% at 2,000 for the earlier cluster baseline; the runs differ in setup, so this is not a clean comparison).
- **Tests resumed from `long1`'s iteration-7,000 checkpoint** (the last point before the decline; each arm restarts with an
  empty replay buffer; one run per arm), re-evaluated on 1,024 episodes:

  | run | 9,000 | 9,500 | 10,000 / final | mean |
  |---|---|---|---|---|
  | control (`long1`, not resumed) | 56.0% | 35.3% | 52.4% | 47.9% |
  | A: `train.replay_capacity=300` (fresh data, TGI/SuperMimic style) | 51.9% | 45.8% | 39.1% | 45.6% |
  | B: `ac.imag_std=0.2` (imagination noise, TGI) | 59.5% | 59.8% | 47.4% | 55.5% |
  | C: `ac.cot_clip=10` (gradient cap at 10x the median) | 43.5% | 33.6% | 40.6% | 39.2% |

  A short replay buffer and the gradient cap did not help (C is the worst). Imagination noise 0.2 held about 60% for longer
  but ended below the control at 10,000, so it delays the decline at best. Single evals at 256 episodes swung by 10-20
  points between neighbouring checkpoints (for example arm B: 61.3% at 8,000, 38.7% at 8,500), so conclusions need the
  1,024-episode numbers and several checkpoints. `ac.cot_clip` here is the per-sample, per-step NablaMimic-style clip,
  not TrustMimic's per-rollout cap. Not tried: a TGI-style touchdown gradient cut, a finer terrain input, real-simulator
  gradients for the first steps.
- **Earlier in this section:** `wm.pred_horizon=32` (also tested from scratch with all the other fixes) prevents learning
  (0-0.8% success through 2,000 iterations).
- **Video:** `python -m jpw.video --ckpt <ckpt> --out policy.mp4 [--tiles type:level ...]` renders the EMA policy on chosen
  tiles (red sphere = goal). The default render was almost black (no light in the scene, dark floor); the script now
  brightens the headlight and floor (render-only).

### 19. What comparable systems use, from their code (read via web-fetch summaries, not verbatim; details unverified)

Papers and code: TGI 2611.41771 ([code](https://github.com/leggedrobotics/terrain-grounded-imagination)), SuperMimic 2610.28480
([code](https://github.com/HybridRobotics/supermimic)), TrustMimic 2611.27648 ([code](https://github.com/XZDang13/trustmimic)),
RWM-U 2504.16680 ([lite code](https://github.com/leggedrobotics/robotic_world_model_lite)), CMPO 2610.14564
([code](https://github.com/song-wx/CMPO)), PWM 2407.02466 ([code](https://github.com/imgeorgiev/PWM)), the LeJEPA family
(LeJEPA 2511.08544, LeWorldModel 2603.19312, 2605.26379, LeWAM 2610.12818, H-JEPA 2610.06805, 2610.03137, 2611.25415,
2609.04264). No public code found for AME-2 (2601.08485), DELTA (2608.22033) or DynaMimic (2611.32944).

| | TGI (ANYmal goals) | SuperMimic | ours |
|---|---|---|---|
| world model | MLP 3x1024 on physical state, Muon; predicts state increment + contacts; terrain is not learned (differentiable queries) | MLP 3x2048, deterministic, physical state | JEPA latent + exact-state decoder |
| train window / imagination | 8 / 32 | 8 / 32 | 8 / 32 |
| replay | 200 steps per env, 4096 envs, update-to-data 0.4, model-only first 300 iterations | 1000 steps per env, 4096 envs, trained alongside the policy | 2000 steps per env, 2048 envs (about 1000 iterations of old policies) |
| imagination action noise | 0.2 (collection 0.1) | none (collection 0.1) | 0.1 in both |
| terrain input | foothold scan: 4 feet x (2 coordinates + 5x5 patch at 0.05 m); no CNN | none (flat motion tracking) | 12x8 grid at about 0.13 m, CNN |
| policy optimiser | analytic return gradients, lr 2e-4 (Muon), grad clip 1.0, EMA 0.995 | analytic, lr 2e-4, Adam beta2 0.95, element-wise clip 0.1 | analytic, same stabilisers as SuperMimic |
| observation noise | heavy (joint velocity 1.5, linear velocity 0.15, scan 0.1) | n/a | heightmap 0.01 + domain randomisation |

- **Anti-exploitation devices found:** TGI cuts the return gradient at touchdowns on unsupported footing (model error there
  about 6x higher; removing the cut raised falls from 1.0% to 2.6%) and bootstraps from the critic with a likelihood-ratio
  term; TrustMimic caps each rollout's action-gradient norm at 10x the median (we tried 3x) and resets starts at the
  hardest 5% of model-ranked states; PWM and CMPO take the minimum over several critics; RWM-U subtracts ensemble
  disagreement (its public code does not show the penalty applied; the variance is multiplied by the step time).
  None of them reports late-training collapse or tests the model-side fixes we ran.
- **Stones:** TGI 77.7% (Newton) / 69.2% (PhysX), AME-2 and DELTA (model-free PPO, attention map encoders) 98-99.5% on
  stepping stones. Our 12x8 grid at about 0.13 m spacing probably cannot resolve our 0.05-0.17 m gaps (an inference, not
  tested).
- **JEPA papers:** all are offline pixel-input planners (CEM or gradient descent) trained with one-step teacher-forced
  losses; SIGReg (LeWorldModel: weight 0.09, 17 knots, 1024 projections) replaces the EMA target; none trains a policy
  through the model, uses noise injection, or targets legged locomotion. 2610.03137 (inverse-dynamics loss) and
  2611.25415 (on-policy one-step fine-tuning) address "the model ignores actions / gets stuck".

**Candidate tests if the long run (`long1`, `armB` settings) degrades after about 9,000 iterations, in order:**
(1) replay capacity 200-500 steps per env; (2) imagination action noise 0.2 or none; (3) a TGI-style touchdown gradient cut;
(4) the gradient cap at 10x the median; (5) for stones, a finer foothold-style terrain input at 0.05 m.

### 20. PPO baseline, foot-terrain input, touchdown cut, and the degradation diagnosis (2026-12-05)

Added: `jpw/ppo.py` (model-free PPO on the same env, reward, curriculum and eval), `wm.foot_feat`/`wm.foot_res` (heading-aligned
foot patches), `ac.cut_eta`/`cut_eps` (TGI touchdown cut), a `feet_rel` physical group (old checkpoints no longer load),
`jpw/diagnose.py` (checkpoint diagnostic) and `tools/log_diag.py` (binned training-log summary). Raw numbers:
`docs/results/run_summaries_2026-12-05.txt`. Evals are 256 episodes (swing 10-20 points) unless noted.

**PPO vs imagination, matched budget** (final eval, 1,024 episodes): PPO 74.1% / 45.6% / 58.8% (seeds 0/1/2; 1,500 / 1,500 /
3,000 its; P2 stayed at 0% for ~2,200 its before learning). Imagination control (`ens=4 unc=1.0 noise=0.02`, same config) 60.0% /
~61% / 55.3% (C0 / C1 at 1,500 / C2; 2,000 its). The ranges overlap: PPO has the higher best and the lower worst, so the
earlier "PPO outperforms everything" (from one seed) is not supported. Stones is 0% for every PPO and imagination run
(PPO: gap 33%/5%/10%, climb_up 48/19/32%).

**Foot patches + touchdown cut** (T0, T1; 4,000 its): peaks 28.9% / 32.4%, last evals 9.0% / 40.6%, vs control ~66%. Patches
and cut were changed together and the cut fraction was not logged, so the cause is unknown.

**Late-training degradation, C1 resumed to 10,000 its (C1L; resume does not restore replay or curriculum state).** Eval success
(256 eps): 60.9% @4000, 69.9% @4500, **71.1% @5000**, 64.5% @5500/6000, 46.1% @6500, 44.1% @7000/7500, 37.1% @8000, 30.1% @8500,
43.8% @9000, 52.7% @9500. So the decline is reproduced (peak 71% -> trough 30%, ~40 points), starting at ~5,500 its and
partly recovering near the end. Training metrics over the decline: real reward/step 0.38 -> 0.04-0.08, done rate 0.003 -> 0.011,
curriculum mean level 3.4 -> ~2.4, actor grad norm flat (0.02) until a rise to 0.05-0.12 at 9,000-10,000, entropy flat; the
imagined reward/step from the replay-sampled logs fell with the real one (negative from 8,000), and the one-step/8-step model
error did not rise.

Checkpoint diagnostic (`jpw.diagnose`, 1,024-episode evals x 2 seeds; windows start in the first 40 steps of fresh episodes
on uniform tiles; model error in nominal-error units):

| ckpt | success | err@1 / @8 / @32 | gravity err@32 | imagined surv. | real surv. | imag - real reward sum |
|---|---|---|---|---|---|---|
| 5,000 | 71.0% | 1.78 / 2.62 / 3.28 | 1.98 | 0.975 | 0.859 | 3.8 |
| 6,500 | 45.8% | 1.78 / 2.62 / 3.41 | 2.21 | 0.966 | 0.669 | 5.2 |
| 7,500 | 42.1% | 1.78 / 2.66 / 3.69 | 3.02 | 0.932 | 0.508 | 6.8 |

Reading (correlational, one run, early-episode windows): the model keeps predicting ~93-97% survival while the real survival
of the same policy falls from 86% to 51%, and the error grows only at the 32-step horizon (the model trains on an 8-step
window), mostly in gravity (tilt), linvel and foot positions; the 1- and 8-step errors stay flat. So the policy moves to
states whose long-horizon rollouts the model gets wrong, but the training-log averages (replay-sampled starts) do not show
exploitation (imagined reward stayed at or below real) - the two views differ in start distribution. Not established that
the model error causes the decline rather than following from a worse policy. Ruled out as drivers: optimizer instability
before the decline (grad norm and entropy flat), curriculum (eval uses uniform tiles).
Next test: imagination horizon equal to the model's training window (`ac.horizon=8`), and/or a longer model window late in
training; foot-patch/cut separation on 2 seeds; finer (0.05 m) terrain input for stones and gaps.

## Status and what is left

**Done and tested:** everything in the code map, including the grounded goal agent (terrain-conditioned dynamics, actor /
critic with goal + heightmap features at the integrated pose, pose-carrying imagination, AME2 reward, goal-task eval with
flat / obstacle split), the graded course + flat-goal mixture, held-out evaluation, and two-GPU training with domain
randomisation (smoke). 24 unit / integration tests (CPU) plus short GPU runs.

**Not done:**
1. **Deployable actor.** The grounded actor sees the exact heightmap and the privileged latent. The plan's deployable actor
   (proprioception + depth only) is not integrated with the grounded agent (`ac.grounded` requires `ac.asymmetric=false`).
2. **Success-guided curriculum.** Done for `Go1Tiles` (section 14); the corridor `goal` preset still uses a fixed mixture.
3. **Harder terrain** (stepping stones, bigger stairs, wider gaps) and held-out obstacle *types*.
4. **Seeds.** Every parkour result is one seed.
5. Optional: foot-impact force head, leap event, Muon, touchdown gradient cut, larger world-model batches (TGI: 2048 windows).

## Recommendation for the long run

Use the g4 recipe (randomisation on: g3's recipe without it collapses under randomised physics), at the scale that was
smoke-tested (200 iterations, 2 GPUs, randomisation + noise on):

```bash
sbatch --gres=gpu:2 --cpus-per-task=32 --mem=256G slurm/train.sbatch --preset goal --run-name goal-long --set \
  train.num_devices=2 env.num_envs=2048 wm.batch=1024 ac.batch=2048 \
  train.iters=20000 train.lr_decay_iters=20000 train.ckpt_every=2000 train.log_every=50 \
  env.course_ramp=true env.flat_goal_frac=0.3 env.domain_randomization=true env.hmap_noise=0.01 \
  train.wandb_group=goal-long
# afterwards, per checkpoint:  sbatch slurm/eval_heldout.sbatch runs/goal-long/ckpt_<N>.pkl 1 2 3 4
```
Estimated 3.8 h (0.69 s per iteration). The `goal` preset already sets: grounded actor, decoder heads, fixed action noise 0.1
with no entropy bonus, EMA actor 0.995, element-wise gradient clip 0.1, Adam beta2 0.95, 2 collection steps and 8 + 8
updates per iteration. Things you may want to decide differently:
- g3 (no randomisation) plateaued around 78-83% from 2000 iterations, but g4 (randomisation) was still rising at 4000
  iterations (63 / 66 / 80 / 84%), so with randomisation a longer run is worthwhile.
- If you want a harder test, raise `env.terrain_difficulty` (the ramp's maximum, 1.0 now) is already at its cap; the next
  lever is new obstacle types (needs code).
- The 24-test suite and `docs/findings.md` are the reference for what is verified.

## Open questions for you
0. How strong should the randomisation be for the long run? g4 used Playground's defaults + motor strength +-15% and 1 cm
   heightmap noise; the parameters were not tuned and not compared individually.
1. Is the corridor-with-goals setting (one terrain family, forward goals) the right target for the first long run, or should
   it include stepping stones / pits first?
2. Do you want the deployable (proprioception + depth) actor integrated before the long run, or after we see the
   privileged-agent long run?
3. Is 0.5 m at the 8 s limit the success definition you want (TGI uses it for its curriculum)?
