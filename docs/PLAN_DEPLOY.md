# Plan: a deployable policy (depth + proprioception), trained through the world model

Written 2026-12-16. Replaces the 2026-12-07 RGB-D plan (`docs/archive/plan_rgbd_2026-12-07.md`). Evidence tags: [M] measured by us,
[L] read in a paper, [I] inference, [H] hypothesis. Super Visual Mimic = SVM (arXiv 2612.23596, read in full by an agent; code
github.com/SuperVisualMimic/SuperVisualMimic partly read).

## 1. Why: what our best policy reads today, and what a real Go1 has

The privileged agent (D2A01 / D2A01T, held-out .885 / in-run .854) acts on `decode(encode(obs, heightmap))`. Every input to that is
simulator-only or needs an estimator on hardware:

| Input (code) | Today | On a real Go1 |
|---|---|---|
| `obs[48:171]` privileged block: noise-free gyro, accel, gravity, linvel, joint state, **actuator force, contacts, foot velocities, foot air time** | read by the encoder | force/contacts only roughly (motor current, foot sensors are poor); foot velocity and base linvel need a state estimator |
| `obs[0:3]` base linear velocity (noisy copy) | read by the encoder | not measured; estimated (drifts on slippery/contact-rich terrain) |
| `obs[3:48]` gyro, gravity, joint pos/vel, last action, command (noisy) | read | **available** (IMU + encoders) |
| `obs[171:176]` goal features from the true pose | read | needs odometry (leg/visual-inertial); drifts over 3 m |
| 12 x 8 heightmap (~0.13 m cells, ground truth + 1 cm noise) | encoder CNN + policy | **not available**; must come from a depth camera (or an elevation map built from it) |
| `aux` (base pose, foot world positions) | reward, terrain lookups | training-time only |

**Asymmetry we keep:** the world model, critic, reward and terminations are used only at training time, so they may keep every
privileged input. Only the *actor* must be deployable. This is the standard asymmetric actor-critic split, and it is what SVM does.

## 2. What SVM does that we can copy (verified in the paper text) [L]

- **The vision policy is trained by first-order gradients through imagined rollouts, not by imitation.** At each imagined step depth is
  **ray-cast from the imagined robot pose** with the same renderer used in the simulator: `I_t = stopgrad(R(s_hat_{t-l}))` with a
  latency `l` of 3-4 steps. Gradients flow through the learned dynamics and the proprioceptive inputs, never through the renderer.
  The world model never predicts images.
- **Single stage:** half of the 4,096 envs run a privileged tracker, half the vision policy; **both feed one shared world model**.
  The two policies have separate encoders and a **shared action decoder**; all are updated by the imagined return.
- **Latent alignment** `beta * (1/d) * ||z_vision - stopgrad(z_privileged)||^2`, beta 0.1, d 32 (tanh latent), only on imagined
  vision-policy rollouts, only into the vision encoder. Removing it: late-training degradation on all 3 seeds.
- **Depth:** 58 x 87, clipped to [0.3, 3] m, latency 3-4 control steps sampled per image, per-pixel noise and per-episode offset
  (each std 3 cm), pixel shuffling and dropout at depth edges, holes, camera pose perturbation up to 2.5 cm / 3 deg per episode,
  robot body rendered as capsules. Control 50 Hz; depth rendered every step. Not stated: field of view, mount position.
- **Proprio history:** last 10 observations of joint pos/vel, base angular velocity, projected gravity, previous action, with noise.
  No base linear velocity.
- **World model:** explicit physical state, 3 x 2048 MLP (LayerNorm, GELU), predicts velocity deltas, 8-step loss with nominal-error
  weights, ~2 training windows per collected transition; terrain enters as 48 body probes (signed distance + normal) **recomputed
  geometrically from the predicted state every imagined step** (ablation: probes 166.7, heightmap 155.8, none 67 out of 185).
- **Policy optimisation:** BPTT H=32, actor gradient clipped at norm 1 and 0.1 per element, Adam beta2 0.95, Muon on hidden layers,
  lr 2e-4, no entropy, imagination noise-free.

Our setup already matches several of these (H=32, gamma .99, nominal-error decoder weights, terrain recomputed at the integrated
pose, 50 Hz, noise 0.1 in the sim) [M]. What we lack: a deployable actor, a renderer, the alignment term, and SVM's model scale.

## 3. Design

### 3.1 The deployable actor (student)
- **Inputs:** depth image (start 48 x 64, SVM's 58 x 87 if cheap enough), proprio history (10 steps of gyro, gravity, joint pos/vel,
  last action, all with noise; **no linvel, no force, no contacts**), goal direction and distance from noisy odometry
  (drift model: per-episode bias + random walk).
- **Encoders:** depth CNN (3 conv layers, ~32 channels, as our heightmap CNN) + MLP over the flattened proprio history -> latent `z_s`.
  A GRU instead of the flat history is the fallback if 10 steps are not enough (memory of terrain the camera no longer sees; the
  front legs pass out of view before the hind legs reach a step).
- **Action head:** shared with the privileged teacher (SVM). The teacher's latent `z_t` is the input to the same head.

### 3.2 The privileged teacher
- Today's D2A01 agent, unchanged except that its policy also goes through an encoder -> latent -> shared head structure. Its input
  stays `decode(encode(obs))` + goal + heightmap (privileged; fine, it is never deployed).
- Teacher and student are trained together (single stage, SVM). Fallback: freeze the best teacher checkpoint and train only the student.

### 3.3 Depth in imagination (the key piece)
- Our terrain is one MuJoCo heightfield (5 cm cells) [M], so depth is a **ray-march over a 2-D height grid in JAX**: for each pixel,
  step along the ray from the camera pose until it goes below the terrain height (bilinear lookup we already use for the heightmap),
  then refine by bisection. No mesh, no MuJoCo renderer. The same function serves the simulator and imagination.
- In imagination the camera pose comes from the integrated base pose and decoded orientation (we already integrate the pose for the
  reward [M]). Depth input = `stopgrad(render(pose_{t-l}))`, l in {3, 4}.
- The robot body (legs in front of the camera) is ignored at first; add capsules from decoded joint angles if the camera sees the
  legs at the chosen mount.
- **Cost check first:** 2048 envs x 48 x 64 px x ~64 march steps ~ 400M lookups per step. One imagination batch of 1024 x 32 steps is
  ~100M px. Measure on the RTX PRO 6000 before choosing the resolution; render depth at 10 Hz in the sim (hold the last frame) if
  rendering every 50 Hz step is too slow, and do the same in imagination.

### 3.4 Losses
- Teacher: today's objective (imagined return via PODS, anchor 0.1 from it 3000).
- Student: the same imagined return through the same world model, with its own imagined rollouts from real start states, + latent
  alignment `0.1 * mean ||z_s - stopgrad(z_t)||^2` on those rollouts.
- Shared head: updated by both returns.
- **Anchor ("reference policy") for the student:** the teacher is a stable reference that a self-EMA anchor is not (D2A01 seed 7 froze
  at ~.65 under the self anchor [M]). The alignment term is that anchor; an action-space version
  `||pi_s(.) - stopgrad(pi_t(.))||^2` on real states is the cheaper fallback (that is DAgger-like distillation).

### 3.5 World model: wider and trained more (from SVM; also helps the teacher)
- **Update ratio:** the `tiles` preset collects 2 steps per env per iteration (4,096 transitions; a 12k run is 49.2M env steps [M]),
  and we train the model on 8 x 512 eight-step windows per iteration, i.e. ~1 window per transition; SVM ~2 [M, L]. So the ratio
  gap is only ~2x (an earlier estimate of 24x used the config default of 24 collect steps and was wrong). Try `train.wm_updates` 16
  first; the width is the larger difference.
- **Width:** `wm.pred_hidden=1024`, then 2048 if 1024 helps (dynamics only; the encoder stays).
- **Body probes:** replace "heightmap at the base pose" in the dynamics input by signed heights under each decoded foot and a few body
  points, recomputed from the integrated pose each imagined step (SVM's strongest ablation). We decode foot positions relative to the
  base already (`feet_rel`) [M].
- These are teacher-side changes that should land before or in parallel with the student, as single arms on the privileged task.

### 3.6 Noise and randomisation (training-time, sim and imagination alike)
Depth as SVM (section 2). Proprio: Playground's existing sensor noise on the 48-d state [M]. Odometry: per-episode goal-position bias
(~0.1 m) + random walk. Physics: our existing domain randomisation (`env.domain_randomization`) [M]. Camera mount pitch randomised.

## 4. Milestones (each with a pass/fail test)

| # | What | Test | GPU |
|---|---|---|---|
| P0 | Held-out evals of D2A01T and D2A01S7 | **done**: D2A01T .853, D2A01S7 .605; teacher = **D2A01 `ckpt_final` (.885)** | done |
| P1 | Heightfield depth renderer in JAX + tests (matches MuJoCo's own depth render on a few poses to < 1 cm) + throughput at 2048 envs | renderer correct; cost per step known | ~0.5 h |
| P2 | Deployable-observation plumbing: `ac.student_obs` (proprio history, noisy odometry goal), depth in the env obs, replay stores depth or re-renders from `aux` | tests on CPU | none |
| P3 | **Bounds** with the teacher frozen: (a) blind student (proprio history only), (b) student with a noisy 12 x 8 heightmap instead of depth, both by action distillation on real rollouts | (a) gives the floor, (b) the ceiling for perception | 2 runs |
| P4 | **Depth student by distillation** (teacher frozen, DAgger on real rollouts) | the standard recipe; first deployable number | 1 run |
| P5 | **Depth student through imagination** (SVM route: rendered depth at imagined poses, imagined return + alignment, shared head, teacher co-trained) | beats P4 and the deployable PPO baseline (P6) | 1-2 runs |
| P6 | **Deployable PPO baseline:** PPO teacher (.897) -> same depth student by DAgger | the fair bar for the deployable setting | 1 run |
| P7 | World-model upgrades (3.5) as single arms on the privileged task, folded into P5 if they help | held-out vs D2A01T | 2-3 runs |
| P8 | Robustness: depth latency/noise sweep, held-out terrain seeds, odometry drift sweep | degradation curves | evals |

Order: P0, P1, P2 (no GPU) can run in parallel; then P3 -> P4 -> P6 -> P5; P7 alongside when a slot is free.
Win condition for the deployable phase (proposal): P5 held-out success >= the deployable PPO baseline (P6) on two seeds.

## 5. Risks and open questions
- **Rendering cost** could dominate (Agarwal et al. report ~400x slower with depth [L]); P1 measures it before anything is built on it.
- **Odometry:** a goal 3 m away needs position estimates good to ~0.3 m at the end; our success radius is 0.5 m. Leg odometry on stairs
  drifts; this may need a waypoint/heading task instead of a position goal for hardware.
- **Seed sensitivity of the teacher:** D2A01 replicated on seed 8 only. The student inherits that; P0 decides, and a teacher that is
  checkpoint-selected (best) is acceptable as it is frozen in P3-P4.
- **Camera field of view:** a head camera does not see under the body; stairs_up and climb_up need memory (GRU) or a wide downward FOV.
- **Hardware:** this plan stops at simulation. Sim-to-real (motor model, latency, depth artefacts of a real stereo/ToF sensor) is a
  separate project.
- **Unverified for us:** that SVM's single-stage recipe transfers from a humanoid tracking task with a reference motion to goal reaching
  without one; the alignment term assumes the teacher's latent is a good target, which for a JEPA latent is untested.
