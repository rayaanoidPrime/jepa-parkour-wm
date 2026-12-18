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

### 3.7 Renderer test result (2026-12-16, sandbox sb-44ea, `tools/depth_render_check.py`) [M]
- **Library:** MuJoCo Warp's batch renderer (`mujoco_warp.create_render_context / refit_bvh / render`, depth buffer in
  `rc.depth_data`). Ray-traced, heightfield supported, per-world camera poses. Installed in a separate venv `/marimo/ve10`:
  `uv pip install 'jax[cuda12]' mujoco warp-lang mujoco-warp` resolved to jax 0.12.1 (same as our runs), mujoco 4.1.0,
  mujoco-warp 4.1.0, warp-lang 1.20.1. `mjx.ray` in our mujoco 3.3.7 has no heightfield support, so it is not an option.
- **Correctness:** depth is z-depth (along the camera axis); it matches CPU `mujoco.mj_ray` on the full Go1Tiles heightfield
  (1600 x 1760 cells) to < 0.3 mm on every pixel of 4 random poses.
- **Trap:** the near plane is `vis.map.znear x extent`, and the tile grid's extent is 118.9 m, so every surface closer than ~1.2 m was
  dropped (60-70% of pixels for a downward-looking head camera). Set `znear` explicitly (we used 2 cm).
- **Speed (RTX PRO 6000):** 2048 worlds per call: 3.1 ms at 87 x 58, 2.0 ms at 64 x 48; 1024 worlds: 1.7 / 1.2 ms. Training
  collects 2 steps per iteration (~6 ms); imagination of 1024 rollouts x 32 steps needs 32 sequential calls (~40-55 ms per
  actor update, ~0.3-0.45 s per iteration at 8 updates, vs ~1.35 s per iteration now) [I, from these timings].
- **Zero-copy to JAX** works (`wp.to_jax`).
- **Open issues before using it in training:**
  1. **Version conflict: RESOLVED (2026-12-16).** mujoco 4.1.0 + mujoco-mjx 4.1.0 + **playground 0.0.5** (playground 1.1.0 removed
     `mujoco_playground._src.mjx_env`, which `jpw/tgi_env.py` imports) + mujoco-warp 4.1.0 + warp-lang 1.18.0 install together
     (extra `.[depth]` in `pyproject.toml`). In that environment D2A01 `ckpt_final` scores **.876 / .881 (mean .878) held-out**
     vs .888 / .882 (.885) under mujoco 3.3.7: within eval noise (+-2-3 points), per tile similar (stairs_up .90/.91 vs .93/.93,
     climb_up .82/.89 vs .89/.88). The renderer check passes unchanged in the same environment (< 0.3 mm, 3.1 ms per 2048).
     So the simulator can move to 4.1 for the depth phase; the AMD cluster stays on 3.3.7 (no Warp there).
  2. **Inside `jax.jit` / `lax.scan`: RESOLVED (2026-12-16).** `jpw/depth.py` wraps the render as a Warp `jax_callable`
     (`DepthCamera(...)(pos, quat)`), so it runs inside jitted scans (not under `jax.vmap`: call it on the whole batch).
     Eager, jit and scan outputs are identical and match CPU `mj_ray` exactly (64 pixels); 32 sequential renders of 1024 images
     inside one jitted scan take 57 ms. Collection with depth: observe 1.7 ms, teacher 0.5 ms, env step 4.8 ms per step at
     1024 envs; a DAgger iteration (8 steps + 8 updates) about 0.1 s after a ~50 s compile. Trap: `MjSpec` heightfield
     `userdata` only satisfies the compiler; the heights must be written into `mjm.hfield_data` after `compile()`.
  3. **NVIDIA only (not fixable without our own renderer):** depth training cannot run on the AMD MI300X cluster. The
     `hmap` and `none` student modes do not import Warp and run anywhere.
- **Heightfield export used by the test** (run in the working venv):
  `python -c "import numpy as np, mujoco; from jpw import tgi_env; env,_=tgi_env.build_env(0,0.0,0.2,0.05); m=env._mj_model;
  g=[i for i in range(m.ngeom) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_HFIELD][0]; h=m.geom_dataid[g]; nr,nc=m.hfield_nrow[h],m.hfield_ncol[h];
  a=m.hfield_adr[h]; np.savez('/marimo/tiles_hfield.npz', data=m.hfield_data[a:a+nr*nc].reshape(nr,nc), size=m.hfield_size[h], pos=m.geom_pos[g], nrow=nr, ncol=nc)"`
- **Noise:** no library found; copy SVM's depth settings (section 2) and DTC's elevation-map noise (arXiv 2309.15462) by hand.

## 4. Milestones (each with a pass/fail test)

| # | What | Test | GPU |
|---|---|---|---|
| P0 | Held-out evals of D2A01T and D2A01S7 | **done**: D2A01T .853, D2A01S7 .605; teacher = **D2A01 `ckpt_final` (.885)** | done |
| P1 | Depth renderer: **use MuJoCo Warp's batch renderer, do not write our own** | **done 2026-12-16** (section 3.7): matches CPU `mj_ray` to < 0.3 mm; 2048 x 87x58 in 3.1 ms | done |
| P2 | Deployable-observation plumbing | **done 2026-12-16**: `jpw/student.py` `Sensors` (10-step proprio history without linvel/command, odometry random walk -> goal features, terrain delayed 3 steps: depth / noisy heightmap / none), `tests/test_student.py` | done |
| P3 | **Bounds** with the teacher frozen: (a) blind student (proprio history only), (b) student with a noisy 12 x 8 heightmap instead of depth, both by action distillation on real rollouts. **Done 2026-12-16** (`python -m jpw.student --terrain none|hmap`): blind **.642** held-out (best), noisy heightmap **.750** (final) | (a) gives the floor, (b) the ceiling for perception | done |
| P4 | **Depth student by distillation** (teacher frozen, DAgger on real rollouts) | **Done 2026-12-16** (`--terrain depth`): **.744** held-out (best), .737 final; matches the heightmap student; all three plateau ~14 points under the teacher (.885). RESULTS section 3 | done |
| P5 | **Depth student through imagination** (SVM route: rendered depth at imagined poses, imagined return + alignment, shared head, teacher co-trained) | First configuration run 2026-12-17 (`jpw/student_imag.py`, frozen teacher/world model/critic, pods_eta .05, align .1, DAgger 1.0): **.711 held-out, below its DAgger start (.750)**. Diagnostic 2026-12-17 (`tools/student_imag_check.py`): not exploitation (imagined student reward below real); imagined inputs drift (depth ~.14 m off by step 8, actions 40-55% of spread). Next: horizon 8; then ground the imagined camera pose (orientation); co-training the world model is lower priority | 1 run so far |
| P6 | **Deployable PPO baseline:** PPO teacher (.897) -> same depth student by DAgger | **Done 2026-12-16 (mahamathi): .823 held-out (best), .818 final**; gap .33 is its weak tile. The bar for P5 | done |
| P7 | World-model upgrades (3.5) as single arms on the privileged task, folded into P5 if they help | held-out vs D2A01T | 2-3 runs |
| P8 | Robustness: depth latency/noise sweep, held-out terrain seeds, odometry drift sweep | degradation curves | evals |

Order: P0, P1, P2 (no GPU) can run in parallel; then P3 -> P4 -> P6 -> P5; P7 alongside when a slot is free.
Win condition for the deployable phase (proposal): P5 held-out success >= the deployable PPO baseline (P6) on two seeds.

## 4b. Why P5 fails, and what the literature does instead (web research 2026-12-18)
No published method fine-tunes an already-distilled depth student through a *frozen* world model with a *frozen teacher critic*.
Every method that trains a perceptive / partially observed policy in imagination refits the world model on the policy's own data and
trains a critic for the policy being trained (Super Visual Mimic arXiv 2612.23596; TGI 2611.41771; Scaffolder 2405.14853; DreamMimic
2608.22278). Our symptom is reported almost verbatim by Rudin et al., Parkour in the Wild (2505.11164): after distilling a depth student,
"Done naively, the performance of the policy steadily degrades once the RL loss is applied"; fixed by a critic warm-up with the policy
frozen, action noise during distillation, a low initial std and conservative hyper-parameters; payoff +10 points, matching the experts.

Our likely causes, in order: (1) the student's lambda-return bootstraps with the *teacher's* critic, which values states as if the
teacher acts next; (2) the frozen world model is inaccurate on the student's states (imagined reward -.115 vs real .001); (3) the
student has **no depth memory** (one delayed frame + 10 proprio steps), which the literature ties to losing stairs and climbs
(Robot Parkour Learning: MLP student 0% vs GRU 86% on climb; NVM: +8 points on stairs from memory; Agarwal 2022: the GRU "implicitly
tracks the terrain under the robot"); our weakest student tiles are exactly stairs_up and climb_up.

Ranked remedies:
| # | Remedy | Evidence | Cost |
|---|---|---|---|
| R1 | Recurrent depth student (GRU over CNN features, DAgger with truncated BPTT), optional belief-decoder loss for the heights under the body | strong (Zhuang 2023, Agarwal 2022, NVM, Miki 2022) | code + 1 DAgger run per teacher  **done 2026-12-18:** PPO teacher .823 -> **.864**, D2A01 teacher .750 -> .764 (RESULTS 3) |
| R2 | PPO fine-tuning of the DAgger student in the simulator, Parkour-in-the-Wild style: critic warm-up with frozen actor, asymmetric privileged critic, low std, action noise during DAgger | strong (Rudin 2025; Xing 2024) | code + 1 run; loses the imagination argument |
| R3 | Keep P5 but fix it: student-side critic warmed up first, world model refitted on student rollouts, RL term small and late (imitation-dominant), latent alignment as in SVM | moderate, indirect (SVM, Scaffolder, DreamMimic) | larger code change |
| R4 | Adaptive per-state teacher weighting instead of the fixed 0.1 (ADVISOR, TGRL); more imitable teacher (Student-Informed Teacher, A2D) | moderate, no locomotion numbers | medium |
| R5 | World model as a memory/perception module for a PPO student (WMP 2409.16784) | moderate, one paper | medium |
Sources and quotes: this conversation's research notes; key ones are cited above by arXiv id.

## 5. Risks and open questions
- **Rendering cost:** measured, small (section 3.7). The integration cost (mujoco version, jit boundaries) is the real risk now.
- **Odometry:** a goal 3 m away needs position estimates good to ~0.3 m at the end; our success radius is 0.5 m. Leg odometry on stairs
  drifts; this may need a waypoint/heading task instead of a position goal for hardware.
- **Seed sensitivity of the teacher:** D2A01 replicated on seed 8 only. The student inherits that; P0 decides, and a teacher that is
  checkpoint-selected (best) is acceptable as it is frozen in P3-P4.
- **Camera field of view:** a head camera does not see under the body; stairs_up and climb_up need memory (GRU) or a wide downward FOV.
- **Hardware:** this plan stops at simulation. Sim-to-real (motor model, latency, depth artefacts of a real stereo/ToF sensor) is a
  separate project.
- **Unverified for us:** that SVM's single-stage recipe transfers from a humanoid tracking task with a reference motion to goal reaching
  without one; the alignment term assumes the teacher's latent is a good target, which for a JEPA latent is untested.
