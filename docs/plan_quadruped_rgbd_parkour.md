> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> RGB-D (this plan) starts only after the privileged JEPA agent beats the baselines.

# Plan: a generalizing quadruped world model for parkour from an onboard RGB-D camera

Written 2026-12-07 from four full-text literature passes (JEPA/latent world models, vision-based legged parkour,
motion priors/mocap, LLM/coding-agent environment generation) plus our own runs. Evidence tags: [V] read in the paper
text, [I] our inference. Papers that could not be read in full are listed at the end; do not cite them from here.

## 1. What the literature supports

**Parkour skills do not need mocap.** Robot Parkour Learning (2309.05665), Extreme Parkour (2309.14341) and ANYmal
Parkour (2306.14874) get climbs, leaps and gaps from one shaped reward (velocity toward goal/waypoint, energy, alive
bonus, edge clearance) plus exploration tricks. The decisive trick in 2309.05665 is soft (penetrable) obstacles with a
penetration penalty scaled by forward velocity: oracle policies without it score 0% on climb and leap (Table 2) [V].
ANYmal Parkour calls a foot-impact termination essential for climbing down [V]. Mocap/AMP only buys gait style; plain
AMP failed on stairs and obstacles (Wild-AMP 2304.10888, Table II) and the public dog mocap has no jumps [V].

**The standard vision recipe is teacher-student.** Privileged PPO teacher (height scan + physics extrinsics) -> depth
student (CNN + GRU, ~48-64 px at 10 Hz, policy at 50 Hz) distilled with DAgger, with depth noise/latency randomisation.
Depth rendering costs ~400x throughput in Agarwal et al. (2e5 vs 500 steps/s) [V]. Single-stage variants exist
(PIE, WMP, SWAP).

**World models in vision parkour are perception encoders only.** WMP (ICRA 2025) states it does not use the model to
generate rollouts for policy training; JEPLO (2609.15770, arXiv only) detaches the policy from the JEPA. No paper found
trains a legged policy by analytic gradients through a learned latent model. Our setup is therefore new, and
"JEPA matches explicit-state models for this" is unproven [V on the papers read, absence not exhaustive].

**JEPA pieces with textual support:** SIGReg with one weight ~0.09-0.1 (LeWM 2603.19312, JEPLO, PSG-JEPA); AdaLN action
conditioning with 2-3 steps of context and always feeding proprioception (JEPA-WMs 2512.24497); 2-6 step rollout loss;
state-grounding heads (PSG-JEPA 2608.06799); ensemble disagreement as cost (PLDM 2502.14819); occlusion augmentation for
depth (JEPLO). Cautions: every JEPA paper uses 5-15 step horizons and CEM; CEM beats gradient planners in LeWM and
JEPA-WMs; a reconstruction loss routed into the predictor hurt in LeWM (96->86) and DINO-WM (0.92->0.80).

**LLM/coding agents:** only Eurekaverse (2411.01775, real Go1) and FCTS (2610.22619, Spot) show real gains from
LLM-generated terrain, both on Isaac-Gym-style stacks without a world model. Eurekaverse: terrain = Python function
returning a heightfield + 8 goals, validity filter passes ~50%, ~24 h on 8 GPUs, ablations (no feedback, initial/final
envs only) all worse. The UED benchmark on MJX quadrupeds (2610.40364, same stack as ours) finds easy-start + success-driven
Terrain-CL the strong baselines and no method best on both random and held-out levels. Nothing found uses an LLM as a
DAgger-style expert for locomotion.

## 2. Where our own runs stand (privileged heightmap, Go1Tiles)
- JEPA agent: ~0.8 success in ~5.5 h with the curriculum off; curriculum-on degrades late (4/4 runs); the matched
  seed-7 pair is not conclusive yet (E4, curriculum off, also dipped 0.719 -> 0.617 at it=7500).
- Plain-state agent with NablaMimic's per-sample cotangent clip + PODS regression (jpw/mimic.py): ~0.8 in ~2.3 h; best run
  R2 (eta 0.05) holds 0.79-0.86 through it=9500; eta 0.2 plateaus lower; eta 0.1 less steady.
- Both train inside a learned model (no simulator gradients).

## 3. Plan

**TODO (deferred by the user, 2026-12-07):** replicate the privileged baseline with >=3 seeds each for pods_eta 0.05 and
0.1 (12k iterations), run `jpw.diagnose` on the declining runs (E4/E1, R1), add the model-free PPO baseline at matched
wall-clock, and pick defaults. Phase 0 is therefore skipped for now; Phase 1 starts from the single-seed R2 setting
(`train.agent=mimic ac.pods_eta=0.05 env.curriculum=false ac.cot_clip=3`).

**Phase 0 - close out the privileged baseline (days).** Confirm eta 0.05 vs 0.1 with >=3 seeds each to 12k iterations;
run `jpw.diagnose` on E4/E1 and R-run checkpoints (is the late dip model error or policy?); pick defaults; add a model-free
PPO baseline (jpw/ppo.py) at matched wall-clock so every later claim has a reference.

**Phase 1 - agile skills from reward only (1-2 weeks).** Add jump/gap/climb/hurdle tiles. Use the 2309.05665 recipe:
soft-penetration pre-training, edge-clearance penalty, energy term, foot-impact termination for drops, velocity-scaled
penalties. No mocap. Success criterion: per-skill success on a fixed held-out tile set.

**Phase 2 - from heightmap to depth (2-4 weeks).** Our terrain is a heightfield, so depth can be ray-marched analytically
in JAX [I]; no published locomotion throughput exists for MJX/Warp renderers, so measure first. Add the standard noise
(Gaussian + edge dropout + latency + camera pose jitter). Two routes, run both:
(a) Teacher-student: our privileged world-model policy is the teacher; DAgger a CNN+GRU depth student (the proven recipe).
(b) Depth encoder into the world model: train a depth encoder to match the existing heightmap/state-grounded latent (cheap
distillation, PSG-JEPA-style grounding heads), keep the dynamics and imagination training unchanged.
RGB is not needed for geometry; defer it until depth works (RGB-D only adds appearance).

**Phase 3 - generalization (parallel from Phase 1).** Held-out terrain set the generator/agent never sees; checkpoint
selection on a separate validation set (FCTS leaked this). Terrain generation by a coding agent: `make_terrain(difficulty)`
over a fixed primitive library, Eurekaverse validity checks + scripted-policy rollout, tiled-heightfield trick from
2610.40364 (new tiles without recompiling), 50% rehearsal of old tiles, per-terrain success + failure cause + world-model
error as feedback. Compare curricula (easy-start, uniform, success-guided) with 5 seeds each.

**Phase 4 - gait quality (optional).** Energy penalty first. Only if gaits stay jittery: one small AMP style term (papers
use 0.35 task / 0.65 style) from retargeted dog gait clips (IK + left-right mirroring), walking/rough tiles only. No
published AMP + learned-world-model result for quadrupeds exists; treat as research.

**Phase 5 - the JEPA research track (parallel, bounded).** Hypothesis: a grounded latent can match the plain-state agent.
Experiments, each a clean ablation on the privileged task: (1) JEPA + PODS actor update; (2) JEPA with ensemble 1;
(3) SIGReg instead of VICReg+EMA; (4) 2-6 step rollout loss + 300-iteration model-only warmup; (5) shrunken decoder.
Continue with JEPA only if it matches the plain-state agent; otherwise use the plain-state agent as the control agent and
put the latent only on the depth side (Phase 2b).

**Coding agents, concretely.** Terrain generator (Phase 3); experiment runner that writes a prediction card before each
run and compares on velocity/success, not total reward (2603.27416 saw total reward mislead); failure triage from logs.
Not as a DAgger expert: no evidence for it, and the privileged policy already is the teacher.

## 4. Risks
- Horizon 32 exceeds every JEPA setup read; contact-rich analytic gradients are untested in JEPA work.
- Depth sim-to-real gap and rendering throughput dominate cost; budget for it before committing to RGB.
- New generated terrains can outrun the world model; gate on model error, keep rehearsal.
- Agent-generated terrain can be made easy; freeze the evaluator and held-out set.
- Our evals are noisy (+-10-15 points at 256 episodes): use >=3 seeds and 1024-episode evals for decisions.

## 5. Not verified (do not cite from this document)
LeJEPA/I-JEPA/V-JEPA 1/TD-MPC2/DayDreamer/DreamerV3 internals; DAWN and Depth-Regularized JEPA bodies; Text2Reward,
RoboGen, GenSim, GenTe, Genesis, PAIRED, POET; NVM, ViNL, Barkour numbers; MJX/Warp/Genesis locomotion render throughput;
Light-Loco-Parkour, "Now you see that", UA-WMP; dog-mocap dataset licences beyond what is noted.

## 6. Phase 0 outcome (2026-12-07, seed replication still deferred)
- Defaults for Phase 1: `train.agent=mimic ac.pods_eta=0.05 env.curriculum=false ac.cot_clip=3.0` (R2: 0.79-0.86 through 12k its; eta 0.1 runs R1/R4 end ~0.69).
- Diagnostics: R1 (eta 0.1) it=11000 shows exploitation (imagined survival 0.966 vs real 0.887); R2 (eta 0.05) does not (0.989 vs 0.988) and its 32-step error falls over training. JEPA-side E1/E4 diagnosis not done (AMD unreachable).
- PPO with curriculum off: 0% after 73.7M steps (P1). Earlier PPO with curriculum on reached 45-74%, so this is not a fair baseline; rerun with curriculum on before citing.
- Update, PPO baseline P3 (curriculum on, 4,500 its, 221M steps, ~1.9 h): success 0.818, same level as mimic_eta0.05 (0.79-0.86, ~2.3 h, ~far fewer env steps). Per tile PPO is better on stairs_down (.98 vs .86) and worse on gap (.48 vs .96); both fail stones (.02/.04) and are mid on climb_up (.71/.78). Single seed each, 256-episode evals: treat as a tie. P1/P2 (1,500 its) were just too short.
