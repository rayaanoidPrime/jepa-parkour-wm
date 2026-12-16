# jepa-parkour-wm

> **Start here: `docs/STATUS.md`** (where the project stands, decisions, current recipe, next steps). Index of all docs: `docs/README.md`.

Train a **JEPA-style world model** of a Unitree Go1 in MuJoCo MJX, and a **goal-reaching policy inside it** with
imagined rollouts, on a grid of procedural terrains (stairs, slopes, boxes, rough ground, stepping stones, climbs,
gaps). Best result so far: a policy reading the model's decoded state reaches .885 held-out success (PPO .897), see `docs/STATUS.md`. It follows Terrain-Grounded Imagination (TGI) and SuperMimic: the policy
learns by backpropagating through the learned world model (trained jointly, not frozen). The stack is JAX + MuJoCo MJX (MuJoCo Playground) on AMD
MI300X under ROCm (bare-metal virtualenv, no container), Slurm for jobs, Weights & Biases for tracking.

`docs/RESULTS.md` has every measured number and `docs/archive/findings.md` is the chronological research log. Code for setups that were removed from this tree
(corridor parkour env, deployable student actor, rollout export, nabla-Mimic experiments) is at git tag `pre-cleanup`.

## Method

| Piece | What it does |
| --- | --- |
| Encoder `(o_t, heightmap) -> z_t` | MLP + heightmap CNN, trained against an EMA target encoder (V-JEPA, TD-MPC2) |
| Dynamics `(z_t, a_t, terrain) -> z_{t+1}` | Residual latent dynamics conditioned on the heightmap at the robot's pose, rolled out open-loop for `K` steps |
| Anti-collapse | VICReg variance + covariance terms on `z` |
| Heads | Exact physical state decoder (velocities, gravity, joint state, foot state), per-foot contact, and auxiliary reward / continue heads |
| Reward | AME2 goal-reaching reward computed analytically from the decoded state (`jpw/goal_task.py`) |
| Terrain grounding | In imagination the pose is integrated from decoded velocities; goal features and the heightmap are recomputed there by differentiable bilinear lookups in the true terrain |
| Policy learning | Gradients of lambda-returns through `H`-step imagined rollouts; actor update by PODS regression (per-sample clipped cotangents), critic regresses the returns. Current best: policy reads the decoded state, plus a weak trust region to a slow copy of the actor |
| Curriculum | Optional success-guided sampler (`jpw/curriculum.py`, off in current runs) and a fixed tile prior (`env.type_boost`) |

Code map (`jpw/`): `tgi_env.py` (Go1Tiles env, per-episode respawn), `terrain_grid.py` (the 11 x 10 tile grid),
`goal_task.py` (pose integration, goal features, reward), `go1_state.py` (physical-state layout), `models.py`,
`agent.py` (losses and updates), `replay.py`, `collect.py`, `train.py` (loop), `eval.py`, `curriculum.py`,
`parallel.py` (multi-GPU), `randomize.py` (domain randomisation), `checkpoint.py`, `tracking.py` (W&B), `config.py`
(presets, `--set a.b=value` overrides), `envs.py` (adapter that adds goal features, heightmap noise, contact flags),
`mimic.py` (plain physical-state baseline agent, `agent=mimic`), `ppo.py` (model-free PPO baseline), `diagnose.py` (per-tile
model/optimism diagnostics), `spec.py`, `tracker_eval.py`, `video.py`. Experiment arms: `tools/arms_ladder.py`, `tools/arms_failurebank.py`.

## Setup

1. `cp cluster.env.example cluster.env`, fill it in, and make sure you can ssh to the cluster.
2. On a cluster login node, from the repo root: `bash scripts/setup_cluster_env.sh` (builds `~/venvs/jpw` with uv).
3. Once: `source ~/venvs/jpw/bin/activate && wandb login`.

## Running

> Current practice (2026-12-16): 6k/12k-iteration single-seed arms from `tools/arms_ladder.py`, launched with `slurm/amd_pair.sbatch` (AMD) or `tools/run_detached.sh` (molab), one overwritten checkpoint (`train.ckpt_overwrite=true`), held-out eval with `slurm/amd_eval.sbatch`. The commands below are the original generic ones; the 20k `tiles-long` run is historical. See `docs/STATUS.md`.

```bash
# short check on real MJX envs (about a minute on one GPU)
sbatch slurm/train.sbatch --preset tiles_smoke

# the big run: 2 GPUs, 2048 envs, 20000 iterations. UNTESTED on Go1Tiles with 2 GPUs: the multi-GPU path ran on the
# corridor env (0.69 s per iteration at 2048 envs, so about 4 h) and in the CPU test here, so first run
#   sbatch --gres=gpu:2 slurm/train.sbatch --preset tiles_smoke --set train.num_devices=2 env.num_envs=256
sbatch --gres=gpu:2 --cpus-per-task=32 --mem=256G slurm/train.sbatch --preset tiles --run-name tiles-long --set \
  train.num_devices=2 env.num_envs=2048 wm.batch=1024 ac.batch=2048 \
  train.iters=20000 train.lr_decay_iters=20000 train.ckpt_every=2000 train.log_every=50 \
  train.wandb_group=tiles-long

# evaluate a checkpoint: success per terrain type and level, and why episodes end
sbatch slurm/eval.sbatch runs/<run>/ckpt_final.pkl     # add --set env.terrain_seed=1 for held-out terrain
[TYPES="stones gap"] sbatch slurm/eval_types.sbatch runs/<run>/ckpt_final.pkl   # only some tile types
```

`train.resume=runs/<run>/ckpt_<it>.pkl` continues a run (the replay buffer is not saved, so a resume starts with an empty buffer). Any config field can be overridden with
`--set section.key=value` (see `jpw/config.py`). The `tiles` preset sets `env.pit_scale=0.2` (shallow pits made the gap
tiles learnable) and `env.stones_share=0.05` (stepping stones stayed at ~0% success, so their default 25% share only
wasted episodes).

Key W&B metrics: `env/ep_return` and `env/reward_per_step` (real simulator performance), `ac/imag_return`,
`wm/jepa`, `wm/pred_err_k1` / `wm/pred_err_kK`, `wm/latent_std` (must stay well above 0), `wm/phys*` (decoder errors),
`wm/contact_acc`, `cur/*` (curriculum: per-type success and mean level), `perf/env_sps`.

## Multi-GPU

`train.num_devices=N` (0 = every allocated GPU) runs data-parallel on one node: envs and the replay buffer are sharded
along the env axis, parameters are replicated, gradients are averaged. `env.num_envs`, `wm.batch` and `ac.batch` are
global and must divide evenly by N. The log ends with `replica sync check`, which should print 0. The VICReg terms
are computed on each device's local batch.

## Tests

`pip install -e ".[test]" && pytest tests`. The agent / goal-task / terrain / curriculum tests are pure JAX; the
pipeline and multi-device tests need MuJoCo + MuJoCo Playground (skipped otherwise) and run on CPU (about 5-10 min).
On the cluster use a login node with `JAX_PLATFORMS=cpu`.
