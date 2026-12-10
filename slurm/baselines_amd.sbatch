#!/bin/bash
# Fair baselines on AMD (2 GPUs): PPO (curriculum on, 4500 its, the P3 recipe) and the plain-state mimic agent (eta 0.05, 6000 its).
#   cd ~/jpw_baselines && sbatch slurm/baselines_amd.sbatch
#SBATCH --job-name=baselines
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs runs
source "$HOME/venvs/jpw/bin/activate"
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 MUJOCO_GL=disable WANDB_MODE=disabled PYTHONPATH="$PWD"
HIP_VISIBLE_DEVICES=0 python -u -m jpw.ppo --preset tiles --set env.num_envs=2048 --iters 4500 --eval-every 250 --eval-episodes 256 \
  --seed 0 --run-name ppo_curriculumon_4500it_seed0 --out-dir runs > logs/ppo_curriculumon_4500it_seed0.log 2>&1 &
HIP_VISIBLE_DEVICES=1 python -u -m jpw.train --preset tiles --run-name mimic_eta0.05_6k_seed0 --set train.agent=mimic ac.pods_eta=0.05 \
  ac.cot_clip=3.0 env.curriculum=false env.num_envs=2048 train.iters=6000 train.eval_every=500 train.eval_episodes=1024 \
  train.ckpt_every=500 train.ckpt_overwrite=true train.log_every=50 train.out_dir=runs train.wandb_mode=disabled train.seed=0 \
  > logs/mimic_eta0.05_6k_seed0.log 2>&1 &
wait
