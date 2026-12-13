#!/bin/bash
# ARCHIVED 2026-12-13 (dip-investigation script, Round 1; the dip is no longer a goal, paths/flags may be stale). See docs/HANDOFF.md.
# Degradation experiments: N independent from-scratch runs, three per GPU (QOS: 3 GPUs per job; group limit left 2), in a single job (QOS allows 1 running job).
#   sbatch --gres=gpu:2 slurm/dg_multi.sbatch
#SBATCH --job-name=dg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "$HOME/venvs/jpw/bin/activate"
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 MUJOCO_GL=disable WANDB_MODE=disabled
BASE="env.num_envs=2048 wm.batch=512 ac.batch=1024 wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02 wm.pred_horizon=8 train.eval_every=500 train.ckpt_every=500 train.log_every=50 train.out_dir=runs train.wandb_mode=disabled train.iters=${ITERS:-8000}"
run() { # gpu name seed extra...
  g=$1; n=$2; s=$3; shift 3
  HIP_VISIBLE_DEVICES=$g python -u -m jpw.train --preset tiles --run-name "$n" --set $BASE train.seed=$s "$@" > "logs/$n.log" 2>&1 &
}
run 0 A0 1
run 0 A1 1 ac.cot_clip=3
run 0 A2 1 train.lr_decay_iters=${ITERS:-8000}
run 1 A3 1 ac.horizon=16
run 1 A4 1 env.curriculum=false
run 1 A5 2
wait
