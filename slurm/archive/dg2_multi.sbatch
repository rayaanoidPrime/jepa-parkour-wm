#!/bin/bash
# ARCHIVED 2026-12-13 (dip-investigation script, Round 2; the dip is no longer a goal, paths/flags may be stale). See docs/HANDOFF.md.
# Round 2: curriculum hypothesis. A4 (curriculum off) was the only arm that held its level after iteration 6500.
#   sbatch slurm/dg2_multi.sbatch
#SBATCH --job-name=dg2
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
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 MUJOCO_GL=disable WANDB_MODE=disabled
BASE="env.num_envs=2048 wm.batch=512 ac.batch=1024 wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02 wm.pred_horizon=8 train.eval_every=500 train.ckpt_every=500 train.log_every=50 train.out_dir=runs train.wandb_mode=disabled train.iters=${ITERS:-8000}"
run() { g=$1; n=$2; s=$3; shift 3
  HIP_VISIBLE_DEVICES=$g python -u -m jpw.train --preset tiles --run-name "$n" --set $BASE train.seed=$s "$@" > "logs/$n.log" 2>&1 &
}
run 0 B0 2 env.curriculum=false
run 0 B1 3 env.curriculum=false
run 0 B2 3
run 1 B3 1 env.sgs_uniform_mix=0.5
run 1 B4 2 env.sgs_uniform_mix=0.5
run 1 B5 1 env.sgs_temperature=8
# per-type / per-level diagnostic of the round-1 checkpoints (curriculum arm vs curriculum off)
(HIP_VISIBLE_DEVICES=1 python -u -m jpw.diagnose --ckpts runs/A0/ckpt_best.pkl runs/A0/ckpt_0007500.pkl runs/A5/ckpt_0007500.pkl runs/A4/ckpt_0007500.pkl runs/A4/ckpt_final.pkl > logs/diag_r1.log 2>&1) &
wait
