#!/bin/bash
# Held-out evaluation (terrain seeds 1, 2; 1024 episodes) + per-tile diagnosis (--late) of finished runs' ckpt_final on one GPU.
#   cd ~/jpw_baselines && RUNS="jepa_control_priostart_seed7 jepa_control_imagnoise02_seed7" sbatch --export=ALL slurm/amd_eval.sbatch
#SBATCH --job-name=jepa_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
source "$HOME/venvs/jpw/bin/activate"
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 MUJOCO_GL=disable WANDB_MODE=disabled PYTHONPATH="$PWD"
for R in ${RUNS}; do
  for TS in 1 2; do
    echo "== ${R} terrain_seed ${TS}"
    python -u -m jpw.eval --ckpt "runs/${R}/ckpt_final.pkl" --episodes 1024 --num-envs 256 --set env.terrain_seed=${TS}
  done > "logs/heldout_${R}.log" 2>&1
  python -u -m jpw.diagnose --ckpts "runs/${R}/ckpt_final.pkl" --episodes 1024 --late > "logs/diag_${R}.log" 2>&1
done
