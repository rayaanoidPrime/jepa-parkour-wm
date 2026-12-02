#!/bin/bash
# Train the JEPA world model + terrain-grounded policy on Go1Tiles on AMD GPUs (see README.md):
#   sbatch slurm/train.sbatch --preset tiles_smoke                 # short check, one GPU
#   sbatch --gres=gpu:2 --cpus-per-task=32 --mem=256G slurm/train.sbatch --preset tiles --run-name tiles-long --set \
#       train.num_devices=2 env.num_envs=2048 wm.batch=1024 ac.batch=2048 train.iters=20000 \
#       train.lr_decay_iters=20000 train.ckpt_every=2000 train.log_every=50 train.wandb_group=tiles-long
# Extra sbatch flags (partition, account, time) go on the sbatch command line.
#SBATCH --job-name=jpw
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f cluster.env ] && source cluster.env

if [ -n "${JPW_MODULES:-}" ]; then
  # shellcheck disable=SC2086
  module load ${JPW_MODULES}
fi
source "${JPW_VENV:-$HOME/venvs/jpw}/bin/activate"

# JAX on ROCm: avoid XLA command buffers (per AMD's MJX guide). Training never renders, and
# MUJOCO_GL=egl segfaults on import on this cluster, so disable MuJoCo's GL entirely.
# Triton GEMM kernels return wrong results on this ROCm stack (MJX gets NaNs on ~75% of envs), so turn them off.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
# Leave GPU memory outside XLA's pool for NCCL / hipsolver (they failed to allocate with the default 75% pool: "Failed to CUDA calloc").
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}"
export MUJOCO_GL="${MUJOCO_GL:-disable}"
# W&B host: your runs live on wandb.ai (newer wandb defaults to another host).
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"

# W&B: log live when the node can reach wandb, otherwise offline (sync later with `wandb sync <run dir>`).
if [ -z "${WANDB_MODE:-}" ]; then
  if curl -s --max-time 5 -o /dev/null https://api.wandb.ai; then
    export WANDB_MODE=online
  else
    export WANDB_MODE=offline
  fi
fi

echo "job=${SLURM_JOB_ID} node=$(hostname) wandb=${WANDB_MODE} args: $*"
rocm-smi --showproductname 2>/dev/null | head -n 20 || true

srun python -u -m jpw.train "$@"
