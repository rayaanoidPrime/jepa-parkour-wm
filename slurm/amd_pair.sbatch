#!/bin/bash
# Two JEPA arms in ONE job (one GPU each); the script waits for BOTH, so neither is killed when the other finishes.
#   cd ~/jpw_baselines && ARM_A=N1 ARM_B=LR1 sbatch --export=ALL slurm/amd_pair.sbatch
#SBATCH --job-name=jepa_pair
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
i=0
for ARM in "${ARM_A}" "${ARM_B}"; do
  NAME=$(python -c "import sys; sys.path.insert(0,'tools'); import arms_ladder as a; print(a.name('$ARM'))")
  ARGS=$(python tools/arms_ladder.py "$ARM")
  HIP_VISIBLE_DEVICES=$i python -u -m jpw.train $ARGS train.out_dir=runs > "logs/${NAME}.log" 2>&1 &
  i=$((i+1))
done
wait
