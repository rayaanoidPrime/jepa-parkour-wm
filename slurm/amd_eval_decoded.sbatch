#!/bin/bash
# No-training test of the decoded-only policy input (ac.decoded_only, arm D2) on an existing state_input checkpoint:
# held-out eval (terrain seeds 1, 2; 1024 episodes) of the SAME checkpoint twice, once with the exact-state input it was
# trained with and once with the state decoded from the encoder, decode(encode(obs)). If the decoded number is close to the
# exact one, the latent JEPA model's own state readout is a good enough policy input and D2 is worth a 6k run.
#   cd ~/jpw_baselines && CKPT=runs/jepa_ladder_L3_stateinput_fulljepa_seed7/ckpt_best.pkl sbatch --export=ALL slurm/amd_eval_decoded.sbatch
#SBATCH --job-name=jepa_eval_dec
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
source "$HOME/venvs/jpw/bin/activate"
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 MUJOCO_GL=disable WANDB_MODE=disabled PYTHONPATH="$PWD"
CKPT="${CKPT:?set CKPT=runs/<run>/ckpt_*.pkl}"
TAG="$(basename "$(dirname "${CKPT}")")_$(basename "${CKPT}" .pkl)"
for MODE in false true; do
  for TS in 1 2; do
    echo "== ${CKPT} ac.decoded_only=${MODE} terrain_seed ${TS}"
    python -u -m jpw.eval --ckpt "${CKPT}" --episodes 1024 --num-envs 256 --set env.terrain_seed=${TS} ac.decoded_only=${MODE}
  done
done > "logs/heldout_decoded_${TAG}.log" 2>&1
