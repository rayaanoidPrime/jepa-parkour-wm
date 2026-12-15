#!/bin/bash
# One JEPA arm on GPU 0 and a list of checkpoint evaluations on GPU 1, in ONE job (the QOS allows one running job per user);
# the script waits for both. Each checkpoint in CKPTS is evaluated with 1024 episodes on terrain seeds 0 (training), 1 and 2
# (held-out); `jpw.eval` also loads jpw.ppo checkpoints.
#   cd ~/jpw_baselines && ARM=D2T CKPTS="runs/ppo_curriculumon_4500it_seed0/ckpt_final.pkl runs/mimic_eta0.05_6k_seed0/ckpt_final.pkl" \
#     sbatch --export=ALL slurm/amd_arm_plus_evals.sbatch
#SBATCH --job-name=jepa_arm_ev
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
EVAL_DEV=0
if [ -n "${ARM:-}" ]; then   # ARM empty: evaluations only (submit with --gres=gpu:1; they run on device 0)
  EVAL_DEV=1
  NAME=$(python -c "import sys; sys.path.insert(0,'tools'); import arms_ladder as a; print(a.name('${ARM}'))")
  ARGS=$(python tools/arms_ladder.py "${ARM}")
  HIP_VISIBLE_DEVICES=0 python -u -m jpw.train $ARGS train.out_dir=runs > "logs/${NAME}.log" 2>&1 &
fi
(
  for C in ${CKPTS}; do
    TAG="$(basename "$(dirname "$C")")_$(basename "$C" .pkl)"   # run dir + ckpt name: two ckpts of one run must not share a log
    for TS in 0 1 2; do
      echo "== ${C} terrain_seed ${TS}"
      HIP_VISIBLE_DEVICES=${EVAL_DEV} python -u -m jpw.eval --ckpt "$C" --episodes 1024 --num-envs 256 --set env.terrain_seed=${TS}
    done > "logs/heldout_${TAG}.log" 2>&1
  done
) &
wait
