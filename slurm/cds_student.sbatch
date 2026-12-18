#!/bin/bash
# Deployable-student runs on the CDS mahamathi cluster (NVIDIA; docs/PLAN_DEPLOY.md P4-P6).
#   JOB=dagger_imag  depth DAgger student from D2A01, held-out evals, then the imagination student (P5) from it, held-out evals
#   JOB=ppo_dagger   depth DAgger student from the PPO teacher (P6), held-out evals
#   JOB=imag_h8      P5 with an 8-step imagination horizon, from the existing depth DAgger student, held-out evals
#   JOB=rnn_d2a01    recurrent (GRU 256) depth DAgger student from D2A01 (PLAN_DEPLOY 4b, R1), held-out evals
#   JOB=rnn_ppo      recurrent (GRU 256) depth DAgger student from the PPO teacher (R1), held-out evals
#   JOB=rnn_smoke    40-iteration recurrent depth student, no sync (pipeline check)
# Every run syncs its log and checkpoints to the HF repo every 10 min (token in ~/.hf_token, never printed).
#   cd ~/jpw && JOB=dagger_imag sbatch slurm/cds_student.sbatch
#SBATCH --job-name=jpw_student
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm_%x_%j.out
set -u
cd ~/jpw
PY=~/venvs/depth/bin/python
REPO=rayaanoidpr/jpw-runs
D2A01=runs/jepa_ladder_D2A01_decodedonly_anchor01_12k_seed8/ckpt_final.pkl
PPO=runs/ppo_teacher/ckpt_final.pkl
export HF_TOKEN=$(cat ~/.hf_token)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git log --oneline -1

sync_start() { $PY tools/sync_to_hf.py --repo $REPO --run-dir runs/$1 --log logs/$1.log --every 600 > logs/sync_$1.log 2>&1 & SYNC=$!; }
sync_stop() { kill $SYNC 2>/dev/null; wait $SYNC 2>/dev/null; $PY tools/sync_to_hf.py --repo $REPO --run-dir runs/$1 --log logs/$1.log --once >> logs/sync_$1.log 2>&1; }
heldout() {   # $1 run name
  for C in best final; do for TS in 1 2; do
    echo "== $1 ckpt_$C terrain_seed $TS" >> logs/$1_heldout.log
    $PY -m jpw.student --eval runs/$1/ckpt_$C.pkl --terrain-seed $TS --episodes 1024 2>&1 | grep -E '^(EVAL|TYPES)|Error' >> logs/$1_heldout.log
  done; done
  cat logs/$1_heldout.log >> logs/$1.log   # the synced log then carries the held-out results too
}
dagger() {    # $1 run name, $2 teacher, $3.. StudentCfg overrides
  sync_start $1
  $PY -m jpw.student --teacher $2 --terrain depth --run-name $1 --runs-dir runs --set seed=0 "${@:3}" > logs/$1.log 2>&1
  heldout $1
  sync_stop $1
}

case "$JOB" in
  dagger_imag)
    dagger student_dagger_depth_seed0 $D2A01
    R=student_imag_depth_seed0
    sync_start $R
    $PY -m jpw.student_imag --init runs/student_dagger_depth_seed0/ckpt_final.pkl --run-name $R --runs-dir runs > logs/$R.log 2>&1
    heldout $R
    sync_stop $R
    ;;
  ppo_dagger)
    dagger student_dagger_depth_ppoteacher_seed0 $PPO
    ;;
  imag_h8)
    R=student_imag_depth_h8_seed0
    sync_start $R
    $PY -m jpw.student_imag --init runs/student_dagger_depth_seed0/ckpt_final.pkl --run-name $R --runs-dir runs --set horizon=8 > logs/$R.log 2>&1
    heldout $R
    sync_stop $R
    ;;
  rnn_d2a01)
    dagger student_dagger_depth_rnn256_seed0 $D2A01 rnn=256
    ;;
  rnn_ppo)
    dagger student_dagger_depth_rnn256_ppoteacher_seed0 $PPO rnn=256
    ;;
  rnn_smoke)
    $PY -m jpw.student --teacher $D2A01 --terrain depth --run-name rnn_smoke --runs-dir runs --set rnn=256 iters=40 eval_every=20 eval_episodes=256 2>&1 | grep -vE "Warp|warn|Warning|CUDA|Devices|cuda|Kernel cache" | tail -25
    ;;
  *) echo "unknown JOB=$JOB"; exit 1 ;;
esac
echo JOB_DONE
