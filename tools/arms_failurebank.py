"""Next JEPA arms: every one includes the persistent per-terrain failure bank (wm.bank_frac) and adds one idea from the
TD-MPC2 / Puppeteer / world-model-robustness literature. First seed only; a second seed only for arms that hold within
~0.08 of their peak at iteration >= 7000.

  python tools/arms_failurebank.py list
  python tools/arms_failurebank.py cmd bank0.25_criticens5     # prints the jpw.train argv tail for an arm

On molab launch with subprocess.Popen(start_new_session=True) (see docs/roadmap addendum); XLA_PYTHON_CLIENT_MEM_FRACTION 0.3.
"""
from __future__ import annotations

import sys

BASE = ("env.num_envs=2048 wm.batch=512 ac.batch=1024 wm.pred_horizon=8 env.curriculum=false train.eval_every=1000 "
        "train.eval_episodes=1024 train.ckpt_every=500 train.log_every=50 train.wandb_mode=disabled train.iters=10000 "
        "wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02 train.seed=7 "
        "ac.pods=true ac.pods_eta=0.05 ac.pods_steps=4 ac.cot_clip=3.0")
BANK = "wm.bank_frac=0.25 wm.bank_per_type=2048"
PLAN = "ac.plan_samples=16 ac.plan_horizon=3 ac.plan_iters=1 ac.plan_elites=4"

TRACKER = "/marimo/runs/tracker_velcmd_scaledreward_airtime_seed4/ckpt_final.pkl"   # frozen low level (molab sb-09559209)

# name -> (what it tests, extra flags)
ARMS = {
    "bank0.25_realtd": (
        "value anchoring: critic also regressed on n-step returns of REAL replay rewards (TD-MPC2 value learning)",
        f"{BANK} ac.real_td_coef=1.0 ac.real_td_n=8"),
    "bank0.25_criticens5": (
        "pessimistic value: 5 critics, bootstrap from the min (TD-MPC2 Q ensemble / RAVL edge-of-reach)",
        f"{BANK} ac.critic_ens=5"),
    "bank0.25_learnedcont": (
        "the model's own fall belief ends imagined rollouts: learned continue head x analytic, fall class weighted 1+10",
        f"{BANK} ac.learned_cont=true wm.cont_fall_weight=10"),
    "bank0.25_mppi16_realtd": (
        "TD-MPC2-style closed-loop MPPI around the actor prior + real-data critic, on top of the bank",
        f"{BANK} {PLAN} ac.real_td_coef=1.0 ac.real_td_n=8"),
    "bank0.25_tdmpc2like": (
        "all TD-MPC2-flavoured pieces together: bank + real TD + critic ensemble min + learned continue + MPPI planner",
        f"{BANK} {PLAN} ac.real_td_coef=1.0 ac.real_td_n=8 ac.critic_ens=5 ac.learned_cont=true wm.cont_fall_weight=10"),
    "bank0.25_tgicut": (
        "TGI gradient cut at unsupported touchdowns (needs 3x3 foot terrain patches in the dynamics)",
        f"{BANK} wm.foot_feat=3 ac.cut_eta=0.3"),
    "hier_bank0.25": (
        "Puppeteer hierarchy: JEPA agent emits a 3-d velocity command, frozen PPO tracker (tracker_velcmd_scaledreward_airtime_seed4) walks; bank on",
        f"{BANK} env.cmd_mode=2 env.goal_rate_weight=0.0 env.tracker_ckpt={TRACKER}"),
}


def name(arm: str) -> str:
    return f"jepa_pods0.05_{arm}_seed7"


def cmd(arm: str) -> str:
    return f"--preset tiles --run-name {name(arm)} --set {BASE} {ARMS[arm][1]}"


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        for a, (why, _) in ARMS.items():
            print(f"{name(a)}\n    {why}")
    else:
        print(cmd(sys.argv[2]))
