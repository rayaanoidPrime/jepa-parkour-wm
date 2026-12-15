"""Mimic -> JEPA ladder arms (flags for jpw.train; run names are descriptive).

agent=mimic (a plain physical-state world model, actor on the exact state) reaches 0.80-0.86; the JEPA agent peaks at
0.75-0.80 and then collapses. Each rung starts from the JEPA agent configured as close to mimic as the code allows and adds
ONE JEPA ingredient, to find which one breaks it. All rungs: seed 7, 6k iterations, PODS 0.05, clip 3, curriculum off
(same as the mimic baseline and the base control).

  L1  state input, decoder-only latent world model   latent dynamics trained by the exact-state decoder + contact heads only
                                                     (no JEPA loss, no VICReg, no aux heads, no ensemble), actor/critic on the
                                                     decoded exact state like agent=mimic
  L2  L1 + JEPA objective                            + EMA-target latent prediction loss + VICReg
  L3  L2 + model-exploitation controls + aux heads   + ensemble disagreement penalty, latent noise, reward/continue heads
                                                     (= the full JEPA agent with a state-input policy)
  L4  L3 with the latent as policy input             (= the base control; only the policy input differs from L3)

Terrain-aware arms (on the base JEPA agent = the control: latent policy input, full world model; one factor each):
  T1  env.curriculum=true                            success-guided tile sampling
  T2  wm.foot_feat=5                                 5x5 terrain-height patch (5 cm apart) around each decoded foot in the dynamics (TGI's terrain features)

  python tools/arms_ladder.py L1      # prints the jpw.train argument string
"""
from __future__ import annotations

import sys

COMMON = ("env.num_envs=2048 wm.batch=512 ac.batch=1024 wm.pred_horizon=8 env.curriculum=false train.eval_every=500 "
          "train.eval_episodes=1024 train.ckpt_every=500 train.ckpt_overwrite=true train.log_every=50 "
          "train.wandb_mode=disabled train.iters=6000 train.seed=7 "
          "ac.pods=true ac.pods_eta=0.05 ac.pods_steps=4 ac.cot_clip=3.0")
STATE = "ac.state_input=true"
BARE = "wm.jepa_coef=0 wm.var_coef=0 wm.cov_coef=0 wm.reward_coef=0 wm.cont_coef=0 wm.ens=0 ac.unc_coef=0 ac.latent_noise=0"
JEPA = "wm.jepa_coef=1 wm.var_coef=1 wm.cov_coef=0.04"
FULL = "wm.reward_coef=1 wm.cont_coef=1 wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02"

L2 = f"{STATE} {BARE} {JEPA}"
ARMS = {
    "L1": ("jepa_ladder_L1_stateinput_decoderonly_seed7", f"{STATE} {BARE}"),
    "L2": ("jepa_ladder_L2_stateinput_jepaloss_seed7", L2),
    "L3": ("jepa_ladder_L3_stateinput_fulljepa_seed7", f"{STATE} {JEPA} {FULL}"),
    # terrain-aware arms on the base JEPA agent (latent policy input, full world model = the "control"; one factor each);
    # both aim at the weak tiles (stairs_up, climb_up, rough, boxes)
    "T1": ("jepa_control_curriculum_on_seed7", f"{FULL} env.curriculum=true"),           # success-guided tile sampling (PPO needed it)
    "T2": ("jepa_control_footpatch5_seed7", f"{FULL} wm.foot_feat=5 wm.foot_res=0.05"),  # 5x5 terrain patch around each decoded foot in the dynamics
    # all four fixes from the control's per-tile diagnosis stacked on the control (attribution is lost; T1 and T2 are the isolated tests):
    #  1 decoded_input: policy reads [latent, decoded physical state, prev action, contacts]
    #  2 fall-aware imagination: learned continue (fall class x10) + risk head P(fall in rest of window) with an imagined-reward penalty
    #  3 foot patches 5x5 + imagined penalty for feet in contact on/next to step edges
    #  4 curriculum + failure bank (25% of each world-model batch from a persistent per-terrain reservoir of fall windows)
    # round 2: one factor each on the control (S failed and mixed four changes, so its parts are isolated here)
    # D2: L2 (state-input policy, JEPA loss, no FULL extras) but the REAL-env policy input is decode(encode(obs)), not the exact
    # state: same information as the latent control (the encoder reads the obs, privileged block included), and imagination and
    # deployment read the same quantity. Tests "the latent as policy input is what costs the control 7-8 points vs L1/L2".
    "D2": ("jepa_ladder_D2_decodedonly_jepaloss_seed7", f"{L2} ac.decoded_only=true"),
    # D2R: D2 + fall-aware imagination (R1's flags). D2's losses are belly/tilt terminations at obstacles and its imagined survival is optimistic
    # early-mid episode (climb_up .73/.58, stones .54/.31 at t0=64); its progress optimism is gone (imag/real reward 1.04), so unlike on the control
    # (R1) a fall fix should turn into success rather than timeouts.
    "D2R": ("jepa_ladder_D2R_decodedonly_fallaware_seed7",
            f"{L2} ac.decoded_only=true wm.cont_coef=1 ac.learned_cont=true wm.cont_fall_weight=10 wm.risk_loss_coef=1.0 wm.risk_pos_weight=3 ac.risk_penalty=0.5"),
    # D2F: D2 without the unobservable ABSOLUTE foot height: tools/decoder_check.py on D2 seed 7 found feet_z decoded at 9 nominal units RMS (22 on
    # stairs_down; every other group 0.2-0.5), shifting actions by 0.05 rms (0.07-0.08 on stairs_down/climb_up/stones) and dominating the decoder loss.
    # Not fitted (wm.feet_z_weight=0) and masked out of the policy input (ac.mask_feet_z); foot height relative to the base stays (feet_rel).
    "D2F": ("jepa_ladder_D2F_decodedonly_nofeetz_seed7", f"{L2} ac.decoded_only=true wm.feet_z_weight=0 ac.mask_feet_z=true"),
    # D2T: D2 + a FIXED tile prior that oversamples D2's weak tiles (held-out climb_up .39, stairs_up .75, stairs_down .81, rough .82, boxes .86).
    # Not the success-guided curriculum (T1 hurt: its moving mix). Evaluation stays uniform over tiles.
    "D2T": ("jepa_ladder_D2T_decodedonly_tileboost_seed7",
            f"{L2} ac.decoded_only=true env.type_boost=climb_up:3,rough:2,stairs_up:1.5,stairs_down:1.5,boxes:1.5"),
    # D2H: D2 + a finer policy-only terrain patch (19 x 9 at 5 cm, x -0.3..0.6, y +-0.2; ac.fine_hm): step-edge localisation for
    # stairs_up / boxes / rough / stairs_down, the tiles where D2-12k's best ckpt trails PPO (held-out -.22/-.14/-.12/-.09). Dynamics keep 12 x 8.
    "D2H": ("jepa_ladder_D2H_decodedonly_finehm_seed7", f"{L2} ac.decoded_only=true ac.fine_hm=true"),
    # Late-collapse arms: D2 at 12k on seed 8 (direct comparison with D2-12k seed 8: peak .857 @6000, final .545 held-out).
    # tools/collapse_check.py on that run: the late world model still fits the early policy's data (err@1 1.44 vs 1.48),
    # no dormant units; weight norms grew (actor +40%, wm/critic +20%): the policy broke first, not the model.
    "D2M": ("jepa_ladder_D2M_decodedonly_muon_12k_seed8", f"{L2} ac.decoded_only=true train.optim=muon train.seed=8 train.iters=12000"),
    "D2W": ("jepa_ladder_D2W_decodedonly_wd01_12k_seed8", f"{L2} ac.decoded_only=true train.weight_decay=0.1 train.seed=8 train.iters=12000"),
    # D2I: D2 + INTACT local-intent action head (wm.intent_coef=0.1, gradients into the encoder): action-relevant latent.
    "D2I": ("jepa_ladder_D2I_decodedonly_intent_seed7", f"{L2} ac.decoded_only=true wm.intent_coef=0.1"),
    # D2A: D2 at 12k seed 8 + trust region toward a slow EMA anchor actor (rate 0.9999, ~870-iteration half-life):
    # the policy drifts first in the late collapse; compare with D2-12k / D2M / D2W on the same seed.
    "D2A": ("jepa_ladder_D2A_decodedonly_anchor1_12k_seed8", f"{L2} ac.decoded_only=true ac.anchor_coef=1.0 train.seed=8 train.iters=12000"),
    # Next steps after D2I/D2A (2026-12-15): Muon gave the best checkpoint (.879) and D2T's tile prior the best 6k arm (.836).
    # D2MT: both together (seed 8, 6k: Muon peaks by ~it 2500). D2M7: Muon's second seed (seed 7, 6k). Keep ckpt_best for both.
    "D2MT": ("jepa_ladder_D2MT_decodedonly_muon_tileboost_seed8",
             f"{L2} ac.decoded_only=true train.optim=muon env.type_boost=climb_up:3,rough:2,stairs_up:1.5,stairs_down:1.5,boxes:1.5 train.seed=8"),
    "D2M7": ("jepa_ladder_D2M_decodedonly_muon_seed7", f"{L2} ac.decoded_only=true train.optim=muon train.seed=7"),
    # D2A01: weaker trust region (D2A's coef 1.0 held the policy flat at ~.70 from it 3000; no collapse). 12k seed 8.
    "D2A01": ("jepa_ladder_D2A01_decodedonly_anchor01_12k_seed8", f"{L2} ac.decoded_only=true ac.anchor_coef=0.1 train.seed=8 train.iters=12000"),
    # After D2A01 (held-out final .885, no collapse; PPO .897): its second seed, and D2A01 + the D2T tile prior
    # (remaining gap to PPO is stairs_up -.05 and boxes -.05).
    "D2A01S7": ("jepa_ladder_D2A01_decodedonly_anchor01_12k_seed7", f"{L2} ac.decoded_only=true ac.anchor_coef=0.1 train.seed=7 train.iters=12000"),
    "D2A01T": ("jepa_ladder_D2A01T_decodedonly_anchor01_tileboost_12k_seed8",
               f"{L2} ac.decoded_only=true ac.anchor_coef=0.1 env.type_boost=climb_up:3,rough:2,stairs_up:1.5,stairs_down:1.5,boxes:1.5 train.seed=8 train.iters=12000"),
    "D1": ("jepa_control_decodedinput_seed7", f"{FULL} ac.decoded_input=true"),   # policy reads latent + the model's decoded physical state + prev action + contacts
    "R1": ("jepa_control_riskhead_learnedcont_seed7",                             # fall-aware imagination: learned continue (fall x10) + risk head + imagined-reward penalty
           f"{FULL} ac.learned_cont=true wm.cont_fall_weight=10 wm.risk_loss_coef=1.0 wm.risk_pos_weight=3 ac.risk_penalty=0.5"),
    "B1": ("jepa_control_failurebank25_seed7", f"{FULL} wm.bank_frac=0.25 wm.bank_per_type=2048"),  # persistent per-terrain reservoir of fall windows, 25% of each WM batch
    "N1": ("jepa_control_imagnoise02_seed7", f"{FULL} ac.imag_std=0.2"),           # TGI: action noise 0.2 in imagination only
    "LR1": ("jepa_control_lrdecay_seed7", f"{FULL} train.lr_decay_iters=6000"),    # cosine learning-rate decay to 0.1x over the run
    # from the paper search ('Trust What Repeats', arXiv 2611.27648, preprint): imagination starts prioritised toward low-value (near-failure) states
    "P1": ("jepa_control_priostart_seed7", f"{FULL} ac.start_prio=4 ac.start_prio_temp=1.0"),
    # faithful 'Trust What Repeats': gradient-norm-table start draw (8x candidates, 32 value quantiles) with 1/q weights in actor and critic,
    # per-rollout cap at 10x the batch median in place of the per-step clip
    "P2": ("jepa_control_startdraw_rolloutcap_seed7",
           f"{FULL} ac.start_draw=8 ac.rollout_cap=10 ac.cot_clip=0"),
    # capacity probe: only the latent dynamics (and ensemble members) get bigger; encoder, heads, policy unchanged
    "M1": ("jepa_control_bigpredictor_seed7", f"{FULL} wm.pred_hidden=2048 wm.pred_depth=4"),
    "S": ("jepa_control_allfixes_seed7",
          f"{FULL} ac.decoded_input=true ac.learned_cont=true wm.cont_fall_weight=10 wm.risk_loss_coef=1.0 wm.risk_pos_weight=3 "
          "ac.risk_penalty=0.5 wm.foot_feat=5 wm.foot_res=0.05 ac.edge_penalty=0.05 env.curriculum=true "
          "wm.bank_frac=0.25 wm.bank_per_type=2048"),
}


def name(arm: str) -> str:
    return ARMS[arm][0]


def args(arm: str) -> str:
    return f"--preset tiles --run-name {name(arm)} --set {COMMON} {ARMS[arm][1]}"


if __name__ == "__main__":
    print(args(sys.argv[1]))
