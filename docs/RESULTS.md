# RESULTS - every number we have (consolidated 2026-12-13, updated 2026-12-16)

Single seeds unless stated; 256-episode evals are +-10-15 points, 1,024-episode +-2-3. Evidence tags: [M] measured, [L] read in a paper. Context, rules and interpretation: `docs/STATUS.md`. Raw logs (verbatim, by era): `docs/results/raw_1_*.txt` (dip era 2026-12-05..08), `raw_2_*` (ablations, failure bank, planner 12-09..10), `raw_3_*` (baselines, hierarchy), `raw_4_*` (control era 12-11..13). Evals before commit `415516a` were biased low (`docs/archive/status_log_2026-12-16.md` section 11).

## 1. Baselines (the bars to beat)

| Agent | Success | Notes |
|---|---|---|
| PPO, curriculum on (`ppo_curriculumon_4500it_seed0`, 4,500 its, 221M steps) | **0.870** at it 4500 (256 eps, training terrain, seed 0). An earlier identical-recipe run P3: 0.818 | per tile (P3): stairs_down .98 stairs_up .96 boxes .99 rough 1.00 slopes/flat 1.00 climb_down 1.00 climb_up .71 gap .48 **stones .02**. Re-measured run: climb_up .82, stones .01. PPO needs ~1,500-2,200 its before it learns at all; 1,500-it runs scored 0. Curriculum off: 0 after 73.7M steps. |
| mimic eta 0.05 (`mimic_eta0.05_6k_seed0` re-measured; R2 original 0.79-0.86 through 12k its) | **0.796** at it 5500 (no it-6000 eval) | original R2 per tile: flat/slopes 1.0, climb_down .99, stairs_up .97, gap .96, rough .96, boxes .94, stairs_down .86, climb_up .78, **stones .04**. eta 0.1 runs ended 0.69 (R4), eta 0.2 plateaus lower. R1 (eta 0.1) showed exploitation (imag surv .966 vs real .887 at it 11000); R2 did not (.989/.988) [M]. |
| TGI (ETH, ANYmal-D; their task, not ours) | 91.0% (Newton) / 81.6% (PhysX) vs PPO 81.2 / 76.4 after 30k its, 5.6 h | [L] numbers read by an agent; includes a success-guided curriculum that tracks ~80% success on the curriculum's own terrain (not a fixed benchmark). Uses a physical-state model + exact terrain lookups, Muon, policy EMA. Ablation: no terrain features -> 15.8% vs 86.5%. |

Both our baselines are single seeds on 256 episodes (+-10-15 points); treat PPO 0.82-0.87 and mimic 0.79-0.86 as a statistical tie.
**Re-measured at 1,024 episodes (AMD job 7883, `jpw.eval` with `load_any`, 2026-12-13) [M]:**
- PPO `ckpt_final`: training terrain (seed 0) **.8945**; held-out seed 1 **.8926**, seed 2 **.9014** (held-out mean **.897**). Per tile held-out: stairs_down .99, stairs_up .98-.99, boxes .99-1.00, rough .98-1.00, slopes/flat 1.00, climb_down 1.00, climb_up .89-.93, gap .86-.88, stones .02-.08. **This is the real bar: ~.90, not .870.**
- mimic `ckpt_final` (it 6000): training terrain (seed 0) **.7783**; held-out seed 1 **.7734**, seed 2 **.7832** (held-out mean **.778**). Per tile held-out: stairs_down .74-.80, stairs_up .68-.73, boxes .85-.87, rough .71-.78, climb_up .51-.56, climb_down .88, gap .96-.99, stones 0-.02, slopes/flat 1.00.
- **Standing at 1,024 episodes, held-out:** PPO .897 > **D2-12k best ckpt .850** > D2 seed 7 .783 ~ mimic .778 > control .745.


## 2. The JEPA experiments, in order (all one seed unless stated; run names are the real ones)

### 2.1 Early history (2026-11 .. 12-07; details in `findings.md`)
- Root cause of the first failures: Playground's Go1 reward is clipped at 0 (0 on 99.7% of steps for an untrained policy) -> unclipped
  reward; the alive bonus then dominated (policy stood still). Goal-reaching AME2 reward with no bonus and a -500/s termination
  penalty fixed that [M, findings 1-2, 10]. Decoder heads + analytic reward beat learned reward heads (mean flat-terrain survival 874 vs
  304 steps), stabilisers (EMA actor, cosine LR decay, element-wise clip, beta2 0.95) fixed falling but not the gait [M].
- `tiles-long` (2 GPUs, 2048 envs, 20k its): corrected eval 75% @2000, 77% @6000, 46% @10000, 43% @16000; NaN at ~17,200 (guards added).
  The **late-training dip** was reproduced on another GPU/seed [M]. Early evals before commit `415516a` were biased by an eval bug (section 11).
- Dip investigation (section "Dip investigation" of `docs/archive/history.md`): ensemble penalty + latent noise helped early learning but not the dip; per-sample
  clip, lr decay, horizon 16, more model updates, replay 300, imag noise all failed or only delayed it. **Curriculum off held the peak in
  the original (non-PODS) agent** (A4 79.7%, C1 84.0% at it 6000; 71/76% at 7500) while 4/4 curriculum-on runs fell to 42-46% at 7500 [M].
- PODS + clip JEPA (`jepa_pods0.05_seed7/8`): peaks 0.70-0.75 at it 3000 then collapse (0.35/0.29 at it 9000); no-aux-heads/no-EMA arm
  `jepa_pods0.05_noauxheads_noema_seed7` peaked **0.799 at it 3000** (the best JEPA number ever) then 0.435 at it 9000; E4 (curriculum off) 0.734
  best, 0.617 at 7500; `phys_coef=5` collapsed to 0.08; replay 500 collapsed; no-JEPA-loss+no-VICReg partially collapsed latents (0.1 success) [M].
- Failure bank (`wm.bank_frac=0.25`): 0.739 at it 2000 -> 0.376 at it 7000; with real-data TD, 5-critic min, TD-MPC2-style planner stack,
  learned continue or TGI cut every variant dipped or failed to learn [M]. An eval-time MPPI planner did **not** recover the dipped
  checkpoint (0.578 vs actor 0.598) [M] -> the model/value beliefs, not only the actor, are at fault.
- Per-tile late diagnosis (done5 ckpt 6000 vs 9000, stairs_down imagined/real survival at t0=128: .96/.88 -> .87/.43) [M]: the model is
  optimistic about falls on exactly the tiles whose real success collapses.
- Hierarchy (Puppeteer-style, `hier_bank0.25_seed7`; JEPA commands a frozen PPO velocity tracker): peak 0.695, 0.587 at it 9000, seed 8 0.70-0.725
  to it 5000 then the sandbox died. The *fall* optimism was absent but imagined reward stayed ~1.0 while real fell 0.38 -> 0.17 (6.2x gap)
  [M, aggregate only]. The tracker is blind to pits (stones 0.97 fall rate at 0.6 m/s), which caps the hierarchy [M].

### 2.2 The 2026-12-11..13 rounds (the user's current goal), **latent policy input unless noted**
Reference **control** `jepa_base_control_6k_seed7`: held-out **0.747 / 0.742** (mean 0.745), training last eval 0.764; weak tiles (held-out,
seeds 1/2): stairs_up .48/.44, climb_up .37/.38, rough .66/.73, boxes .84/.85, stones .10/.05 [M]. Its late diagnosis: success .727,
28% belly/tilt terminations (tilt .114 belly .169), imagined survival late in episodes optimistic (climb_up .92 vs .71 at step 128,
stones .72 vs .30 at 192, stairs_up .76 vs .61 at 192), `feet_z` the worst-predicted group (err@32 3.63), imagined/real reward 1.17 [M].

| Arm (run name) | One change vs control | In-run curve (success by iteration) | Held-out | Verdict |
|---|---|---|---|---|
| `jepa_horizon16matched_seed7` X1 | pred_horizon 16 and imag horizon 16 | 0.000 .005 .042 .069 .181 .004 .000 .104 .005 .022 .036 | - | failed (never learned) |
| `jepa_decoder_stopgrad_seed7` X2 | decoder on detached latents | .005 .046 .007 .026 .177 .101 .105 .307 **.397** 0 0 | - | failed (collapse to 0) |
| `jepa_ladder_L1_stateinput_decoderonly_seed7` | exact-state policy input, decoder-only latent | peak .825 | **.811** | privileged input (excluded) |
| `jepa_ladder_L2_stateinput_jepaloss_seed7` | exact-state input + JEPA loss + VICReg | peak .819 | **.822** | privileged input (excluded) |
| `jepa_ladder_L3_..._fulljepa_seed7` | exact-state input + full JEPA | .771 @4500, best .797 | - | killed at it ~4600 (job ended); tracked L1/L2 |
| `jepa_control_curriculum_on_seed7` T1 | env.curriculum=true | .003 .312 .361 .503 .597 .518 .556 .312 .628 **.705** .699 | .700/.697 | best isolated fix, still < control |
| `jepa_control_footpatch5_seed7` T2 | wm.foot_feat=5 | ends .237 | .259/.245 | failed (not isolated why; diag cannot run on it) |
| `jepa_control_allfixes_seed7` S | decoded input + risk head + learned cont + foot patches + edge penalty + curriculum + bank | peak .287, ends .219 | .092/.086 | failed (stack interfered; 56% tilt terminations) |
| `jepa_control_priostart_seed7` P1 | `ac.start_prio=4` (my unfaithful take on Trust-What-Repeats start draw) | .251 .421 .283 .569 .639 .705 .546 .692 .638 .636 .588 | .701/.690 | failed (< control) |
| `jepa_control_imagnoise02_seed7` N1 | imagination noise 0.2 | peak .591 @3000, ends .067 | .052/.049 | collapsed |
| `jepa_control_startdraw_rolloutcap_seed7` P2 | faithful start draw with 1/q weights + per-rollout cap 10, `cot_clip=0` | .109 .218 .451 .438 .324 .454 .479 .442 .565 .517 .600 | .409/.425 (indep. .413/.411) | failed; tilt 41%, stairs_up .05, climb_up .11, stones 0 |
| `jepa_control_riskhead_learnedcont_seed7` R1 (AMD rerun) | learned continue (fall weight 10) + risk head + penalty 0.5 | .225 .170 .649 .579 .655 .643 **.706** .680 .664 .662 .694 | .676/.673 (log) / reported .685/.691 | no dip, ~6 pts < control; fall optimism fixed, progress optimism left |
| `jepa_control_decodedinput_seed7` D1 (rerun) | latent + decoded state as policy input | .007 .379 .293 .617 .641 .619 .655 .642 .516 .545 **.408** | .505/.494 (other log .493) | collapsed late; imag/real reward 2.43 |
| `jepa_control_failurebank25_seed7` B1 (AMD rerun) | wm.bank_frac=0.25 | .004 .095 .398 .601 .664 .356 .612 .622 .577 .592 **.686** | **not yet run** (job 7872 pending) | unknown |

| **`jepa_ladder_D2_decodedonly_jepaloss_seed7` D2** (sb-48a7) | L2 settings + `ac.decoded_only`: policy reads decode(encode(obs)) (no exact state), not the latent | .345 .605 .716 .720 .762 .724 .774 .768 .742 .762 **.789** (last-3 .764) | **.780/.785 (mean .783)** | **best non-exact-state JEPA agent**: +3.8 over the control, -3.9 vs L2; seed 8 + 12k run follow |

| `jepa_ladder_D2F_decodedonly_nofeetz_seed7` D2F (sb-48a7) | D2 + absolute foot height dropped (`wm.feet_z_weight=0 ac.mask_feet_z=true`) | .104 .602 .687 .734 **.791** .779 .748 .744 .760 .687 .663 (last-3 .703) | .719/.698 (mean .708) | **worse than D2** (-7.5): stairs_up .23 (D2 .75), boxes .65, rough .62; climb_up .50 (D2 .39) better; tilt .15-.18 |

| `jepa_ladder_D2R_decodedonly_fallaware_seed7` D2R (sb-48a7) | D2 + fall-aware imagination (learned continue x10, risk head + penalty 0.5, `wm.cont_coef=1`) | .343 .650 .708 .709 .748 **.796** .739 .723 .733 .663 .717 (last-3 .704) | .758/.763 (mean .760) | -2.3 vs D2 (within ~1 seed's spread); **climb_up .72 (D2 .39)**, stairs_down .98 (.81); but stairs_up .29 (.75), boxes .70 (.86), rough .68 (.82) |

| **`jepa_ladder_D2_decodedonly_jepaloss_12k_seed8` D2-12k** (sb-48a7) | D2, seed 8, 12,000 its | .119 .487 .653 .710 .782 .794 .742 .798 .784 .800 .856 **.857** .847 .826 .801 .740 .761 .715 .737 .701 .689 .629 .588 | **ckpt_best (it 6000): .8535/.8467 (mean .850)**; ckpt_final: .549/.541 | **best JEPA held-out number** (> mimic .796 old bar, > L2 .822) but **late collapse** after it ~6500: final tilt .37, stairs_up .03. Keep the best checkpoint / stop near 6k |

| **`jepa_ladder_D2T_decodedonly_tileboost_seed7` D2T** (sb-48a7) | D2 + fixed tile prior (`env.type_boost=climb_up:3,rough:2,stairs_up:1.5,stairs_down:1.5,boxes:1.5`) | .316 .630 .729 .709 .812 **.829** .785 .796 .776 .764 .809 (last-3 .783) | **ckpt_best (it 3000) .843/.830 (mean .836); ckpt_final .826/.814 (mean .820)** | **+5.3 / +3.7 over D2 seed 7 (.783)**, same seed; no late collapse within 6k. Best ckpt: stairs_up .89/.92 (D2 .75), boxes .93/.87, climb_up .84/.77, rough .83/.78, gap .90/.91 |

| `jepa_ladder_D2H_decodedonly_finehm_seed7` D2H (sb-48a7) | D2 + finer policy-only terrain patch (`ac.fine_hm`, 19 x 9 at 5 cm) | .051 .697 .674 .748 .671 **.802** .776 .763 .791 .782 .791 (last-3 .788) | ckpt_final **.837/.824 (mean .831)** (AMD 7947); ckpt_best (it 3000) .816/.821 (mean .819) (AMD 7954) | +4.8 over D2 seed 7 (.783), ~D2T final (.820) / below D2T best (.836). Final per tile (s1/s2): stairs_up .76/.72, boxes .84/.83, rough .86/.83, climb_up .74/.74, gap .99/.99 |
| `jepa_ladder_D2M_decodedonly_muon_12k_seed8` D2M (sb-48a7) | D2 at 12k seed 8 + Muon (all three nets) | .467 .701 .848 .843 **.877** .704 .806 .777 .683 .646 .610 .718 .457 .306 .273 .295 .052 (killed ~it 8700, sandbox reclaimed) | **ckpt_best (it 2500): .884/.875 (mean .879) = best JEPA held-out** (training terrain .879; AMD 7947) | **Muon did NOT fix the collapse: faster learning (highest in-run eval ever, .877 @2500), earlier and deeper collapse (from it ~3000; .05 @8500)** vs Adam seed 8 (peak .857 @6000) |
| `jepa_ladder_D2I_decodedonly_intent_seed7` D2I (sb-294a) | D2 + INTACT local-intent action head over 4-action blocks (`wm.intent_coef=0.1 wm.intent_block=4`, grads into the encoder) | .357 .532 .718 .772 .752 **.795** .747 .765 .749 .774 .772 (last-3 .765) | ckpt_best (it 3000) .816/.815 (mean **.815**); ckpt_final .757/.759 (mean .758) | best +3.2 over D2 seed 7 (.783), below D2T (.836); final -2.5. intent_r2 .92, var_share .63, erank 43 at the end. Best per tile (s1/s2): stairs_up .83/.81, boxes .88/.81, rough .80/.81, climb_up .61/.62, gap .93/.94. Final lost stairs_down (.68/.65) and stairs_up (.53/.56) |
| `jepa_ladder_D2A_decodedonly_anchor1_12k_seed8` D2A (sb-294a) | D2 at 12k seed 8 + actor trust region to a slow EMA anchor (`ac.anchor_coef=1.0 ac.anchor_ema=0.9999`, anchor copies the actor until it 3000) | .038 .472 .627 .634 .671 .706 .691 .702 .691 .676 .696 **.737** .715 .702 .717 .723 .713 .693 .686 .709 .691 .680 .687 | ckpt_best (it 6000) .721/.720 (mean **.720**); ckpt_final .704/.696 (mean **.700**) | **no collapse (final .700 vs Adam's .545) but no learning after it 3000** (best .720 vs Adam's .850). Best per tile (s1/s2): stairs_up .45/.44, boxes .69/.62, rough .61/.67, climb_up .43/.43, gap .95/.99. anchor_dist ~.018 throughout |
| **`jepa_ladder_D2A01_decodedonly_anchor01_12k_seed8` D2A01** (sb-294a) | D2 at 12k seed 8 + weaker trust region (`ac.anchor_coef=0.1`, anchor from it 3000) | .324 .470 .721 .683 .772 .774 .802 .817 .800 .798 .829 .848 .838 .858 .875 .857 .847 .854 .841 .863 **.876** .856 .871 (last-3 .868) | **ckpt_best (it 10500) .876/.881 (mean .878); ckpt_final (it 11999) .888/.882 (mean .885) = best JEPA held-out, and a final checkpoint** (sb-b301) | **first 12k run with NO late collapse AND a high level**: 1.2 points below PPO (.897): still .871 at it 11500 (Adam seed 8: .588; D2A coef 1.0: .687). anchor_dist .03-.075 (D2A .018). Peak .876 @ it 10500 |
| `jepa_ladder_D2A01_decodedonly_anchor01_12k_seed7` D2A01S7 (sb-b301) | D2A01 on seed 7 (`ac.anchor_coef=0.1`, 12k) | .181 .604 .643 .619 .727 **.748** .676 .655 .662 .672 .660 .717 .658 .668 .679 .638 .649 .677 .630 .657 .640 .654 .600 | ckpt_best (it 3000) .753/.747 (mean **.750**); ckpt_final .599/.610 (mean **.605**) (sb-44ea) | **does NOT replicate D2A01 seed 8**: best at the moment the anchor switched on, then a *slow decline* to .605 (stairs_up .02, tilt .24, imag/real reward 1.27, survival imagined .951 vs real .853: the collapse signature, slowed, not stopped). anchor_dist .075-.087 (seed 8: .03-.075) |
| **`jepa_ladder_D2A01T_decodedonly_anchor01_tileboost_12k_seed8` D2A01T** (sb-b301) | D2A01 + D2T tile prior, seed 8, 12k | .198 .610 .636 .732 .783 .807 .811 .808 .801 .831 .831 .825 .824 **.863** .849 .832 .823 .844 .831 .843 .856 .848 .854 (last-3 .853) | ckpt_best (it 7000) .860/.852 (mean **.856**); ckpt_final .852/.854 (mean **.853**) (sb-44ea) | **stable** (best and final within .003), but **3 points below D2A01** (.885) on the same seed: the tile prior did not help here; stairs_up .69-.80 (D2A01 .93), boxes .88-.95; climb_up .91-.95 and climb_down .99 better |
| `jepa_ladder_D2MT_decodedonly_muon_tileboost_seed8` D2MT (sb-294a) | Muon + D2T tile prior, seed 8, 6k | .582 .840 **.841** .831 .835 .839 .755 .812 .770 .640 .611 | ckpt_best (it 1500) .857/.865 (mean .861); ckpt_final .572/.546 (mean .559) | held .83-.84 from it 1000 to 3000 (D2M fell from 3000), then collapsed; peak below D2M (.877) |
| `jepa_ladder_D2M_decodedonly_muon_seed7` D2M7 (sb-294a) | Muon, seed 7, 6k (D2M's second seed) | .595 .729 **.779** .736 .729 .729 .738 .554 .533 .394 .373 | ckpt_best (it 1500) .785/.775 (mean .780); ckpt_final .258/.257 (mean .257) | peak .779 vs seed 8's .877: D2M's .879 held-out is partly a good seed; Muon collapses on both seeds |
| `jepa_ladder_D2W_decodedonly_wd01_12k_seed8` D2W (sb-48a7) | D2 at 12k seed 8 + AdamW weight decay 0.1 | .214 .617 .610 .681 .688 .729 .746 .736 .758 .763 **.768** .764 .735 .719 .586 .365 .321 .178 .562 (killed ~it 9600) | ckpt_best (it 5500): .747/.775 (mean .761) (AMD 7947) | **weight decay delayed the collapse (~it 7500 vs ~6500) but did not stop it**, and lowered the peak (.768 vs .857) |

**D2M ckpt_best per tile (held-out s1/s2) vs PPO held-out:** stairs_down .97/1.00 (PPO .99), stairs_up .89/.82 (.98-.99, **-.13**), boxes .94/.96 (.99-1.00, -.05), rough .97/.96 (.98-1.00, -.03), climb_up .96/.91 (.89-.93, +.03), gap .89/.89 (.86-.88, +.02), stones .07/.03 (.02-.08), slopes/flat/climb_down ~1.00; tilt .05, belly .07-.08. The remaining 1.8-point gap to PPO is mostly stairs_up.
**D2W ckpt_best per tile:** stairs_up .36/.45, climb_up .38/.44 (weak), tilt .13.

**Reading of D2M / D2W [M, one seed each]:** both optimiser-side fixes leave the collapse in place; Muon makes the policy move faster in both directions. With `tools/collapse_check.py` (the world model still fits; the policy moves first), the remaining candidates act on *how far the policy may move per update* or *what it is rewarded for*: a smaller PODS step (`ac.pods_eta`) or a trust region to a slow anchor policy, lr decay to ~0 by the peak, or early stopping by held-out success. The last costs nothing and is what `ckpt_best` already does.

**D2I diagnosis (training terrain):** ckpt_best (it 3000) success .786, imag/real reward 1.09, survival imagined .973 vs real .940, tilt .09 belly .15, err@32 2.57; ckpt_final (it 5999) success .739, imag/real 1.09, survival .974 vs .932, tilt .15, err@32 2.17 (the model got better while the policy got worse). Fall optimism at t0=64 on stairs_down (.96/.73) and stairs_up (.85/.61). **Reading [M, one seed]:** the intent head is learned (R2 .92) but does not move the held-out number beyond seed noise of D2 and the decline after it 3000 is the same as D2T/D2H; not worth stacking.

**D2A diagnosis (training terrain):** ckpt_best (it 6000) success .702, imag/real reward 0.97, survival imagined .958 vs real .923, tilt .15 belly .19, err@32 2.01; ckpt_final (it 11999) .687, imag/real 1.06, survival .957/.907, err@32 1.82. Fall optimism at t0=64 on stairs_down (.97/.70) and stairs_up (.66/.41).
**D2A collapse check** (`tools/collapse_check.py`, early = ckpt_best it 6000, late = ckpt_final):

| world model | data from | recon@0 | err@1 | err@8 | err@32 |
|---|---|---|---|---|---|
| early | early policy | .819 | 1.382 | 2.020 | 2.471 |
| early | late policy | .816 | 1.411 | 2.103 | 2.588 |
| late | early policy | .695 | 1.275 | 1.919 | 2.304 |
| late | late policy | .697 | 1.297 | 1.947 | 2.362 |

Health (early -> late): norm wm 167 -> 201, actor 86 -> 117 (+37%), critic 73 -> 85; dormant ~0; erank 122 -> 130; terminations per step .0023 -> .0031 (D2-12k: .0015 -> .0107).
**Reading [M, one seed]:** the anchor (coef 1.0) removed the collapse: the early model fits the late policy's data almost as well (err32 2.59 vs 4.67 in D2-12k), so the policy no longer moves into new fall-prone states. But it also froze improvement at ~.70, below even D2 seed 7 (.783). The actor weights still grew +37%, so the anchor limits the policy's *outputs*, not its weight growth. A weaker pull (D2A01, coef 0.1) is the follow-up.

**D2A01 per tile (held-out s1/s2) vs PPO held-out:**

| tile | D2A01 final | D2A01 best (it 10500) | PPO |
|---|---|---|---|
| stairs_down | .98/.96 | .96/.94 | .99 |
| stairs_up | .93/.93 | .90/.93 | .98-.99 |
| boxes | .93/.94 | .99/.97 | .99-1.00 |
| rough | .98/.96 | .96/.94 | .98-1.00 |
| climb_up | .89/.88 | .78/.85 | .89-.93 |
| gap | .96/.94 | .96/1.00 | .86-.88 |
| stones | .05/.05 | .02/.01 | .02-.08 |
| slopes, flat, climb_down | 1.00/.99 | 1.00/.99 | ~1.00 |

**D2A01 diagnosis (training terrain):** best .867, tilt .04 belly .10, err@32 1.91, imag/real reward 1.07, survival imagined .982 vs real .965; final .867, tilt .05 belly .09, err@32 1.92, imag/real 1.09, survival .984/.966. Fall optimism at t0=64 is small on every tile (stairs_down .97/.91 the largest).
**D2A01 collapse check** (early = ckpt_best it 10500, late = ckpt_final): every model/data cell err32 2.557-2.579 (no shift); norms wm 191 -> 199, actor 130 -> 140 (+8%; D2-12k +40%), terminations per step .0012 -> .0011.
**Reading [M, one seed]:** a weak trust region (`ac.anchor_coef=0.1`, from it 3000) removed the late collapse without freezing learning: the policy kept improving to it 12000 and the final checkpoint is the best one (.885), with no need to select a checkpoint. The remaining gap to PPO (1.2 points) is stairs_up (-.05) and boxes (-.05); D2A01 beats PPO on gap (+.08). Next: a second seed, and D2A01 + the D2T tile prior.
**Reading of D2A01S7 / D2A01T (held-out confirmed 2026-12-16):** the trust region at 0.1 prevents the late collapse on both seeds, but on seed 7 it also holds the policy flat at ~.65 from the moment it switches on (it 3000), as coef 1.0 did on seed 8, and then slowly declines (held-out best .750 at it 3000, final .605). So D2A01 seed 8's .885 depends on the seed: whatever level the policy has at it 3000 is roughly where the anchor keeps it, and seed 8 happened to keep improving under it. A schedule that starts the anchor later or relaxes it (or anchors only once a level is reached) is the obvious follow-up.

**D2MT / D2M7 diagnosis:** both final checkpoints show the Muon collapse: D2MT final tilt .35, imag/real reward 4.20, survival .950 vs .795; D2M7 final tilt .65, imag/real 9.22, survival .943 vs .600. **Reading:** Muon collapses on both seeds; the tile prior delayed it ~1000 its and gave the best Muon ckpt on seed 8 a .861 (D2M .879 without it); seed 7's best is .780 (D2M seed 8 .879), so Muon's .879 was largely seed.

**D2T diagnosis:** ckpt_best imag/real reward 1.07, survival imagined .970 vs real .944; ckpt_final 1.11, .966/.926. Fall optimism at t0=64 small except stones (.58/.40) and stairs_up (.85/.76). Final ckpt lost climb_up (.61) and stairs_up (.73) vs best.

**Late-collapse check (`tools/collapse_check.py`, D2-12k seed 8, ckpt_best it 6000 = early vs ckpt_final it 12000 = late, 1024 envs x 72 steps, training terrain) [M]:**

| world model | data from | recon@0 | err@1 | err@8 | err@32 |
|---|---|---|---|---|---|
| early | early policy | .821 | 1.480 | 2.213 | 2.808 |
| early | late policy | 1.001 | 1.844 | 3.063 | **4.670** |
| late | early policy | .762 | **1.440** | 2.384 | 3.059 |
| late | late policy | .770 | 1.508 | 2.289 | 3.140 |

Health (early -> late): weight norm wm 167 -> 199 (+19%), **actor 102 -> 143 (+40%)**, critic 70 -> 84 (+20%); dormant units ~0 (encoder .0016 -> .0012, actor 0); latent effective rank 118 -> 122; saturated actions 1.3% -> 1.9%; terminations per step .0015 -> .0107.
**Reading:** the world model did NOT lose plasticity (the late model fits the early policy's data as well at 1 step, ~9% worse at 32, and fits the late policy's new fall-prone states that the early model cannot). The policy moved first, with actor weight growth the largest change. So world-model resets are deprioritised; actor-side fixes (Muon, decoupled weight decay; arms D2M, D2W at 12k seed 8) are next.

**D2-12k per tile (held-out seeds 1/2), ckpt_best:** stairs_down .91/.90, stairs_up .77/.75, boxes .89/.82, rough .86/.87, slopes/flat 1.00, stones .02/.02, climb_up .94/.96, climb_down .97/.98, gap .99/.97; tilt .05/.08, belly .11/.09. Versus PPO held-out (section 1): the gap is stairs_up (-.22), rough (-.12), boxes (-.14), stairs_down (-.09); D2-12k beats PPO on climb_up (+.04) and gap (+.11).
**D2-12k diagnosis:** ckpt_best success .841, imag/real reward 1.10, survival imagined .973 vs real .950, residual fall optimism at t0=64 on stairs_up (.84/.69) and stones (.54/.36). ckpt_final: imag/real reward **2.24**, survival imagined .905 vs real **.663**, model err@1 1.18 -> 1.46: the same late collapse as the control era (model optimistic while the policy degrades), now on the decoded-input arm too. Seed 8's peak (.857) vs seed 7's 6k end (.789) is also the seed spread for D2.

**D2R diagnosis:** imag/real reward 1.09, survival imagined .969 vs real .936; fall optimism at obstacles reduced on climb_up (t0=64 .90/.79 vs D2 .73/.58) but still large on stairs_up (.76/.49) and stones (.56/.35). Both D2R and D2F lose stairs_up (.29, .23) while D2 seed 7 had .75: whether D2 seed 7's stairs_up is the outlier is open (control .46, L2 .72).

**D2F diagnosis:** imag/real reward 1.26 (D2 1.04), survival imagined .939 vs real .852 (D2 .967/.944): removing the absolute foot height made the model *more*
optimistic about falls at obstacles (t0=64 stairs_up .46/.20, climb_up .65/.31, stairs_down .88/.57) and the gradient tail heavier (p99.9/median 1239 vs 549).
Reading [H]: absolute foot height, though badly decoded (9 cm RMS), still carried terrain-relative information the model used (e.g. a stair's height change
as the foot rises), and/or one seed. Not pursued further without a second seed.

**D2 held-out per tile (seeds 1/2):** stairs_down .80/.82 stairs_up .71/.79 boxes .89/.82 rough .85/.78 slopes/flat .99-1.00 stones .03/.03 climb_up .38/.40
climb_down .93/.95 gap .89/.93; ENDEDBY tilt .09/.08 belly .15/.15, timeouts 78%. Against the control (held-out): stairs_up +.29 (.46 -> .75), rough +.07, boxes +.01;
climb_up unchanged (.38 -> .39) and now the largest gap to PPO (.82). Against L2: similar on stairs_up/rough/boxes, but climb_up .39 vs .65.
Success (.78) ~= timeout share (.78): almost every surviving episode reaches the goal; all losses are belly/tilt terminations (body hits the obstacle).
**D2 diagnosis** (training terrain, ckpt_final): success .751/.747; **imag/real reward 1.04** (control 1.17, R1 2.86: progress optimism gone); survival imagined .967 vs
real .944; the remaining optimism is about falls *early-mid episode, at the obstacle*: t0=64 climb_up .73/.58, stones .54/.31, stairs_down .98/.84, rough .93/.84,
t0=32 rough .89/.77, climb_up .98/.88; late in episodes (t0>=128) survival is now calibrated (the control was optimistic there). Model err@1/8/32 1.27/1.77/2.31,
worst group feet_z 3.77; gradient tail p99.9/median 549 at H=32. -> next lever: fall-aware imagination (R1's learned continue + risk head) on top of D2.

(R1 held-out: .676/.673 from the AMD log, recorded with its full diagnosis in `docs/results/raw_4_control_era_2026-12-11_to_13.txt`; an earlier poll's .685/.691 was misread.) The original sandbox-6f0b runs of D1/R1/B1 are lost (last seen 0.602 / 0.694 / 0.723 at it 4500/4000/4500).
The raw logs are in `docs/results/raw_4_control_era_2026-12-11_to_13.txt`; the table above is the consolidated copy.

**R1 diagnosis (training terrain, ckpt_final; full table in `docs/results/raw_4_control_era_2026-12-11_to_13.txt`):** success .677; ENDEDBY tilt .193 belly .143, **70% timeouts**; per tile stairs_down .62 stairs_up .51
boxes .75 rough .57 slopes/flat ~1.0 stones .00 climb_up .36 climb_down .90 gap .92; model err@1/8/32 = 1.50/1.96/2.18; imagined survival .968 vs real .947
(well calibrated) but imagined/real reward 2.86 [M].

## 3. Deployable students (phase B, `jpw/student.py`, 2026-12-16)

DAgger from the frozen teacher D2A01 `ckpt_final` (.885 held-out). The student reads a 10-step noisy proprio history (no base
velocity, no command), goal features from a drifting odometry estimate, and terrain 3 steps old (or none). One seed each,
3000 iterations, 2048 envs, teacher-execution share 1 -> 0 over the first 1000 iterations; held-out = terrain seeds 1 / 2,
1024 episodes each. Raw output: `results/raw_5_deployable_2026-12-16.txt`.

| Student (terrain input) | In-run (training terrain, every 250 it) | Held-out best | Held-out final |
|---|---|---|---|
| blind (none) | .000 .092 .391 .605 .623 .641 .639 .629 .666 **.672** .658 .658 | .652 / .632 (.642) | .632 / .637 (.634) |
| noisy 12x8 heightmap | .002 .156 .465 .668 .719 .727 **.758** .727 .721 .752 .742 .758 | .730 / .751 (.740) | .753 / .746 (**.750**) |
| noisy depth image (87x58) | .000 .252 .510 .658 .691 .736 .717 .744 .736 .730 **.754** .754 | .744 / .743 (**.744**) | .745 / .730 (.737) |
| noisy depth image, rerun on mahamathi (same seed, other GPU) | .002 .094 .537 .648 .727 .719 .746 .730 .746 .740 **.770** .766 | .757 / .741 (.749) | .757 / .742 (**.750**) |
| **P6: noisy depth image, PPO teacher** (.897) | .271 .623 .775 .801 .820 .820 .822 .826 .824 .830 **.834** .830 | .816 / .829 (**.823**) | .818 / .818 (.818) |
| **P5: depth student through imagination** (from the rerun above; frozen D2A01 world model, critic, teacher) | .727 .725 **.756** .682 .750 .721 .754 .703 (every 250 of 2000 it) | .711 / .711 (.711) | .691 / .699 (.695) |
| **P5, horizon 8** (`student_imag_depth_h8_seed0`, mahamathi job 87589, same start and settings except `horizon=8`) | .736 .721 .711 .744 .740 .740 .732 .680 | .709 / .718 (**.713**) | .691 / .685 (.688) |
| **R1: recurrent depth student (GRU 256), D2A01 teacher** (`student_dagger_depth_rnn256_seed0`, job 88192, `--set rnn=256`) | .018 .293 .375 .713 .695 .736 .738 **.787** .752 .760 .764 .771 | .763 / .766 (**.764**) | .758 / .767 (.762) |
| **R1: recurrent depth student (GRU 256), PPO teacher** (`..._rnn256_ppoteacher_seed0`, job 88193) | .225 .676 .660 .848 .855 .863 .863 .865 **.869** .869 .867 .861 | .861 / .866 (**.864**) | .848 / .862 (.855) |

Per tile, held-out final, mean of the two seeds (teacher D2A01 for reference):

| Tile | blind | heightmap | depth | teacher |
|---|---|---|---|---|
| stairs_up | .23 | .62 | .58 | .93 |
| climb_up | .31 | .58 | .69 | .88 |
| stairs_down | .69 | .80 | .71 | |
| boxes | .74 | .76 | .81 | .93 |
| gap | .57 | .83 | .72 | .95 |
| rough | .73 | .76 | .75 | .97 |
| flat / slopes | 1.00 / .9-1.0 | 1.00 / 1.0 | 1.00 / 1.0 | 1.00 |
| stones | 0 | 0 | 0 | .05 |

P6 per tile (held-out final, mean of seeds): stairs_up .97, boxes .98, rough .97, stairs_down .96, climb_up .75, gap **.33**,
stones .01. The PPO teacher is far easier to imitate from the student's inputs: imitation loss at iteration 1500 is 0.13 vs 0.48
with D2A01, and the PPO-teacher student reaches .82 by iteration 1250. Its only weak tile is gap (PPO itself .87), where the
D2A01-teacher students do well (.71-.79): the two teachers' students fail on opposite tiles.
**The deployable bar is .82 (P6); the D2A01-teacher depth student is ~7 points under it.**
**R1, depth memory (2026-12-18): a GRU raises the PPO-teacher depth student from .823 to .864 held-out (best checkpoint; final
.855), 3.3 points under its privileged teacher (.897); the D2A01-teacher student gains only 1.4 (.750 -> .764), still 12 under its
teacher.** Per tile, held-out best, mean of seeds (PPO teacher, GRU vs P6 MLP): stairs_up .99 vs .97, climb_up .78 vs .75, gap
**.78 vs .33**, rough .96, boxes .98, stones .05. Memory fixes the PPO student's one weak tile (gap: the gap is under the body when
the robot must step over it). D2A01 teacher, GRU vs MLP: stairs_up .63 vs .58, climb_up .67 vs .69. So the D2A01 student's gap
is the teacher's actions being hard to imitate from the student's inputs, not missing memory. One seed each.
**P5 (first configuration) does not help: .711 held-out at its best checkpoint vs .750 for the DAgger student it started from.**
Its in-run evals wander between .68 and .76 with no trend, while the imagined reward per step rises from .04 to .15-.29 and real
success under the same noise stays flat (.42-.46): the student is likely exploiting the frozen world model / teacher critic on
its own (out-of-distribution) states, or learning from imagined inputs that differ from the real ones.

**P5 with an 8-step horizon (2026-12-17) is no better: .713 best / .688 final held-out**, the same as the 32-step run (.711 / .695)
and below its DAgger start (.750). So shortening the horizon, which keeps the imagined inputs closer to the real ones, does not fix
P5. Per tile (best, seed 1/2): stairs_up .51/.62, climb_up .54/.59, stairs_down .68/.71, boxes .83/.77, gap .64/.64.
The training log's imagined reward per step rises from -.02 to .25-.35, but that is averaged over replayed states from whole
episodes, including the last 4 s where the goal terms switch on, so it is not comparable with the diagnostic's mid-episode numbers.
**Diagnostic on this run's final checkpoint (job 87621) still rules out exploitation:** closed loop, the student's imagined reward per
step is -.115 against .001 real (teacher: .054 vs .024); its real reward fell from .016 (DAgger start) to .001. Input drift is
unchanged (depth MAE .135 m at step 8, .273 at 31; student action change .16 at step 8, spread .41). Reading: the model is
pessimistic about the student, and following the imagined-return gradient moves the student away from the teacher (DAgger loss stays
~.5) without improving real behaviour. Neither a shorter horizon nor exploitation explains P5's failure.

**Diagnostic (`tools/student_imag_check.py`, 512 real mid-episode states, 32 steps) rules out exploitation and points at the inputs:**

| Imagined step | 1 | 4 | 8 | 16 | 31 |
|---|---|---|---|---|---|
| pose drift (m / rad) | .002 / .008 | .008 / .025 | .017 / .048 | .043 / .081 | .109 / .136 |
| newest proprio error (x real spread: gyro, gravity, jpos, jvel) | .16 .20 .14 .32 | .29 .23 .23 .37 | .33 .33 .27 .41 | .39 .46 .29 .42 | .42 .57 .35 .43 |
| depth frame error (m, mean abs, imagined vs true pose) | .031 | .068 | .139 | .231 | .258 |
| student action change, imagined vs real inputs (rms; action spread .417) | .085 | .150 | .162 | .190 | .225 |

Closed loop, reward per step imagined vs real: **student .033 below zero vs .016 real (pessimistic, not exploited)**; teacher
.067 vs .029 (2.4x optimistic, the known teacher optimism). With the real actions replayed open loop the imagined reward is close
(.025 vs .016). So the frozen model is not being exploited: the student's inputs in imagination drift from what it would see
(the depth view is ~14 cm off by step 8, mostly from yaw/tilt errors at 3 m range), its actions on them drift by ~40-55% of the
action spread, and in closed loop it then behaves worse in imagination than in reality. The PODS targets are therefore computed
for states and inputs the student does not meet in reality.

Reading: terrain perception adds ~10 points over blind (.64 -> .74-.75); depth matches the noisy heightmap (the depth pipeline
loses nothing against the elevation-map route). All students plateau ~14 points below the teacher, already by iteration
~1500: the gap is the imitation recipe (or what the noisy inputs leave unobservable), not training length.
