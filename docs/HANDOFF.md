# HANDOFF - everything we know about jepa-parkour-wm (written 2026-12-13)

Read this first. It is written for an agent (or person) who has never seen this project. It states the goal, the user's
standing decisions, the code, the infrastructure and its traps, every result we have, what each result does and does not
show, what is lost or unknown, and what to do next. The forward plan is `docs/roadmap_2026-12-13.md`; the older documents
(`findings.md`, `degradation_investigation.md`, ...) are history and are indexed in `docs/README.md`.

**Evidence tags used below:** [M] measured by us (the number is in `docs/results/` or a log); [L] read in a paper by one of
our agents (several were read only as abstracts or summaries, see section 12); [I] inference; [H] hypothesis, untested.
**Noise:** a 256-episode eval is +-10-15 points, a 1,024-episode eval is +-2-3 points. Almost every arm is ONE seed (seed 7).
"Held-out" means `env.terrain_seed` 1 and 2: the same terrain generator with different random layouts of the
random tiles (boxes, rough ground, stones); the tile families are the same as in training, so it is not out-of-distribution.

---------------------------------------------------------------------------------------------------------------------------

## 0. The 60-second summary

- **Project:** a JEPA-style latent world model of a Unitree Go1 (MuJoCo MJX) plus a goal-reaching policy trained *inside* the
  model by backpropagating returns through imagined rollouts. Task: reach a goal 2.5-3.5 m away within 8 s on a grid of 11
  terrain types x 10 difficulty levels (`Go1Tiles`). Long-term aim: the same with an onboard RGB-D camera instead of the
  privileged heightmap (not started).
- **Standing goal (user, 2026-12-10):** a policy trained through the JEPA model that **beats PPO (0.870 on training terrain)
  and the mimic/PODS agent (0.796)**. The late-training "dip" (success peaks, then falls) is *no longer a goal in itself*.
- **Where we are:** the best JEPA agent whose policy reads the *latent* (not privileged state) is the **base control: 0.745
  held-out** (0.764 on its last training eval) [M]. Every change tried on top of it (14 arms, sections 6-7) was equal or worse.
  Giving the policy the *exact simulator state* lifts it to 0.81-0.82 held-out (arms L1/L2) [M] but the user ruled that out
  as a policy input (it is not available on a real robot / with depth).
- **What the diagnostics say:** the JEPA model is over-optimistic late in episodes on the weak tiles (stairs_up, climb_up,
  stones, rough, boxes). One arm (R1: learned continue + risk head) removed the *fall* optimism, yet success stayed ~0.68
  because ~70% of its episodes now *time out* alive; the remaining gap is **progress optimism** (imagined reward 2.86x the real
  reward) [M]. Stones is ~0 for every agent we have (PPO 0.02, mimic 0.04) [M].
- **Open next steps (not run):** R2a pessimistic reward (min of analytic and learned reward), R2b progress supervision, M1 bigger
  predictor, a per-tile gap check first; see section 10.
- **Be careful:** another agent session was acting on the same repo and machines on 2026-12-12/13 (section 9).

---------------------------------------------------------------------------------------------------------------------------

## 1. The user's decisions and standing rules (chronological; these override defaults)

| When | Decision | Consequence |
|---|---|---|
| 2026-12-05 to 07 | Keep the JEPA latent, add decoder heads that decode the exact physical state; compute reward/termination analytically from the decoded state. Rejected "just build a physical-state model". | The architecture in section 3. |
| 2026-12-07 | Parkour skills from reward only (no mocap); RGB-D after the privileged baseline; seed replication of baselines deferred. | `plan_quadruped_rgbd_parkour.md`. |
| 2026-12-09 | Second seed only for arms that look promising on the first seed. | `feedback-second-seed-only-if-promising` memory. |
| 2026-12-10 | **Goal = beat PPO and mimic with a JEPA-trained policy. Stop worrying about the dip.** | `roadmap_2026-12-10.md` (archived). |
| 2026-12-10 | No CEM / MPPI / MPC planners: "we are training a policy itself". No physical-state (TGI-style) agent for now. PlayWM-style redesign dropped. Puppeteer hierarchy on the back burner. RGB-D only after baselines are beaten. | Those directions are *excluded* unless the user reverses them. |
| 2026-12-10 | Every run goes to **6k iterations, no early-kill rule**. One seed per arm; **no second seed until the first does well**. Descriptive run names. | All arms in `tools/arms_ladder.py` follow it. |
| 2026-12-10 | **Storage is tight:** one overwritten `ckpt_latest.pkl` + `ckpt_best.pkl` (+ `ckpt_final.pkl`) per run (`train.ckpt_overwrite=true`); delete checkpoints (never logs) of weak arms. | HF sync squashes history. |
| 2026-12-11 | "Why are we still using the perfect state input? The base control was good enough. We need to improve on that." | **The control (latent policy input) is the agent to improve.** L1/L2 (exact state) are only diagnostics. |
| 2026-12-11 | Terrain-aware data and model for the weak tiles; wait for the diagnosis before building soft-obstacle climbing. No 12k-iteration extensions "for now". | T1/T2 then the diagnosis-driven round 2. |
| 2026-12-12 | HF-token placement is approved **per sandbox** and the token must be deleted from the sandbox afterwards. | Ask again for every new sandbox. |
| 2026-12-13 | Asked to judge (not yet run): bigger predictor + two-phase distillation; extend R1; fix its progress optimism. | Section 10. |

Process rules that recur in every request: report polls as a **table with the roadmap stage and eval curves per run**, and say
whether a run finished, errored, or a machine is unreachable; after a run finishes run held-out eval (terrain seeds 1, 2) and
`jpw.diagnose --late`, record in `docs/results/`, commit; never write a sandbox token or the HF token into the repo; never
`pkill -f`, never `rm -rf`; stop only processes you started. **Not confirmed by the user:** my proposed "does well" threshold
(last-3 mean >= 0.74 held-out), a refreshed run budget (the original cap of 8 runs is spent), and the win condition below.

**Win condition (proposed in the roadmap, not formally confirmed):** held-out 1,024-episode mean of the last 3 evals of a 6k run
>= 0.86 on two seeds, or >= 0.82 on two seeds and better than both baselines on stones. PPO's 0.870 is on *training* terrain,
256 episodes, one seed, so the effective bar is ~0.87.

---------------------------------------------------------------------------------------------------------------------------

## 2. The task and the evaluation protocol

- **Env** `Go1Tiles` (`jpw/tgi_env.py`, `jpw/terrain_grid.py`): one MuJoCo heightfield of 10 levels x 11 types of 8 m tiles
  (5 cm cells). Types: stairs_down, stairs_up, boxes, rough, slope_down, slope_up, flat, stones, climb_up, climb_down, gap.
  Go1-scaled dimensions (stairs 0.055-0.14 m, climbs 0.04-0.36 m, gaps 0.035-0.35 m; stones x0.65); `env.pit_scale=0.2`
  (shallow pits; deep pits made gap unlearnable) and `env.stones_share=0.05` (stones were ~0%, so 25% of episodes were
  wasted). Episode: spawn on a tile's platform with random heading, goal 2.5-3.5 m away at a random bearing, 400 steps (8 s),
  AME2 goal reward (`jpw/goal_task.py`), termination on tilt, belly contact, falling, leaving the tile. 2048 envs. Obs 176-d,
  act 12-d, heightmap 12x8 (about 0.13 m), 4 contact flags, 19 aux dims.
- **Success** = within 0.5 m of the goal at the time limit (TGI's definition).
- **Eval protocol:** `jpw.eval` plays every env for exactly one full episode per round (the old loop was biased, see section 11),
  uniform over tiles, deterministic EMA actor. In-run evals: 1,024 episodes every 500 iterations on the training terrain
  (`train.eval_every=500`). Held-out: `python -m jpw.eval --ckpt X --episodes 1024 --num-envs 256 --set env.terrain_seed=N` for N = 1, 2.
  Per-tile diagnosis: `python -m jpw.diagnose --ckpts X --episodes 1024 --late` (prints EVAL, TYPES, ENDEDBY, LEVELS, MODEL,
  PERTYPE, IMAGINE lines; see section 8). Training-terrain evals of the same checkpoint are the in-run curve; held-out numbers
  are typically within a few points of them.
- **The 6k-iteration run** is ~24.6M environment steps (value logged by the training runs; the exact collect-steps-per-iteration setting is in
  `jpw/config.py` `train.collect_steps`, check it before quoting). PPO's 0.870 used ~221M steps. So the JEPA agent is ~9x more sample-efficient than PPO *and still below it* [M].

---------------------------------------------------------------------------------------------------------------------------

## 3. The agent and the code

**Repo:** `github.com/rayaanoidPrime/jepa-parkour-wm` (public), local clone `C:\Users\Rayaan\WM\jepa-parkour-wm`, branch `main`.
Git tag `pre-cleanup` holds removed code (corridor env, student actor, export, old diag scripts). Start-of-day check: `git log`
(a second agent may have pushed; pushes can race and need `git pull --rebase`).

**Agent (`jpw/agent.py`, `jpw/models.py`):**
- Encoder `(obs, heightmap) -> z` (MLP + heightmap CNN, 256-d layer-normed latent), trained against an EMA target encoder
  (`wm.target_ema` 0.995) plus VICReg variance/covariance terms (anti-collapse; latent_std ~0.99 in healthy runs).
- Latent dynamics `z' = z + MLP(z, a, terrain features)` (residual, layer-normed), width 512 depth 3 (`wm.hidden/depth`; since
  2026-12-13 `wm.pred_hidden/pred_depth` size the dynamics and ensemble members separately, default 0 = same). Trained on K=8
  open-loop steps (`wm.pred_horizon`). Terrain features = the heightmap at the robot pose (+ optional 5x5 foot patches
  `wm.foot_feat`).
- Heads on the latent: **physical-state decoder** (`phys_head`, exact state groups in `jpw/go1_state.py`: linvel, gyro,
  gravity, joint pos/vel/force, foot vel/height/pos), per-foot contact, auxiliary reward and continue heads, optional risk head.
  `wm.ens=4` extra one-step predictors whose disagreement is the uncertainty (`ac.unc_coef` x std subtracted from the reward);
  `ac.latent_noise` adds noise to imagined latents.
- **Reward and termination in imagination are computed analytically** from the decoded state (`goal_task.GoalReward`), with the
  pose integrated from decoded velocities and the heightmap/goal features recomputed by differentiable lookups. The *real* reward
  is the same function evaluated on the true state [M, verified in `tgi_env.py`], so imagined-vs-real reward gaps are model
  (decoded-state) errors, not reward-definition differences.
- **Policy learning:** actor and critic read `[latent | goal features | heightmap]` (the "control"). Imagined H=32 rollouts,
  lambda-returns, critic regression. Actor update = NablaMimic **PODS**: g = d(-return)/d(action perturbation), per-sample per-step
  clipped at kappa=3 x batch median (`ac.cot_clip`), then the actor regresses onto `a - eta * g / rms(g)` for 4 steps
  (`ac.pods=true ac.pods_eta=0.05 ac.pods_steps=4`). Action noise is 0.1 for collection; PODS arms use `ac.ema=0` by default.
- `agent=mimic` (`jpw/mimic.py`) is the **plain-state baseline**: a physical-state world model with the actor on the exact
  state, same PODS update. It reaches 0.80-0.86. `jpw/ppo.py` is the model-free PPO baseline on the same env/reward/eval.

**All flags added during the exploration, with what they do** (defaults are off): `ac.state_input` (exact-state policy input),
`ac.decoded_input` (latent + decoded state), `wm.phys_stopgrad` (decoder on detached latents), `wm.risk_loss_coef`/`risk_pos_weight`
+ `ac.risk_penalty` (P(fall in the rest of the window) head and a penalty), `ac.edge_penalty` (foot-edge penalty), `ac.start_prio`
(my unfaithful "prioritised starts", arm P1), `ac.start_draw`/`start_q`/`start_tab_decay`/`start_rate_max` (faithful Trust-What-Repeats
start draw with 1/q weights), `ac.rollout_cap` (per-rollout gradient cap, paper k=10), `ac.imag_std`, `ac.learned_cont`,
`wm.cont_fall_weight`, `wm.bank_frac`/`bank_per_type` (persistent per-terrain failure bank), `wm.hard_frac`, `wm.done_weight`,
`wm.foot_feat`, `ac.cut_eta` (TGI touchdown cut), `ac.plan_*` (an eval/collection MPPI planner, now excluded by the user),
`env.curriculum` (success-guided tile sampler, `jpw/curriculum.py`), `env.sgs_*`, `env.cmd_mode` (1 = velocity-command tracker task,
2 = hierarchy), `train.ckpt_overwrite`, `train.eval_every`, `train.lr_decay_iters`, `wm.pred_hidden`/`pred_depth`. The TrainState has a
new `start_tab` field; `checkpoint.load` fills it for older checkpoints.

**Arm definitions** are in `tools/arms_ladder.py` (`python tools/arms_ladder.py L1` prints the argument string; `name()` gives the
run name) and `tools/arms_failurebank.py` (older arms). Common flags of the 6k arms: `env.num_envs=2048 wm.batch=512 ac.batch=1024
wm.pred_horizon=8 env.curriculum=false train.eval_every=500 train.eval_episodes=1024 train.ckpt_every=500 train.ckpt_overwrite=true
train.iters=6000 train.seed=7 ac.pods=true ac.pods_eta=0.05 ac.pods_steps=4 ac.cot_clip=3.0` and the "FULL" world-model set
`wm.reward_coef=1 wm.cont_coef=1 wm.ens=4 ac.unc_coef=1.0 ac.latent_noise=0.02`. A later flag in the argument string overrides an
earlier one (P2 sets `ac.cot_clip=3.0` and then `ac.cot_clip=0`).

**Tests:** `tests/` (curriculum, goal task, grounded agent, parallel, pipeline, terrain grid; CPU). 47-48 tests passed at the
2026-12-05 cleanup. **Re-run on 2026-12-13 on the laptop (CPU, `.venv`): 43 passed, 19 skipped (4.5 min)**; the skips are the mujoco/playground
pipeline and multi-device tests (mujoco is not installed locally), so those were NOT exercised on the 2026-12-10..13 changes (state_input, decoded_input,
risk head, start draw, pred_hidden). Those options were only smoke-tested on the GPU (60 iterations, finite losses, checkpoint saved).

**Other code:** `jpw/diagnose.py` (checkpoint diagnostics; `model_diag` **crashes for `wm.foot_feat > 0`** checkpoints),
`jpw/tracker_eval.py`, `jpw/video.py`, `tools/summarize_evals.py`, `tools/select_checkpoint.py`, `tools/sync_to_hf.py`,
`tools/run_detached.sh`, `tools/sandbox_setup.sh`, `slurm/*.sbatch` (`amd_pair.sbatch` runs two arms in one 2-GPU job with a final
`wait`; `amd_eval.sbatch` runs held-out eval + diagnosis for `RUNS="..."`; the dip-era scripts `dg_multi`, `dg2_multi`, `dg3_multi` are in `slurm/archive/`; dg3's launch status is unknown).

---------------------------------------------------------------------------------------------------------------------------

## 4. Infrastructure and its traps (each one cost a failed run or hours)

**AMD cluster** `ssh iisc_amd` (10.72.30.28, IISc-internal; the connection drops for hours at a time, probably a VPN/network
issue). Repo `~/jpw_baselines` (= `/mnt/data/rayaang/jpw_baselines`), venv `~/venvs/jpw`, logs `~/jpw_baselines/logs`, runs
`~/jpw_baselines/runs`. 8 MI300X on node `iisc`, shared with other users. ROCm 6.2.4 -> jax 0.5.0 + `jax-rocm60`. `uv` is not on
PATH in non-interactive ssh. Scripts need LF line endings (`sed -i 's/\r$//'` after a pull from Windows). XLA flags
`--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false` (Triton GEMM gives NaNs), `MUJOCO_GL=disable`.
**Slurm:** QOS limits you to ~1 running job per user (a second job waits with `QOSMaxJobsPerUserLimit`); queue wait was 0 to ~9 h.
**A job ends when its batch script's `wait` returns, and kills every `srun --overlap` step inside it** (this killed mimic once and
L3 at it ~4600). Run two arms as one 2-GPU job with a `wait` on both (`slurm/amd_pair.sbatch`). A 6k run takes ~2-2.5 h alone; two
arms sharing the node took 3.5-5.4 h each [M]. W&B: key in the remote `~/.bashrc`/`~/.netrc`, entity `world_models_iisc`, project
`jepa-parkour-wm`; recent runs use `train.wandb_mode=disabled`.

**molab sandboxes** (ephemeral GPU notebooks, RTX PRO 6000 Blackwell, 97.9 GB). Every sandbox we used was eventually unreachable
and lost with its data: sb-baf18bd5, sb-84a2177f, sb-95ce, sb-09559209/sb-0955, sb-ca6c, sb-feb98a7f, sb-db76, sb-6f0b (and its
original D1/R1/B1 runs). **The live one at the time of writing was `sb-1de7dba41e0eebc2` and had not answered for ~3 polls.**
Reach one with the bundled `marimo-pair` skill: `execute-code.sh --url https://sb-XXXX.sb.molab.run/ --token <token> <script.py>`
(the user pastes URL+token in a "pair with me" message; never commit them). The connection is flaky: retry up to 5 times, run
commands as script files (long arguments get truncated), long jobs with `subprocess.Popen(..., start_new_session=True)`, foreground
sleeps are limited, the kernel caches imported modules (`importlib.reload`), logs contain progress-bar bytes (decode with
`errors='replace'`). Fresh-sandbox setup: download and run `tools/sandbox_setup.sh /marimo` (builds `/marimo/ve5` with
unpinned `jax[cuda12]` (resolved to 0.12.1 on 2026-12-12), mujoco 3.3.7, playground 0.0.5; clones the repo to `/marimo/jpw-repo`); ~10 min. Launch with
`bash tools/run_detached.sh NAME 0.3 -- /marimo/ve5/bin/python -u -m jpw.train <args> train.out_dir=/marimo/runs`
(`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` -> at most ~3 runs plus nothing else; four processes OOM'd, an eval started beside 3 training
runs OOM'd). Two processes cloning `mujoco_menagerie` at once crash one of them: stagger launches. First compile takes 8-10 min.
Speed: ~5k env steps/s per GPU alone, ~1.45 it/s; three runs sharing a GPU each get 0.4-0.6 it/s.

**Hugging Face checkpoint sync:** private model repo `rayaanoidpr/jpw-runs`; `tools/sync_to_hf.py --repo ... --run-dir ... --log ...`
uploads the log and `ckpt_latest/best/final` every 600 s and squashes history so overwritten copies do not accumulate (it retries on HTTP
500; an earlier version died and lost L1/L2 backups). The token is the user's, read from `HF_TOKEN`; **on the user's laptop it is at
`~/.cache/huggingface/token`; place it on a sandbox only with fresh approval, mode 600 at `/marimo/.hf_token`, `os.remove` afterwards.**
**The HF repo was emptied on 2026-12-13 at the user's request (all 23 files, history squashed): the control, T1, L1, L2 checkpoints and all synced logs are GONE from HF.
The control and L1/L2 checkpoints therefore no longer exist anywhere we know of (their sandboxes are gone); retraining the control (~4 h on AMD) is the way to get them back. Result numbers remain in `docs/results/`.**

**Where checkpoints and logs live now:**
- AMD `~/jpw_baselines/runs`: `ppo_curriculumon_4500it_seed0` (best, final), `mimic_eta0.05_6k_seed0` (best, final, latest),
  `jepa_ladder_L3_stateinput_fulljepa_seed7` (best, latest; killed at ~it 4600), `jepa_control_riskhead_learnedcont_seed7` (R1: all three),
  `jepa_control_failurebank25_seed7` (B1: all three; held-out eval submitted as job 7872, **pending when last checked**). 1.2 GB.
- AMD `/mnt/data/rayaang/jpw_dg/runs` (28 GB of dip-era runs A0-A5, B0-B5, E1-E4) was **deleted 2026-12-13** at the user's request (their numbers are in `docs/results/dg_*`); ~2 MB of old code remains there.
- Laptop `C:\Users\Rayaan\Downloads\jepa_parkour_papers\` (+ subfolders `jepa_wm`, `playwm_page`, `trust_what_repeats`): ~25 PDFs with
  `.txt` extractions. Not in the repo. Local HF log copies: `C:\Users\Rayaan\.claude\jobs\06786e10\tmp\hf_runs\` (X1, X2 logs).

---------------------------------------------------------------------------------------------------------------------------

## 5. Baselines (the bars to beat)

| Agent | Success | Notes |
|---|---|---|
| PPO, curriculum on (`ppo_curriculumon_4500it_seed0`, 4,500 its, 221M steps) | **0.870** at it 4500 (256 eps, training terrain, seed 0). An earlier identical-recipe run P3: 0.818 | per tile (P3): stairs_down .98 stairs_up .96 boxes .99 rough 1.00 slopes/flat 1.00 climb_down 1.00 climb_up .71 gap .48 **stones .02**. Re-measured run: climb_up .82, stones .01. PPO needs ~1,500-2,200 its before it learns at all; 1,500-it runs scored 0. Curriculum off: 0 after 73.7M steps. |
| mimic eta 0.05 (`mimic_eta0.05_6k_seed0` re-measured; R2 original 0.79-0.86 through 12k its) | **0.796** at it 5500 (no it-6000 eval) | original R2 per tile: flat/slopes 1.0, climb_down .99, stairs_up .97, gap .96, rough .96, boxes .94, stairs_down .86, climb_up .78, **stones .04**. eta 0.1 runs ended 0.69 (R4), eta 0.2 plateaus lower. R1 (eta 0.1) showed exploitation (imag surv .966 vs real .887 at it 11000); R2 did not (.989/.988) [M]. |
| TGI (ETH, ANYmal-D; their task, not ours) | 91.0% (Newton) / 81.6% (PhysX) vs PPO 81.2 / 76.4 after 30k its, 5.6 h | [L] numbers read by an agent; includes a success-guided curriculum that tracks ~80% success on the curriculum's own terrain (not a fixed benchmark). Uses a physical-state model + exact terrain lookups, Muon, policy EMA. Ablation: no terrain features -> 15.8% vs 86.5%. |

Both our baselines are single seeds on 256 episodes (+-10-15 points); treat PPO 0.82-0.87 and mimic 0.79-0.86 as a statistical tie.
The baselines have **not been evaluated on held-out terrain** (needs a PPO checkpoint loader; mimic loads via `checkpoint.load`).

---------------------------------------------------------------------------------------------------------------------------

## 6. The JEPA experiments, in order (all one seed unless stated; run names are the real ones)

### 6.1 Early history (2026-11 .. 12-07; details in `findings.md`)
- Root cause of the first failures: Playground's Go1 reward is clipped at 0 (0 on 99.7% of steps for an untrained policy) -> unclipped
  reward; the alive bonus then dominated (policy stood still). Goal-reaching AME2 reward with no bonus and a -500/s termination
  penalty fixed that [M, findings 1-2, 10]. Decoder heads + analytic reward beat learned reward heads (mean flat-terrain survival 874 vs
  304 steps), stabilisers (EMA actor, cosine LR decay, element-wise clip, beta2 0.95) fixed falling but not the gait [M].
- `tiles-long` (2 GPUs, 2048 envs, 20k its): corrected eval 75% @2000, 77% @6000, 46% @10000, 43% @16000; NaN at ~17,200 (guards added).
  The **late-training dip** was reproduced on another GPU/seed [M]. Early evals before commit `415516a` were biased by an eval bug (section 11).
- Dip investigation (`degradation_investigation.md`): ensemble penalty + latent noise helped early learning but not the dip; per-sample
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

### 6.2 The 2026-12-11..13 rounds (the user's current goal), **latent policy input unless noted**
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

(R1 held-out: .676/.673 from the AMD log, recorded with its full diagnosis in `docs/results/jepa_R1_B1_amd_2026-12-13.txt`; an earlier poll's .685/.691 was misread.) The original sandbox-6f0b runs of D1/R1/B1 are lost (last seen 0.602 / 0.694 / 0.723 at it 4500/4000/4500).
`jepa_round2_*` files in `docs/results/` hold these numbers; the table above is the consolidated copy.

**R1 diagnosis (training terrain, ckpt_final; full table in `docs/results/jepa_R1_B1_amd_2026-12-13.txt`):** success .677; ENDEDBY tilt .193 belly .143, **70% timeouts**; per tile stairs_down .62 stairs_up .51
boxes .75 rough .57 slopes/flat ~1.0 stones .00 climb_up .36 climb_down .90 gap .92; model err@1/8/32 = 1.50/1.96/2.18; imagined survival .968 vs real .947
(well calibrated) but imagined/real reward 2.86 [M].

---------------------------------------------------------------------------------------------------------------------------

## 7. What we learned (and how sure we are)

1. **The reward definition decides whether anything learns** (clip at 0, alive bonus). Settled [M].
2. **Late-training collapse is a property of the latent agent, not a bug** and reproduces across hardware, seeds and ~20 variants. Curriculum on makes it
   worse/earlier; curriculum off delays it. No optimiser-side or data-side change we tried removes it [M].
3. **Model beliefs are the likelier failure site, but it is correlational.** Imagined survival stays ~0.93-0.97 while real survival of the same policy falls
   to 0.5-0.65; the gap sits deep in episodes on stairs/climbs/stones/rough/boxes; a planner on the same model does not help [M]. We have not shown the
   model error *causes* the decline rather than following it [I].
4. **Making the model honest about falls is not enough.** R1 matched survival in aggregate (.968/.947; late-episode optimism on stones/climb_up/stairs_up remains) and stopped dipping, yet success is ~0.68 because the policy
   times out; progress optimism (2.86x) is what remains [M]. This also matches the hierarchy's reward-optimism gap [M].
5. **What the policy reads matters more than most training tricks:** exact-state input reaches 0.81-0.82; latent 0.745; decoded-state 0.50; a model that
   decodes its own state for the policy was *worse* than the latent. Why is unknown [M, H].
6. **Most additions hurt and stacking multiplies the damage** (S 0.09). Foot patches (T2) were clearly harmful in two settings; the cause was never isolated [M].
   Imagination noise 0.2 and prioritised/faithful start draws did not help [M]. Our own implementation of the start draw was unfaithful (no 1/q), the faithful
   one (P2) also failed, but P2 lacked the paper's model-ranked resets [M, I].
7. **Stones is ~0 for every agent** (PPO .02, mimic .04, JEPA 0-.10). Hypotheses (untested): 12x8 heightmap at ~0.13 m cannot resolve the 0.05-0.17 m gaps;
   the robot freezes in front of pits; the PPO/mimic reward gives no gradient across pits. TGI gets 69-78% with foothold-level terrain patches [L].
8. **Sample efficiency:** JEPA ~24.6M steps/run vs PPO 221M, yet PPO wins. The JEPA agent peaks fast (0.70-0.80 by it 3000) and then does not hold [M].
9. **Horizon:** `wm.pred_horizon=32` prevents learning; 16/16 did not learn in X1 either; TGI finds H=32 best, NablaMimic H=64, MBPO chunks of 2-4 [M, L]. Reasons unknown.
10. **Domain randomisation is essential** for robustness: a policy trained without it falls in ~45 steps under randomised physics [M, old corridor env].
11. **Systems:** Triton GEMM must be off; GPU sharing divides throughput; two-GPU data parallel works (replicas identical) [M].
12. **Exploration of the literature found no paper that trains a legged policy by analytic gradients through a learned *latent* model** [L, absence not exhaustive];
    every JEPA paper uses a sampling planner and short horizons. Treat our setup as unproven territory.

**Things that were claimed and are NOT established** (do not rely on them): that K=8 vs H=32 mismatch is *the* cause (fixes failed); that the failure bank
fixes the dip (it did not); that the hierarchy "removes the fall gap" (one seed, aggregate only); that foot patches hurt *because of* the patches;
that "model side is the problem" in general (R1 shows a calibrated survival model still gives 0.68).

---------------------------------------------------------------------------------------------------------------------------

## 8. How to read the diagnostics (`jpw.diagnose --late`)

- `EVAL ... success=[a, b] mean=m`: two 1,024-episode evals on the training terrain.
- `TYPES`: per-tile success. `LEVELS`: per-difficulty. `ENDEDBY`: share of episodes whose termination condition held (tilt/belly/fell/left_tile/base_done);
  timeouts are the remainder (a high timeout share with low success = the agent survives but does not reach the goal).
- `MODEL err@1/8/32`: open-loop decoded-state error in nominal units; unc@: ensemble disagreement. `PERTYPE t0=N`: error | imagined/real survival | windows,
  for windows starting N steps into an episode (t0=128/192 are where optimism shows; counts get small, e.g. 6-30 windows).
- `IMAGINE`: summed imagined vs real reward and survival over 32 steps; **imag/real reward is the progress-optimism number** (control 1.17, D1 2.43, R1 2.86).
- Not available for `wm.foot_feat > 0` checkpoints (crashes). The GPU memory fraction must leave room (an eval + diagnosis beside a training run OOM'd).

---------------------------------------------------------------------------------------------------------------------------

## 9. Current state, uncertainties, and a warning

- **Nothing is known to be running.** Last confirmed: AMD job 7816 (R1+B1) COMPLETED; job 7823 (an `amd_eval` I did not submit) COMPLETED; job 7872 (B1 held-out
  eval + diagnosis, submitted by me on 2026-12-13) PENDING. Sandbox sb-1de7 idle and unreachable for ~3 polls; sb-6f0b and older gone.
- **Another agent session is active.** Evidence: on 2026-12-12 someone launched `jepa_control_decodedinput_seed7` on sb-1de7 (with an HF sync) that I did not,
  wrote `heldout_P2.log`/`heldout_D1.log` and deleted P2's checkpoints, submitted AMD job 7823, and pushed result commits `9e1162d` and `1a0ce23` (P2, D1) before my own push.
  Same git author. It may be the user running a second terminal. Before any destructive action or push: `git fetch && git log HEAD..origin/main`, `ls` run dirs,
  and prefer asking the user. Some result files therefore overlap (`jepa_round2_p2_*`, `jepa_round2_d1_*` and the combined `jepa_round2_p2_r1_d1_*`).
- **A cron poll prompt is stale.** The user's scheduled "Poll the live machines" prompt still names sb-6f0b, job 7808 and the 2026-12-10 plan. It exists only in the
  user's Claude session; the correct targets are in section 4.
- **Unrecorded / lost:** original D1/R1/B1 on sb-6f0b; `jpw.diagnose` numbers for B1 (job 7872 pending); per-tile imag/real reward split by quantity (never computed); T2/S model diagnostics;
  baseline held-out evals; seed replication of anything.
- **Repo audit 2026-12-13:** see section 14.
- **Memory notes** (the Claude auto-memory directory, not in the repo) cover cluster quirks, the reward-clip finding, poll format, the live sandbox and the second-seed rule.

---------------------------------------------------------------------------------------------------------------------------

## 10. What to do next (ranked; details in `roadmap_2026-12-13.md`)

0. **Housekeeping first:** check job 7872; when B1's held-out + diagnosis finish, append them to `docs/results/jepa_R1_B1_amd_2026-12-13.txt` (R1 is already recorded), delete weak checkpoints
   (R1 and B1 on AMD) per the standing rule, commit.
1. **Gap check, no GPU:** split R1's (and the control's) imagined/real reward gap by tile and by quantity (decoded linvel, integrated position, reward terms). Hypothesis [H]:
   the model predicts forward progress while the real robot is blocked at a step edge on stairs_up/climb_up/stones.
2. **R2a pessimistic reward** [H]: imagined reward = min(analytic reward, symexp(learned reward head)). The reward head regresses the *real* reward
   (symlog), so it is calibrated on stuck states in a way the integrated-velocity reward is not. Flag `ac.reward_min_learned`, small change in `_rollout`
   (`wm.reward_symlog`, `symexp`). Run on top of R1.
3. **R2b progress supervision** [H]: add a multi-step displacement/heading loss on decoded velocities against real data so the quantity the reward uses is trained directly.
4. **M1 capacity probe** [H]: `wm.pred_hidden=1024 pred_depth=3` (the arm in `tools/arms_ladder.py` currently says 2048 x 4, which is ~20x the dynamics compute; use 1024 x 3, ~4x).
   First compare training vs held-out world-model error to see whether the model is capacity- or data-limited. Do **not** build two-phase distillation unless M1 helps:
   distillation cannot raise accuracy, a frozen early encoder would not have seen late-policy states (the weak tiles), and stacked machinery has failed here (S 0.09).
5. **Architecture ideas, only after 1-4** (evidence thin): terrain-FiLM/cross-attention dynamics (TGI ablation 86.5 -> 15.8 without terrain features [L]), per-leg shared
   structure + mirror symmetry, contact-gated heads; inverse-dynamics head weight 0.1 (DA-LeWM, planning results only), feet aux head, ensemble disagreement as a policy input.
6. **Longer runs only for an arm whose curve climbs** (R1 is flat 0.64-0.71 for 4,000 its; resuming loses the replay buffer).
7. **Baseline hygiene:** held-out eval of PPO/mimic (needs a PPO loader), seeds, the refreshed run budget, confirmation of the 0.74 threshold, update `roadmap` after each batch.
8. **Later (excluded for now):** soft penetrable obstacles for climb_up, foot-edge penalty, the Puppeteer hierarchy (needs a tracker retrain; tracker checkpoint lost), RGB-D (Phase C of the roadmap).

---------------------------------------------------------------------------------------------------------------------------

## 11. Errors and retractions you should know about

- **Evaluation bug (fixed in `415516a`).** `jpw.eval` before that commit counted episodes as they finished, so successes (which need the full 400 steps) were
  under-counted, sometimes to 0%. All evaluation numbers in `findings.md` sections 11-16 and early-2026-12 messages are biased downward; training curves were not affected.
- `findings.md` section 17's "most likely cause" (gradient sharpness) and section 18's "model exploitation beyond K=8" were later partly contradicted by failed fixes.
- Hypothesis "FIFO replay forgets falls" (failure bank) was tested and the bank did not fix the dip.
- The paper ID "H-JEPA" appears as 2610.06805 in `findings.md`, 2610.12818 is LeWAM (no hierarchy); the hierarchical paper we read in the JEPA folder was ID-WM (2610.42146).
- I (the previous agent) said the PlayWM numbers and several JEPA numbers came from a blog article / abstracts; they are tagged [L] with that caveat in section 12.
- The P1 arm (`ac.start_prio`) is *not* what the Trust-What-Repeats paper does; P2 is the faithful variant. Do not cite P1 as a test of that paper.
- My smoke test of P1 on the sandbox OOM'd (memory fraction 0.07); that was a memory issue, not a code bug.

---------------------------------------------------------------------------------------------------------------------------

## 12. Literature index (IDs as recorded; "unaudited" = resolved on arxiv.org but not independently checked)

Read in full by an agent: TGI 2611.41771 (leggedrobotics/terrain-grounded-imagination), NablaMimic 2610.41654, Trust What Repeats 2611.27648 (XZDang13/trustmimic),
SuperMimic 2610.28480, RWM-U 2504.16680, CMPO/chunk-wise MBPO 2610.14564, LeWM 2603.19312, DINO-WM, Robot Parkour 2309.05665, Extreme Parkour 2309.14341, ANYmal Parkour 2306.14874.
Partly read / abstract only: JEPLO 2609.15770 (a JEPA for LiDAR legged locomotion; looks closest to our setting, **not fully read**), PWM 2407.02466, PSG-JEPA 2608.06799,
PLDM 2502.14819, JEPA-WMs 2512.24497, LuBan 2612.08572, DA-LeWM 2608.18746, Spectral-target 2609.04264, UA-WMP 2612.04822, RWM audit 2611.23118, XMimic 2611.20452,
AME-2 2601.08485, DELTA 2608.22033, LeWAM 2610.12818, ID-WM 2610.42146, Puppeteer 2405.18418 (HTML only), PlayWM (haddyalchaer.com/playwm, an article), Eurekaverse 2411.01775,
UED benchmark 2610.40364, BIRD 2010.12142. **No paper could be confirmed as NeurIPS 2026** (`research_neurips2026_search_2026-12-12.md`). Foundational reading list suggested
to the user: SHAC 2204.07137, Suh et al. 2202.00817, Metz et al. 2111.05803, Dreamer 1912.01603, MBPO 1906.08253, DayDreamer 2206.14176, PETS 1805.12114, Robotic World Model 2501.10100 (IDs from memory, unchecked).

---------------------------------------------------------------------------------------------------------------------------

## 13. Checklist for a new agent in its first hour

1. `git pull`; read this file, `roadmap_2026-12-13.md`, `docs/results/INDEX.md`; check `git log -10` for another agent's commits.
2. Ask the user which machine is live (URL + token for a sandbox arrive in their message; the HF token needs approval). Poll AMD: `ssh iisc_amd 'squeue -u $USER; sacct -X -S 2026-12-12'`.
3. Do not start a run before reading section 1 (rules) and section 4 (traps); stagger launches; one seed per arm; 6k iterations; no early kill; overwrite one checkpoint.
4. After any run: held-out (seeds 1, 2) + `jpw.diagnose --late`, `docs/results/<descriptive>.txt`, commit, delete weak checkpoints, report in a table with curves.
5. Keep this file current: change section 6 (table), 9 (state) and 10 (next steps) whenever something happens.

---------------------------------------------------------------------------------------------------------------------------

## 14. Repo audit (2026-12-13)

Done: old roadmaps and dip-era sbatch scripts archived (`docs/archive/`, `slurm/archive/`) with banners; `tools/sb_setup.md` rewritten (the old procedure was obsolete);
README updated (code map, current practice, stale `ckpt_0010000` paths, "frozen" wording); tests re-run (43 passed, 19 skipped, section 3); no secrets in tracked files
(scanned for HF-token and sandbox-token patterns).
Left as is, deliberately: `tools/sb_up.sh`, `sb_poll.sh`, `sb_watch.py`, `sb_sumr.py`, `log_diag.py` (legacy but harmless, they hard-code old sandbox paths);
`slurm/train.sbatch`, `eval.sbatch`, `eval_types.sbatch` (still valid generic launchers); the exploration flags in `jpw/config.py` that the user later excluded
(`ac.plan_*` MPPI, `ac.cut_eta`, `wm.foot_feat`) and `jpw/diagnose.py`'s foot_feat crash (not fixed); the overlapping `docs/results/jepa_round2_*` files from two sessions.
Deleted at the user's request on 2026-12-13: the 28 GB `jpw_dg/runs` on AMD and all HF repo contents (section 4). The user explicitly kept the papers folder on the laptop.
Not in the repo and therefore not auditable: the papers folder and the Claude auto-memory notes.
