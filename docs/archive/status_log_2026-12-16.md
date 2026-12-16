> **Archived 2026-12-16** (formerly `docs/HANDOFF.md`). Current state: `docs/STATUS.md`. Kept for the infrastructure traps (section 4), retractions (11), literature index (12) and the run-by-run log (9).

# HANDOFF - everything we know about jepa-parkour-wm (written 2026-12-13)

Read this first. It is written for an agent (or person) who has never seen this project. It states the goal, the user's
standing decisions, the code, the infrastructure and its traps, every result we have, what each result does and does not
show, what is lost or unknown, and what to do next. The forward plan is `docs/ROADMAP.md`; all numbers are in `docs/RESULTS.md`; the older documents
(`docs/archive/findings.md`, `docs/archive/history.md`) are history; the file index is `docs/README.md`.

**Evidence tags used below:** [M] measured by us (the number is in `docs/RESULTS.md`, the raw logs `docs/results/raw_*.txt`, or a cluster log); [L] read in a paper by one of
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
  held-out** (0.764 on its last training eval) [M]. Every change tried on top of it (14 arms, `docs/RESULTS.md` and section 7) was equal or worse.
  Giving the policy the *exact simulator state* lifts it to 0.81-0.82 held-out (arms L1/L2) [M] but the user ruled that out
  as a policy input (it is not available on a real robot / with depth).
- **What the diagnostics say:** the JEPA model is over-optimistic late in episodes on the weak tiles (stairs_up, climb_up,
  stones, rough, boxes). One arm (R1: learned continue + risk head) removed the *fall* optimism, yet success stayed ~0.68
  because ~70% of its episodes now *time out* alive; the remaining gap is **progress optimism** (imagined reward 2.86x the real
  reward) [M]. Stones is ~0 for every agent we have (PPO 0.02, mimic 0.04) [M].
- **Open next steps:** D2 first (policy reads the model's decoded state; its no-training test, job 7873, is queued on AMD), then R2b progress
  supervision / R2a pessimistic reward on top of D2, a held-out PPO eval for the real bar; see section 10. Note: the control's encoder reads the
  privileged observation block, so the latent control is not information-poorer than L1/L2 (section 9).
- **Be careful:** another agent session was acting on the same repo and machines on 2026-12-12/13 (section 9).

---------------------------------------------------------------------------------------------------------------------------

## 1. The user's decisions and standing rules (chronological; these override defaults)

| When | Decision | Consequence |
|---|---|---|
| 2026-12-05 to 07 | Keep the JEPA latent, add decoder heads that decode the exact physical state; compute reward/termination analytically from the decoded state. Rejected "just build a physical-state model". | The architecture in section 3. |
| 2026-12-07 | Parkour skills from reward only (no mocap); RGB-D after the privileged baseline; seed replication of baselines deferred. | `docs/PLAN_RGBD.md`. |
| 2026-12-09 | Second seed only for arms that look promising on the first seed. | `feedback-second-seed-only-if-promising` memory. |
| 2026-12-10 | **Goal = beat PPO and mimic with a JEPA-trained policy. Stop worrying about the dip.** | `docs/archive/history.md` (old roadmap section). |
| 2026-12-10 | No CEM / MPPI / MPC planners: "we are training a policy itself". No physical-state (TGI-style) agent for now. PlayWM-style redesign dropped. Puppeteer hierarchy on the back burner. RGB-D only after baselines are beaten. | Those directions are *excluded* unless the user reverses them. |
| 2026-12-10 | Every run goes to **6k iterations, no early-kill rule**. One seed per arm; **no second seed until the first does well**. Descriptive run names. | All arms in `tools/arms_ladder.py` follow it. |
| 2026-12-10 | **Storage is tight:** one overwritten `ckpt_latest.pkl` + `ckpt_best.pkl` (+ `ckpt_final.pkl`) per run (`train.ckpt_overwrite=true`); delete checkpoints (never logs) of weak arms. | HF sync squashes history. |
| 2026-12-11 | "Why are we still using the perfect state input? The base control was good enough. We need to improve on that." | **The control (latent policy input) is the agent to improve.** L1/L2 (exact state) are only diagnostics. |
| 2026-12-11 | Terrain-aware data and model for the weak tiles; wait for the diagnosis before building soft-obstacle climbing. No 12k-iteration extensions "for now". | T1/T2 then the diagnosis-driven round 2. |
| 2026-12-12 | HF-token placement is approved **per sandbox** and the token must be deleted from the sandbox afterwards. | Ask again for every new sandbox. |
| 2026-12-13 | Asked to judge (not yet run): bigger predictor + two-phase distillation; extend R1; fix its progress optimism. | Section 10. |

Process rules that recur in every request: report polls as a **table with the roadmap stage and eval curves per run**, and say
whether a run finished, errored, or a machine is unreachable; after a run finishes run held-out eval (terrain seeds 1, 2) and
`jpw.diagnose --late`, record in `docs/RESULTS.md` (and append raw output to the matching `docs/results/raw_*.txt`), commit; never write a sandbox token or the HF token into the repo; never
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

## 5. Baselines and 6. Experiments: moved to `docs/RESULTS.md`

All baseline numbers (section 5 of the old layout), the full arm-by-arm register with curves and held-out scores (old section 6), the R1 diagnosis and the
control diagnosis now live in **`docs/RESULTS.md`** so that numbers are in one place. Headline: PPO 0.870, mimic 0.796, JEPA control 0.745 held-out, no arm beat the control
(L1/L2 with exact-state input reach 0.81-0.82 but are excluded). Raw logs: `docs/results/raw_*.txt`.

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

- **D2 seed 7 FINISHED (held-out .780/.785, best non-exact-state agent; RESULTS 2.2).** **Running on molab sandbox `sb-48a782282cbb3f82`** (3 runs = the
  GPU's limit at mem fraction 0.3; each with `tools/sync_to_hf.py` to `rayaanoidpr/jpw-runs` every 600 s; D2 seed 7's ckpts and log are there too):
  `jepa_ladder_D2_decodedonly_jepaloss_12k_seed8` (since ~17:10, D2 + `train.seed=8 train.iters=12000`: D2's second seed and the longer run; in-run curve
  peaked .856/.857 at it 5500/6000, then COLLAPSED (.588 by it 11500). **Recorded: `ckpt_best` (it 6000) held-out .8535/.8467 (mean .850) = best JEPA number;
  `ckpt_final` .549/.541** (tilt .37, imag/real reward 2.24): the late dip is back on long runs, so keep the best checkpoint / stop near 6k.
  **D2T FINISHED and recorded:** held-out ckpt_best (it 3000) .836, ckpt_final .820 (D2 seed 7 .783).
  **Sandbox sb-48a7 RECLAIMED 2026-12-14 ~01:30.** On HF `rayaanoidpr/jpw-runs`: D2H finished; D2M (Muon) and D2W (wd 0.1) killed at ~it 8700 / 9600 (best + latest). **Muon and weight decay did NOT fix the late collapse** (RESULTS 2.2).
  **2026-12-15: new sandbox `sb-294a88bba32fc203`** (fresh repo `/marimo/jpw7`, venv `/marimo/ve7`: jax 0.12.1 cuda12, mujoco 3.3.7, optax 0.2.9; `/marimo/jpw` and `/marimo/ve6` there are broken leftovers). HF token at `/marimo/.hf_token` (user-approved for this sandbox; delete when done).
  Running there with HF sync: **D2I** `jepa_ladder_D2I_decodedonly_intent_seed7` (INTACT local-intent head, `wm.intent_coef=0.1`, 6k) and **D2A** `jepa_ladder_D2A_decodedonly_anchor1_12k_seed8` (actor trust region to a slow anchor, `ac.anchor_coef=1 ac.anchor_ema=0.9999`, 12k seed 8). Commit `91b3758` (also logs SADL collapse stats `wm/var_share`, `wm/erank`).
  **D2I FINISHED and recorded (2026-12-15):** held-out ckpt_best (it 3000) **.815**, ckpt_final .758 (D2 seed 7 .783, D2T .836); intent_r2 .92 but no gain beyond seed noise, same decline after it 3000. **D2A FINISHED and recorded:** held-out ckpt_best (it 6000) .720, ckpt_final .700: no collapse (Adam final .545) but frozen at ~.70 (Adam best .850); collapse_check: early model fits late data (err32 2.59 vs 4.67 in D2-12k). Coef 1.0 too strong.
  **Next steps launched 2026-12-15 (user-approved), commit `603730b`:** on sb-294a **D2MT** `jepa_ladder_D2MT_decodedonly_muon_tileboost_seed8` (Muon + D2T tile prior, 6k; train pid 40759, sync 40766) and **D2M7** `jepa_ladder_D2M_decodedonly_muon_seed7` (Muon's second seed, 6k; train 40946, sync 40953); **D2A01** `jepa_ladder_D2A01_decodedonly_anchor01_12k_seed8` (weaker trust region 0.1, 12k): AMD job 7968 sat in the queue and was cancelled; now on sb-294a (train pid 13827, sync 13834).
  **Sandbox sb-294a RECLAIMED 2026-12-15 evening (HTTP 410)** after all three runs finished; their held-out eval chains were lost. On HF `rayaanoidpr/jpw-runs`: best/final/latest ckpts + logs of D2A01, D2MT, D2M7 (logs copied to `C:\Users\Rayaan\WM\hf_runs\`). **D2A01 (anchor 0.1) is the first 12k run with no late collapse at a high level: in-run .876 peak (it 10500), .871 at it 11500.** D2MT collapsed after it 3000 (peak .841); D2M7 peaked .779 then collapsed (D2M's .879 is partly seed). **Held-out evals done on new sandbox sb-b301cbdfba2b1cba** (repo `/marimo/jpw8`, venv `/marimo/ve8`; ckpts pulled from HF with the token passed in memory only, not stored): **D2A01 ckpt_final .885 (best .878) = best JEPA held-out, 1.2 points below PPO .897, from a final checkpoint (no selection needed)**; D2MT best .861 / final .559; D2M7 best .780 / final .257 (Muon collapses on both seeds; D2M's .879 was largely seed). Next: D2A01 second seed; D2A01 + D2T tile prior (stairs_up .93 vs PPO .98).
  **Running on sb-b301 (launched 2026-12-15, user-approved, commit `0c9423c`), HF token at `/marimo/.hf_token` (mode 600, user-approved; delete when done):** **D2A01S7** `jepa_ladder_D2A01_decodedonly_anchor01_12k_seed7` (train pid 40384, sync 40391) and **D2A01T** `jepa_ladder_D2A01T_decodedonly_anchor01_tileboost_12k_seed8` (train 40557, sync 40564), both 12k.
  **Both FINISHED; sandbox sb-b301 then RECLAIMED (2026-12-16) before any held-out eval.** Ckpts (best/final/latest) + logs on HF; logs copied to `C:\Users\Rayaan\WM\hf_runs\`. In-run: **D2A01S7 flat ~.65 from it 3000, final .600 (does not replicate seed 8)**; **D2A01T peak .863 (it 7000), final .854, no collapse** (D2A01 seed 8 .871). **Pending: held-out evals of both** (AMD unreachable; needs AMD or a new sandbox). Keep ckpt_best for all.
  Gotcha: on a fresh venv, two runs started together both try to clone mujoco_menagerie and one dies; start one, wait for "Successfully downloaded mujoco_menagerie", then the next.
  **AMD job 7947 COMPLETED and recorded:** held-out D2M ckpt_best (Muon, it 2500) **.879 = best JEPA** (PPO .897; gap mostly stairs_up .86 vs .98); D2H final .831; D2W best .761. Job 7954 COMPLETED: D2H ckpt_best (it 3000) .819 (final .831 is better). AMD: nothing queued.
  **Late-collapse check done** (`tools/collapse_check.py`, RESULTS 2.2): the world model did NOT lose plasticity; the policy moved first; actor weight norm +40%. New flags: `train.optim=muon`, `train.weight_decay`, `wm.reset_every/reset_alpha` (shrink-and-perturb; deprioritised by the check).
  **AMD job 7883 COMPLETED:** held-out at 1,024 eps: PPO .897 (seed 0 .8945), mimic .778 (seed 0 .778). Standing: PPO .897 > D2-12k best .850 > D2 .783 ~ mimic .778 > control .745. AMD: nothing queued.
  Job 7879 (D2T + evals) was cancelled when D2T moved to the sandbox; 7882 (same evals on 2 GPUs) cancelled for 7883. Next: D2H (finer policy-only heightmap; not coded, propose design). A 6k seed-8 run
  was started and stopped at the user's request a few minutes in (`runs/jepa_ladder_D2_decodedonly_jepaloss_seed8`, near-empty, can be ignored). Sandbox layout: repo `/marimo/jpw`, venv `/marimo/ve6`
  (built fresh; jax 0.12.1, mujoco 3.3.7), runs `/marimo/runs`, logs `/marimo/logs`. `/marimo/jpw-repo` and `/marimo/ve5` on this sandbox are broken root-owned
  leftovers (no .git, no python): do not use them. HF token placed at `/marimo/.hf_token` (mode 600) with the user's approval for this sandbox; remove it when done.
- **AMD: nothing queued.** Jobs 7872 (B1 held-out eval) and 7873 (D2-eval on L3 `ckpt_best`) were cancelled at the user's request on 2026-12-13 before they
  started (node full). So B1's held-out numbers and the no-training L3 exact-vs-decoded test are still **not measured**; their checkpoints are only on AMD
  (`runs/jepa_control_failurebank25_seed7`, `runs/jepa_ladder_L3_stateinput_fulljepa_seed7`). The D2 run tests the same question directly. Round 2 finished
  earlier: job 7808 (N1+P1, P1 ran without a crash), 7816 (R1+B1), 7823 all COMPLETED.
- **Another agent session is active.** Evidence: on 2026-12-12 someone launched `jepa_control_decodedinput_seed7` on sb-1de7 (with an HF sync) that I did not,
  wrote `heldout_P2.log`/`heldout_D1.log` and deleted P2's checkpoints, submitted AMD job 7823, and pushed result commits `9e1162d` and `1a0ce23` (P2, D1) before my own push.
  Same git author. It may be the user running a second terminal. Before any destructive action or push: `git fetch && git log HEAD..origin/main`, `ls` run dirs,
  and prefer asking the user. Some raw result sections therefore overlap (P2 and D1 appear twice in `raw_4_*`).
- **Poll prompt replaced 2026-12-13 (twice).** The stale cron poll (sb-6f0b, job 7808) is gone; the current session-only cron (minutes 17 and 47) polls D2 on
  sb-48a7 through a local wrapper script that holds the sandbox token outside the repo, and only glances at AMD. It dies with the Claude session.
- **Policy-input finding (2026-12-13, [M] from code):** the encoder reads the full 176-d observation *including the 123-d noise-free privileged block*
  (`models.py` `ObsEncoder`, `go1_state.py` layout), so the "latent" control is not a non-privileged policy: it has the same information as L1/L2's exact
  state except the aux-only foot positions. L3 and the control differ only in policy input. Hypothesis [H]: the 7-8 point gap is the latent
  *representation* (non-stationary encoder, imagined latents off the encoder manifold beyond K=8), not information. Flag `ac.decoded_only` (commit
  `76b7489`, with `ac.state_input`) makes the real-env input decode(encode(obs)), the same quantity imagination already feeds the actor; arm D2 =
  L2 settings + that flag. A truly deployable policy would need an encoder on the noisy 48-d proprio + history + heightmap only; that applies to every arm.
- **Unrecorded / lost:** original D1/R1/B1 on sb-6f0b; `jpw.diagnose` numbers for B1 (job 7872 pending); per-tile imag/real reward split by quantity (never computed); T2/S model diagnostics;
  baseline held-out evals; seed replication of anything.
- **Repo audit 2026-12-13:** see section 14.
- **Memory notes** (the Claude auto-memory directory, not in the repo) cover cluster quirks, the reward-clip finding, poll format, the live sandbox and the second-seed rule.

---------------------------------------------------------------------------------------------------------------------------

## 10. What to do next (ranked; details in `docs/ROADMAP.md`)

0. **Housekeeping first:** check job 7872; when B1's held-out + diagnosis finish, append them to `docs/results/raw_4_control_era_2026-12-11_to_13.txt` and `docs/RESULTS.md` (R1 is already recorded), delete weak checkpoints
   (R1 and B1 on AMD) per the standing rule, commit.
0b. **D2 is the new base (held-out .783 vs control .745, L2 .822).** Its losses are belly/tilt terminations at the obstacle (climb_up .39, stairs, rough, boxes);
   progress optimism is gone (imag/real reward 1.04) and survival is optimistic early-mid episode on climb_up/stones/stairs_down/rough. Ranked next (proposed to the user
   2026-12-13; (i), (ii) and D2F launched, see section 9): (i) DONE, `tools/decoder_check.py`: all decoded groups are within 0.2-0.5 nominal except `feet_z`
   (absolute world foot height, unobservable: 9 cm RMS, 22 cm on stairs_down), which shifts actions by 0.05 rms -> arm D2F; (ii) **D2 + fall-aware imagination**
   (`ac.learned_cont=true wm.cont_fall_weight=10 wm.risk_loss_coef=1.0 wm.risk_pos_weight=3 ac.risk_penalty=0.5`), flags only; (iii) fixed tile prior oversampling
   climb_up/stairs (needs an env knob like `stones_share`; not the adaptive curriculum, T1 hurt); (iv) finer policy-only heightmap near the robot (env change; also for stones);
   (v) held-out 1,024-episode PPO/mimic evals for the real bar (PPO DONE: held-out .897; D2-12k best .850 is 4.7 below, losing on stairs_up/boxes/rough/stairs_down). The 12k seed-8 run collapsed after it ~6500: fix the late dip (or early-stop on held-out) before longer runs. R2a/R2b (progress fixes, items 2-3) are now LOW priority: D2's imag/real reward is 1.04.
   PPO's 0.870 is 256 episodes, one seed, and an identical-recipe run gave 0.818, so the real bar may be ~0.82-0.87 (the PPO eval needs a loader in `jpw.eval`).
   M1 (bigger predictor) is demoted: L2 beats mimic with the current model, so model capacity is not the bottleneck.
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
  under-counted, sometimes to 0%. All evaluation numbers in `docs/archive/findings.md` sections 11-16 and early-2026-12 messages are biased downward; training curves were not affected.
- `docs/archive/findings.md` section 17's "most likely cause" (gradient sharpness) and section 18's "model exploitation beyond K=8" were later partly contradicted by failed fixes.
- Hypothesis "FIFO replay forgets falls" (failure bank) was tested and the bank did not fix the dip.
- The paper ID "H-JEPA" appears as 2610.06805 in `docs/archive/findings.md`, 2610.12818 is LeWAM (no hierarchy); the hierarchical paper we read in the JEPA folder was ID-WM (2610.42146).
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
UED benchmark 2610.40364, BIRD 2010.12142. **No paper could be confirmed as NeurIPS 2026** (section "NeurIPS 2026 literature search" of `docs/archive/history.md`). Foundational reading list suggested
to the user: SHAC 2204.07137, Suh et al. 2202.00817, Metz et al. 2111.05803, Dreamer 1912.01603, MBPO 1906.08253, DayDreamer 2206.14176, PETS 1805.12114, Robotic World Model 2501.10100 (IDs from memory, unchecked).

---------------------------------------------------------------------------------------------------------------------------

## 13. Checklist for a new agent in its first hour

1. `git pull`; read this file, `docs/ROADMAP.md`, `docs/RESULTS.md`; check `git log -10` for another agent's commits.
2. Ask the user which machine is live (URL + token for a sandbox arrive in their message; the HF token needs approval). Poll AMD: `ssh iisc_amd 'squeue -u $USER; sacct -X -S 2026-12-12'`.
3. Do not start a run before reading section 1 (rules) and section 4 (traps); stagger launches; one seed per arm; 6k iterations; no early kill; overwrite one checkpoint.
4. After any run: held-out (seeds 1, 2) + `jpw.diagnose --late`, `docs/RESULTS.md` + the raw log appended to `docs/results/raw_*.txt`, commit, delete weak checkpoints, report in a table with curves.
5. Keep this file current: change `docs/RESULTS.md` (tables), HANDOFF sections 9 (state) and 10 (next steps) whenever something happens.

---------------------------------------------------------------------------------------------------------------------------

## 14. Repo audit (2026-12-13)

Done: old roadmaps and dip-era sbatch scripts archived (`docs/archive/`, `slurm/archive/`) with banners; `tools/sb_setup.md` rewritten (the old procedure was obsolete);
README updated (code map, current practice, stale `ckpt_0010000` paths, "frozen" wording); tests re-run (43 passed, 19 skipped, section 3); no secrets in tracked files
(scanned for HF-token and sandbox-token patterns).
Left as is, deliberately: `tools/sb_up.sh`, `sb_poll.sh`, `sb_watch.py`, `sb_sumr.py`, `log_diag.py` (legacy but harmless, they hard-code old sandbox paths);
`slurm/train.sbatch`, `eval.sbatch`, `eval_types.sbatch` (still valid generic launchers); the exploration flags in `jpw/config.py` that the user later excluded
(`ac.plan_*` MPPI, `ac.cut_eta`, `wm.foot_feat`) and `jpw/diagnose.py`'s foot_feat crash (not fixed); the overlapping P2/D1 sections in `raw_4_*` from two sessions.
Deleted at the user's request on 2026-12-13: the 28 GB `jpw_dg/runs` on AMD and all HF repo contents (section 4). The user explicitly kept the papers folder on the laptop.
Not in the repo and therefore not auditable: the papers folder and the Claude auto-memory notes.
