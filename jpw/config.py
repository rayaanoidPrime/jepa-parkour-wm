"""Configuration dataclasses, presets and `--set a.b=value` overrides."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, fields


@dataclass
class EnvCfg:
    name: str = "Go1Tiles"
    num_envs: int = 2048
    episode_length: int = 400      # 8 s at 50 Hz, as in TGI-ANYmal
    terrain_seed: int = 0
    # Per-env dynamics randomisation (friction, masses, COM, joint friction/armature, nominal pose, motor
    # strength), and Gaussian heightmap noise std in metres (0 = off).
    domain_randomization: bool = False
    hmap_noise: float = 0.0
    pit_scale: float = 1.0         # depth multiplier of the stepping stones' / gap's pits (1 = 0.8-1.5 m)
    stones_share: float = 0.0      # share of episodes on stepping stones (0 = the default prior, 0.25)
    # fixed (not success-guided) multipliers on the training tile-type prior, e.g. "climb_up:3,rough:2"; applied before stones_share.
    # Evaluation is uniform over tiles regardless (jpw.eval), so this only changes what the agent trains on.
    type_boost: str = ""
    goal_rate_weight: float = -0.01   # action-rate penalty of the goal reward (TGI-G1 uses -0.1)
    cmd_mode: int = 0              # 0 = goal task; 1 = velocity-command tracking task (low-level tracker for the hierarchy)
                                   # 2 = hierarchy: 3-d command action through the frozen tracker `tracker_ckpt`
    tracker_ckpt: str = ""
    # Success-guided curriculum (jpw.curriculum)
    curriculum: bool = True
    sgs_target: float = 0.8
    sgs_window: int = 16
    sgs_neighbor: float = 0.25
    sgs_kappa: float = 5.0
    sgs_temperature: float = 2.0
    sgs_uniform_mix: float = 0.0   # share of tile sampling mass spread uniformly over levels (0 = pure success-guided)


@dataclass
class WMCfg:
    latent_dim: int = 256
    hidden: int = 512
    depth: int = 3
    pred_hidden: int = 0           # latent-dynamics (predictor + ensemble members) width, 0 = hidden
    pred_depth: int = 0            # latent-dynamics depth, 0 = depth
    pred_horizon: int = 8          # K: open-loop latent prediction steps for the JEPA loss
    target_ema: float = 0.995      # EMA rate of the target encoder
    var_coef: float = 1.0          # VICReg variance term (anti-collapse)
    cov_coef: float = 0.04         # VICReg covariance term
    reward_coef: float = 1.0
    cont_coef: float = 1.0
    contact_coef: float = 1.0      # per-foot contact prediction
    cont_fall_weight: float = 0.0      # extra BCE weight on the fall class of the continue head (target 0): w = 1 + this
    contact_pos_weight: float = 1.0    # upweight "in contact" flags in the BCE
    contact_event_weight: float = 4.0  # extra weight on touchdown / liftoff transitions
    phys_coef: float = 1.0         # decoder head from the latent to the exact physical state (jpw.go1_state)
    phys_stopgrad: bool = False    # True: the decoder is trained on detached latents (its loss cannot reshape the encoder / dynamics)
    risk_loss_coef: float = 0.0    # > 0: add a risk head P(fall within the rest of the window | z, a) with this loss weight
    risk_pos_weight: float = 3.0   # extra BCE weight on the (rare) fall class of the risk head: w = 1 + this
    # weight of the decoded `feet_z` group (ABSOLUTE world foot height) in the decoder loss. It is not observable from the obs (the heightmap is
    # base-relative): tools/decoder_check.py measured 9 nominal units RMS (22 on stairs_down) vs 0.2-0.5 for every other group, so with the
    # +-10 clip it dominates the decoder loss. 0 = do not fit it (foot height relative to the base stays in `feet_rel`).
    feet_z_weight: float = 1.0
    jepa_coef: float = 1.0        # weight of the latent-prediction (JEPA) loss; 0 = latent trained only by the state / reward / contact heads (+ VICReg)
    hard_frac: float = 0.0         # fraction of each world-model batch drawn from windows that contain or lead up to a fall
    bank_frac: float = 0.0         # fraction of each world-model batch drawn from the persistent per-terrain failure bank (0 = off)
    bank_per_type: int = 2048      # failure windows kept per terrain type (reservoir sampled over the whole run)
    # reset_every > 0: every this many iterations, shrink-and-perturb the world model (wm <- reset_alpha * wm +
    # (1 - reset_alpha) * fresh init, fresh optimiser state): restores plasticity (Qiao et al. 2024 reset the world model).
    reset_every: int = 0
    # intent_coef > 0 (INTACT's local intent, arXiv 2607.26056): a Gaussian action head p(a_s | z_s, m, z_s*m, a_{s-1}) with
    # m = z_{s+1} - z_s (both from the online encoder, gradients into it) is trained by NLL on replay transitions; it shapes
    # the latent toward what distinguishes actions. Training-only (the actor is unchanged).
    intent_coef: float = 0.0
    intent_hidden: int = 1024
    # intent_block B: the head predicts the block of B actions a_s..a_{s+B-1} from m = z_{s+B} - z_s (INTACT uses blocks of
    # 5). B = 1 is nearly trivial here: z_{s+1} encodes a_s through the last-action field of the observation.
    intent_block: int = 4
    reset_alpha: float = 0.8
    hard_lookahead: int = 16       # a window counts as hard if a fall happens within window length + this many steps
    done_weight: float = 0.0      # extra weight (x1+done_weight) on world-model windows that end in a fall (not a time limit)
    lr: float = 3e-4
    batch: int = 512
    grad_clip: float = 1.0
    cnn_channels: int = 32         # heightmap CNN width (first conv; second is 2x)
    # Ensemble of one-step latent predictors, trained on the model's own open-loop latents (stop-gradient) with a
    # bootstrap mask. Their disagreement is the model-uncertainty estimate used by ac.unc_coef. 0 = off.
    ens: int = 0
    ens_coef: float = 1.0
    # foot_feat = n > 0: the dynamics also get an n x n patch of terrain heights (relative to the foot, `foot_res` m
    # apart, heading-aligned) around each of the 4 feet (TGI's terrain features `h`). Needs the decoded foot positions.
    foot_feat: int = 0
    foot_res: float = 0.05


@dataclass
class ACCfg:
    hidden: int = 512
    depth: int = 3
    horizon: int = 32              # imagination horizon (SuperMimic uses 32)
    gamma: float = 0.99
    lam: float = 0.95
    ent_coef: float = 3e-4
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch: int = 1024              # imagined start states per update
    critic_ema: float = 0.98
    min_std: float = 0.05
    max_std: float = 1.0
    # > 0: constant action noise std instead of a learned one (SuperMimic uses 0.1). Set ent_coef=0 with it.
    fixed_std: float = 0.0
    # Stabilisers used by SuperMimic / TGI. ema > 0: the deployed (evaluated) actor is an exponential moving
    # average of the trained one with this decay (0.995 in the papers); data collection uses the raw actor.
    # grad_clip_value > 0: element-wise gradient clip after the global-norm clip (0.1 in SuperMimic).
    ema: float = 0.0
    grad_clip_value: float = 0.0
    # Model-exploitation controls: unc_coef x (ensemble std of the predicted next latent) is subtracted from every
    # imagined reward (RWM-U); latent_noise adds Gaussian noise of that std to every imagined latent (smoothness).
    # imag_std > 0: action noise std used in imagination only (TGI uses 0.2 there and 0.1 for collection; SuperMimic none).
    # cot_clip = kappa > 0: per-sample clip of the action cotangent to kappa x the batch median norm inside the backward
    # pass (NablaMimic kappa 3; TrustMimic caps per-rollout gradients at 10x the median).
    imag_std: float = 0.0
    cot_clip: float = 0.0
    # cut_eta > 0 (needs wm.foot_feat >= 3): TGI's touchdown gradient cut. At a foot touchdown where more than cut_eta of
    # the 3 x 3 patch under the foot deviates from the centre by more than cut_eps m, the imagined state is detached.
    cut_eta: float = 0.0
    cut_eps: float = 0.03
    # tile_term: include the env's tile-exit termination/penalty in the imagined reward (the tile centre is recovered
    # from the start position: tiles sit on an 8 m grid). Off = the original imagination, which ignores tile exits.
    tile_term: bool = False
    # state_input (agent=jepa, 12-d actions): the actor and critic read the exact-state vector [normalised physical state,
    # previous action, foot contacts] (as agent=mimic does) instead of the latent; in imagination it is the decoded state.
    # Used to separate 'latent world model' from 'latent as policy input' (mimic -> JEPA ladder).
    state_input: bool = False
    # decoded_input (agent=jepa, 12-d actions): the actor and critic read [latent, DECODED physical state, previous action,
    # foot contacts, goal features, heightmap]: an explicit physical readout of the model's own latent (no privileged state at
    # deployment, no real/imagined input mismatch). Exclusive with state_input.
    decoded_input: bool = False
    # decoded_only (needs state_input): the REAL-env policy input (acting, start-state values, real-data TD) is the state DECODED
    # from the encoder, decode(encode(obs)), instead of the exact state; imagination is unchanged (it already reads the decoded
    # state). Same information as the latent control, and no real/imagined input mismatch. Read at trace time, so it can also
    # be switched on when evaluating a state_input checkpoint (`jpw.eval --set ac.decoded_only=true`).
    decoded_only: bool = False
    # mask_feet_z (with state_input): zero the `feet_z` dims (absolute world foot height) of the actor / critic state input, real and imagined.
    mask_feet_z: bool = False
    # fine_hm: append a finer terrain patch around the robot to the actor / critic extras ONLY (the world model keeps the
    # 12 x 8 map): 19 x 9 points at 5 cm (= the terrain grid's resolution), x -0.30..+0.60 m, y -0.20..+0.20 m in the
    # heading frame, relative to the base like the coarse map. Real steps read it at the true pose (aux), imagination
    # at the integrated pose, so the actor sees the same quantity in both; it is noise-free (the coarse map has hmap_noise).
    fine_hm: bool = False
    # anchor_coef > 0 (PODS only): trust region toward a SLOW copy of the actor (EMA rate anchor_ema): the PODS regression
    # adds anchor_coef * |tanh(mean) - tanh(mean_anchor)|^2 on the same imagined states. Targets the late collapse, where the
    # policy drifts first (tools/collapse_check.py).
    anchor_coef: float = 0.0
    anchor_ema: float = 0.9999
    # the anchor equals the actor (no pull) until this iteration, then lags it at anchor_ema: a slow anchor from the start
    # would pin the actor near its random initialisation.
    anchor_start: int = 3000
    # risk_penalty > 0 (needs wm.risk_loss_coef > 0): imagined reward -= risk_penalty * P(fall within k | z, a) (gradient flows)
    risk_penalty: float = 0.0
    # edge_penalty > 0 (needs wm.foot_feat >= 3): imagination-only shaping, reward -= edge_penalty * sum_feet P(contact) *
    # (share of the 3x3 patch under the foot deviating from the centre by more than cut_eps): feet placed on or near step edges
    edge_penalty: float = 0.0
    # start_prio > 1: prioritised imagination start states ("Trust What Repeats" idea, adapted): draw start_prio x ac.batch replay
    # states, score each by -critic value (low value = near failure, where the model is least reliable) and keep ac.batch of them by
    # Gumbel top-k sampling from softmax(-z-scored value / start_prio_temp). 0 / 1 = uniform replay states (default).
    start_prio: int = 0
    start_prio_temp: float = 1.0
    # Faithful "Trust What Repeats" (2611.27648) pieces, off by default:
    # start_draw > 1: take start_draw x ac.batch candidate start states, rank them by critic value into start_q quantiles, keep a
    # running table (decay start_tab_decay) of the mean per-rollout gradient norm per quantile, draw ac.batch starts at a rate
    # proportional to the table (limited to [1/start_rate_max, start_rate_max] of the median entry) and weight every rollout by
    # 1/q (actor gradient before the cap, and the critic loss) so the expected gradient is unchanged.
    start_draw: int = 0
    start_q: int = 32
    start_tab_decay: float = 0.995
    start_rate_max: float = 30.0
    # rollout_cap > 0: cap each ROLLOUT's whole action gradient (all steps, all dims) at rollout_cap x the batch median norm
    # (w_b = min(1, k med / G_b)); use with ac.cot_clip=0 (the paper does not use the per-step clip).
    rollout_cap: float = 0.0
    unc_coef: float = 0.0
    latent_noise: float = 0.0
    beta2: float = 0.999           # Adam beta2 of the actor (0.95 in SuperMimic)
    grad_clip: float = 1.0
    # agent=mimic (jpw.mimic): the actor is updated by regressing onto action targets a - pods_eta * g / rms(g) (g = the
    # clipped analytic action gradient of the windowed return), in `pods_steps` minibatch steps per update.
    pods_eta: float = 0.1
    pods_steps: int = 4
    pods: bool = False   # agent=jepa: use the same bounded PODS actor update (needs pods_eta / pods_steps)
    # TD-MPC2-style closed-loop MPPI planning (agent=jepa). plan_samples > 0: the executed action (collection AND eval) is
    # the actor's prior action plus an MPPI-optimised perturbation: plan_samples candidate perturbation sequences of
    # length plan_horizon per env (sample 0 = the pure prior), scored by the model's imagined return (analytic reward -
    # unc penalty, bootstrapped by the critic), refit to the top plan_elites for plan_iters rounds. plan_std is the initial
    # (and maximum) perturbation std, plan_temp the elite-weight sharpness (scores are divided by max(1, ret_scale)).
    # critic_ens > 1: an ensemble of that many critics; every bootstrapped value (imagined lambda-returns, n-step real TD,
    # the planner) uses the MIN over members (TD-MPC2 / RAVL-style pessimism against value overestimation at the truncated
    # end of a rollout), each member regresses onto the same target.
    critic_ens: int = 1
    # learned_cont: the imagined continue probability is the analytic one times the learned fall head P(continue | z, a)
    # (trained with wm.cont_fall_weight upweighting the rare fall class), so the model's own fall belief also ends rollouts.
    learned_cont: bool = False
    plan_samples: int = 0
    plan_horizon: int = 4
    plan_iters: int = 2
    plan_elites: int = 8
    plan_std: float = 0.3
    plan_temp: float = 5.0
    # real_td_coef > 0 (needs pods): the critic is ALSO regressed onto n-step returns of the REAL replay rewards bootstrapped
    # from the target critic (TD-MPC2's value learning from real transitions), so its values are anchored to the sim and
    # not only to model-imagined returns. real_td_n is the n of the n-step return.
    real_td_coef: float = 0.0
    real_td_n: int = 8


@dataclass
class TrainCfg:
    seed: int = 0
    agent: str = "jepa"            # jepa (JEPA latent world model) | mimic (plain-state model + NablaMimic / PODS actor update)
    # Cosine learning-rate decay to 0.1x over this many iterations for the world model, actor and critic
    # (TGI: 100k). 0 = constant learning rate.
    lr_decay_iters: int = 0
    # Optimiser of the world model, actor and critic: adam | muon (Newton-Schulz orthogonalised momentum on 2-D weight
    # matrices, rescaled to Adam's update RMS so the same learning rates apply; TGI trains with Muon). See agent.make_opt.
    optim: str = "adam"
    # Decoupled weight decay on weight matrices (all three networks); counters parameter-norm growth (Lyle et al. 2024).
    weight_decay: float = 0.0
    # GPUs for data parallelism (see jpw.parallel). 1 = single device, 0 = all visible devices.
    # Batch sizes (wm.batch, ac.batch) and env.num_envs are global and must divide evenly.
    num_devices: int = 1
    iters: int = 20000
    collect_steps: int = 24        # env steps per env per iteration
    wm_updates: int = 8            # world-model gradient steps per iteration
    ac_updates: int = 8            # actor-critic gradient steps per iteration
    replay_capacity: int = 2000    # time steps kept per env
    warmup_iters: int = 10         # collect-only iterations before updates start
    log_every: int = 10
    ckpt_every: int = 1000
    ckpt_overwrite: bool = False  # periodic saves go to one ckpt_latest.pkl (overwritten) instead of ckpt_XXXXXXX.pkl
    # eval_every > 0: every that many iterations play eval_episodes real episodes (uniform over tiles, deterministic
    # EMA actor, no randomisation) and keep the best checkpoint as ckpt_best.pkl. Single device only.
    eval_every: int = 0
    eval_episodes: int = 256
    resume: str = ""               # checkpoint to continue from (full train state)
    out_dir: str = "runs"
    wandb_project: str = "jepa-parkour-wm"
    wandb_entity: str = ""
    wandb_mode: str = "online"     # online | offline | disabled
    wandb_group: str = ""
    wandb_tags: str = ""           # comma-separated


@dataclass
class Config:
    env: EnvCfg = field(default_factory=EnvCfg)
    wm: WMCfg = field(default_factory=WMCfg)
    ac: ACCfg = field(default_factory=ACCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Rebuild from `to_dict`; keys that no longer exist (checkpoints of earlier versions) are ignored."""
        out = {}
        for f in fields(cls):
            sect = getattr(cls(), f.name)
            known = {x.name for x in fields(sect)}
            out[f.name] = type(sect)(**{k: v for k, v in d.get(f.name, {}).items() if k in known})
        return cls(**out)


PRESETS: dict[str, list[str]] = {
    # The big run: Go1 goal reaching on the TGI terrain grid (11 terrain types x 10 levels, 8 m tiles) with the
    # terrain-grounded imagination agent and the success-guided curriculum. Scale env.num_envs / wm.batch / ac.batch
    # with the GPU count (train.num_devices) as in README.md.
    # pit_scale=0.2: shallow pits made the gap tiles learnable (deep pits -> 0% success). stones_share=0.05: the
    # stepping stones stayed at ~0% success, so the default 25% share only wasted episodes.
    "tiles": [
        "env.name=Go1Tiles", "env.episode_length=400", "env.num_envs=1024",
        "env.pit_scale=0.2", "env.stones_share=0.05",
        "ac.fixed_std=0.1", "ac.ent_coef=0.0", "ac.ema=0.995", "ac.grad_clip_value=0.1", "ac.beta2=0.95",
        "env.domain_randomization=true", "env.hmap_noise=0.01",
        "train.collect_steps=2", "train.warmup_iters=64", "train.wm_updates=8", "train.ac_updates=8",
    ],
    # Short check that the whole loop runs on real MJX envs (about a minute on one GPU).
    "tiles_smoke": [
        "env.name=Go1Tiles", "env.episode_length=400", "env.num_envs=256",
        "ac.fixed_std=0.1", "ac.ent_coef=0.0", "ac.ema=0.995",
        "train.collect_steps=2", "train.warmup_iters=20", "train.iters=60", "train.log_every=5",
        "train.ckpt_every=30", "train.replay_capacity=200",
    ],
}


def _coerce(cur, raw: str):
    try:
        val = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        val = raw
    if isinstance(cur, bool):
        return val if isinstance(val, bool) else str(val).lower() in ("1", "true", "yes", "on")
    if isinstance(cur, float) and isinstance(val, int):
        return float(val)
    if isinstance(cur, str):
        return str(val)
    return val


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        obj = cfg
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise KeyError(f"Unknown config key: {key}")
        setattr(obj, parts[-1], _coerce(getattr(obj, parts[-1]), raw))
    return cfg


def build_config(preset: str | None, overrides: list[str]) -> Config:
    cfg = Config()
    if preset:
        if preset not in PRESETS:
            raise KeyError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        apply_overrides(cfg, PRESETS[preset])
    return apply_overrides(cfg, overrides)
