"""JEPA world-model learning and terrain-grounded actor-critic learning in imagination."""
from __future__ import annotations

from typing import Any

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from jpw import go1_state, replay
from jpw import goal_task as gt
from jpw import terrain_grid as tg
from jpw.config import Config
from jpw.models import Actor, Critic, CriticEns, WorldModel, sample_tanh, symlog
from jpw.spec import Spec

sg = jax.lax.stop_gradient
LAST_ACT_PRIV = slice(81, 93)  # noise-free copy of the last action in the privileged observation
_FZ_I = go1_state.NAMES.index("feet_z")
FEET_Z = slice(int(go1_state.OFFS[_FZ_I]), int(go1_state.OFFS[_FZ_I + 1]))  # absolute world foot heights in the physical state


@struct.dataclass
class TrainState:
    wm: Any
    wm_target: Any
    actor: Any
    actor_ema: Any
    critic: Any
    critic_target: Any
    wm_opt: Any
    actor_opt: Any
    critic_opt: Any
    ret_scale: jax.Array
    start_tab: jax.Array  # [start_q] running mean gradient norm per critic-value quantile of the start state (start_draw)
    actor_anchor: Any = None  # slow EMA of the actor (ac.anchor_coef trust region)


def _collapse_stats(z: jax.Array) -> dict:
    """SADL's collapse measures on a batch of encoder outputs z[n, d]: the share of energy in sample variation
    f = tr(Cov) / (|z|_F^2 / n) (SADL: ~1e-4 at init for a collapsed ViT encoder) and the effective rank of Cov."""
    z = z.reshape(-1, z.shape[-1]).astype(jnp.float32)
    zc = z - z.mean(0)
    cov = zc.T @ zc / z.shape[0]
    ev = jnp.clip(jnp.linalg.eigvalsh(cov), 0.0)
    p = ev / (jnp.sum(ev) + 1e-12)
    return {"wm/var_share": jnp.trace(cov) / (jnp.sum(z * z) / z.shape[0] + 1e-12),
            "wm/erank": jnp.exp(-jnp.sum(p * jnp.log(p + 1e-12)))}


def _vicreg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Variance and covariance terms on a batch of latents z[n, d]."""
    z = z.reshape(-1, z.shape[-1])
    n, d = z.shape
    std = jnp.sqrt(jnp.var(z, axis=0) + 1e-4)
    var_loss = jnp.mean(jax.nn.relu(1.0 - std))
    zc = z - z.mean(0)
    cov = (zc.T @ zc) / (n - 1)
    off = cov - jnp.diag(jnp.diag(cov))
    cov_loss = jnp.sum(off**2) / d
    return var_loss, cov_loss


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def clip_cot(x, kappa):
    """Identity forward; backward, each sample's cotangent (last axis = vector) is clipped to kappa x the batch median
    norm (NablaMimic's per-sample clip), so a few samples with exploding gradients cannot dominate the actor update."""
    return x


def _clip_cot_fwd(x, kappa):
    return x, None


def _clip_cot_bwd(kappa, _, g):
    n = jnp.sqrt(jnp.sum(g * g, -1) + 1e-20)
    med = jnp.median(n)
    scale = jnp.where(med > 1e-12, jnp.minimum(1.0, kappa * med / n), 1.0)
    return (g * scale[..., None],)


clip_cot.defvjp(_clip_cot_fwd, _clip_cot_bwd)


def lambda_returns(rew, cont, values, gamma, lam):
    """rew, cont: [H, B]; values: [H+1, B] -> returns [H, B]."""

    def body(nxt, xs):
        r, c, v_next = xs
        ret = r + gamma * c * ((1.0 - lam) * v_next + lam * nxt)
        return ret, ret

    _, rets = jax.lax.scan(body, values[-1], (rew, cont, values[1:]), reverse=True)
    return rets


def _newton_schulz(g, steps: int = 5, eps: float = 1e-7):
    """Approximate orthogonalisation U V^T of a 2-D matrix (Muon's quintic Newton-Schulz iteration, Jordan 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (jnp.linalg.norm(g) + eps)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return x.T if tr else x


def scale_by_muon_adam(b2: float = 0.999, beta: float = 0.95) -> optax.GradientTransformation:
    """Muon (Nesterov momentum, Newton-Schulz orthogonalised) on 2-D leaves, rescaled to Adam's update RMS
    (Moonlight: 0.2 * sqrt(max(fan_in, fan_out))) so Adam learning rates carry over; Adam on every other leaf.
    Self-contained (optax's contrib Muon changed its masking between 0.2.5 and 0.2.9)."""
    adam = optax.scale_by_adam(b2=b2)

    def init(params):
        return (jax.tree_util.tree_map(jnp.zeros_like, params), adam.init(params))

    def update(updates, state, params=None):
        mu, ast = state
        mu = jax.tree_util.tree_map(lambda m, g: beta * m + g, mu, updates)
        au, ast = adam.update(updates, ast, params)

        def leaf(g, m, a_):
            if g.ndim != 2:
                return a_
            return _newton_schulz(g + beta * m) * (0.2 * np.sqrt(max(g.shape)))

        return jax.tree_util.tree_map(leaf, updates, mu, au), (mu, ast)

    return optax.GradientTransformation(init, update)


def make_opt(t, lr, b2: float = 0.999):
    """train.optim / train.weight_decay. adam + no decay is exactly optax.adam (old checkpoints resume unchanged).
    muon: see scale_by_muon_adam. weight_decay: decoupled, weight matrices only."""
    wd = t.weight_decay
    if t.optim == "adam" and wd == 0:
        return optax.adam(lr, b2=b2)
    mat = lambda p: jax.tree_util.tree_map(lambda x: x.ndim == 2, p)
    decay = [optax.add_decayed_weights(wd, mask=mat)] if wd > 0 else []
    if t.optim == "adam":
        return optax.chain(optax.scale_by_adam(b2=b2), *decay, optax.scale_by_learning_rate(lr))
    if t.optim != "muon":
        raise ValueError(f"train.optim must be adam or muon, got {t.optim!r}")
    return optax.chain(scale_by_muon_adam(b2=b2), *decay, optax.scale_by_learning_rate(lr))


class Agent:
    """World model + actor + critic for the Go1Tiles goal task.

    The actor and critic act on [latent, goal features, heightmap]. In imagination the pose is integrated from the
    decoded velocities and the goal features and heightmap are recomputed at it (`self.hm_fn`), the dynamics are
    conditioned on that heightmap, and decoded states are scored by the AME2 goal reward (`self.task`). The trainer
    sets `task` and `hm_fn` from the env (`jpw.train`).
    """

    def __init__(self, cfg: Config, spec: Spec):
        self.cfg, self.spec = cfg, spec
        # Data parallelism: set by jpw.parallel when update runs inside shard_map. Batch sizes in the config
        # are global; each device uses batch // ndev and gradients are averaged over `axis`.
        self.axis: str | None = None
        self.ndev = 1
        w, a = cfg.wm, cfg.ac
        go1_state.check_layout(spec.obs_dim, spec.aux_dim)
        if spec.contact_dim <= 0:
            raise ValueError("the agent needs the per-foot contact flags (state.info['contact'])")
        self._sd, self._nom = jnp.asarray(go1_state.SD), jnp.asarray(go1_state.NOM)
        self.wm = WorldModel(
            w.latent_dim, w.hidden, w.depth, cnn_channels=w.cnn_channels, contact_dim=spec.contact_dim,
            phys_dim=go1_state.PHYS_DIM, tf_dim=int(np.prod(spec.hmap_shape)) + 4 * w.foot_feat**2, ens_size=w.ens,
            risk=w.risk_loss_coef > 0, pred_hidden=w.pred_hidden, pred_depth=w.pred_depth,
            intent_dim=spec.act_dim * w.intent_block if w.intent_coef > 0 else 0, intent_hidden=w.intent_hidden,
        )
        if a.anchor_coef > 0 and not a.pods:
            raise ValueError("ac.anchor_coef needs ac.pods (it is a term of the PODS regression)")
        self.fine_dim = len(tg.FINE_X) * len(tg.FINE_Y) if cfg.ac.fine_hm else 0
        self.ext_dim = gt.GOAL_FEAT_DIM + int(np.prod(spec.hmap_shape)) + self.fine_dim
        if cfg.ac.fine_hm and (spec.act_dim != 12 or cfg.ac.plan_samples > 0):
            raise ValueError("ac.fine_hm needs 12-d actions and no planner")
        self.fine_fn = None  # (pos, yaw) -> the policy-only fine terrain patch (ac.fine_hm), set by `bind`
        self.state_input = cfg.ac.state_input
        if self.state_input and (spec.act_dim != 12 or cfg.ac.plan_samples > 0):
            raise ValueError("ac.state_input needs 12-d actions and no planner")
        self.decoded_input = cfg.ac.decoded_input
        if self.decoded_input and (self.state_input or spec.act_dim != 12 or cfg.ac.plan_samples > 0):
            raise ValueError("ac.decoded_input needs 12-d actions, no planner and not ac.state_input")
        if cfg.ac.decoded_only and not self.state_input:
            raise ValueError("ac.decoded_only needs ac.state_input (it replaces the exact-state input by the decoded one)")
        if a.risk_penalty > 0 and w.risk_loss_coef <= 0:
            raise ValueError("ac.risk_penalty needs wm.risk_loss_coef > 0 (the risk head)")
        if a.edge_penalty > 0 and w.foot_feat < 3:
            raise ValueError("ac.edge_penalty needs wm.foot_feat >= 3 (it reads the 3 x 3 patch under each foot)")
        phys_in = go1_state.PHYS_DIM + 12 + spec.contact_dim  # decoded state, previous action, contacts
        self.pol_dim = phys_in if self.state_input else (w.latent_dim + phys_in if self.decoded_input else w.latent_dim)  # actor / critic state input
        self.hm_fn = None  # (pos, yaw) -> heightmap, set by the trainer
        self.task = None   # jpw.goal_task.GoalReward, set by `bind`
        self.foot_fn = None  # (feet_xy, feet_z, yaw) -> foot terrain patches, set by `bind` when wm.foot_feat > 0
        if a.cut_eta > 0 and w.foot_feat < 3:
            raise ValueError("ac.cut_eta needs wm.foot_feat >= 3 (the support test reads a 3 x 3 patch under each foot)")
        self.actor = Actor(spec.act_dim, a.hidden, a.depth, a.min_std, a.max_std, a.fixed_std)
        self.critic = CriticEns(a.hidden, a.depth, a.critic_ens) if a.critic_ens > 1 else Critic(a.hidden, a.depth)
        t = cfg.train

        def lr(base, updates_per_iter):  # cosine decay to 0.1x over t.lr_decay_iters iterations
            if t.lr_decay_iters <= 0:
                return base
            return optax.cosine_decay_schedule(base, t.lr_decay_iters * max(updates_per_iter, 1), alpha=0.1)

        actor_clip = [optax.clip_by_global_norm(a.grad_clip)]
        if a.grad_clip_value > 0:
            actor_clip.append(optax.clip(a.grad_clip_value))
        self.wm_tx = optax.chain(optax.clip_by_global_norm(w.grad_clip), make_opt(t, lr(w.lr, t.wm_updates)))
        self.actor_tx = optax.chain(*actor_clip, make_opt(t, lr(a.actor_lr, t.ac_updates), b2=a.beta2))
        self.critic_tx = optax.chain(optax.clip_by_global_norm(a.grad_clip),
                                     make_opt(t, lr(a.critic_lr, t.ac_updates)))

    # ------------------------------------------------------------------ init
    def _wm_init(self, key):
        s = self.spec
        return self.wm.init(key, jnp.zeros((1, s.obs_dim)), jnp.zeros((1, s.act_dim)), jnp.zeros((1, *s.hmap_shape)))

    def shrink_perturb_wm(self, ts: TrainState, key: jax.Array, alpha: float) -> TrainState:
        """World-model shrink-and-perturb (Ash & Adams 2020; the world-model reset of Qiao et al. 2024, softened):
        wm <- alpha * wm + (1 - alpha) * fresh init, and a fresh optimiser state. The EMA target encoder is left alone
        (it follows over its own time scale); the policy input of the decoded-state arms keeps its meaning because the
        decoder keeps being trained onto the same physical quantities."""
        fresh = self._wm_init(key)
        wm = jax.tree_util.tree_map(lambda p, f: alpha * p + (1.0 - alpha) * f, ts.wm, fresh)
        return ts.replace(wm=wm, wm_opt=self.wm_tx.init(wm))

    def init(self, key: jax.Array) -> TrainState:
        k1, k2, k3 = jax.random.split(key, 3)
        z = jnp.zeros((1, self.pol_dim + self.ext_dim))
        wm = self._wm_init(k1)
        actor = self.actor.init(k2, z)
        critic = self.critic.init(k3, z)
        copy = lambda tree: jax.tree_util.tree_map(jnp.copy, tree)  # targets must not alias (donation)
        return TrainState(
            wm=wm, wm_target=copy(wm), actor=actor, actor_ema=copy(actor), critic=critic,
            critic_target=copy(critic),
            wm_opt=self.wm_tx.init(wm), actor_opt=self.actor_tx.init(actor),
            critic_opt=self.critic_tx.init(critic), ret_scale=jnp.ones(()), actor_anchor=copy(actor),
            start_tab=jnp.ones((self.cfg.ac.start_q,)),
        )

    def value(self, params, z):
        """Bootstrap value: the critic, or the min over the critic ensemble's members."""
        v = self.critic.apply(params, z)
        return jnp.min(v, 0) if self.cfg.ac.critic_ens > 1 else v

    def real_pol_base(self, wm_params, obs, hmap, aux):
        """Actor / critic state input (without the goal / heightmap extras) for REAL observations: the exact state
        (state_input), the state decoded from the encoder (state_input + decoded_only), latent + decoded state
        (decoded_input) or the latent."""
        if self.state_input and not self.cfg.ac.decoded_only:
            return self.pol_state(obs, aux)
        if self.cfg.ac.decoded_only and not self.state_input:
            raise ValueError("ac.decoded_only needs ac.state_input (it replaces the exact-state input by the decoded one)")
        z = self.encode(wm_params, obs, hmap)
        if self.state_input or self.decoded_input:
            return self.pol_input(wm_params, z, obs[..., LAST_ACT_PRIV], obs[..., go1_state.CONTACT])
        return z

    def _start_value(self, ts, obs, hmap, aux):
        """Critic value of real replay states (the policy-input path of `act`), used to prioritise imagination starts."""
        base = self.real_pol_base(ts.wm, obs, hmap, aux)
        return self.value(ts.critic, jnp.concatenate([base, self.ext_features(obs, hmap, aux)], -1))

    def _pmean(self, x):
        return jax.lax.pmean(x, self.axis) if self.axis else x

    def _local(self, batch: int) -> int:
        if batch % self.ndev:
            raise ValueError(f"batch size {batch} must be divisible by the number of devices {self.ndev}")
        return batch // self.ndev

    def bind(self, env):
        """Take the goal reward, heightmap lookup and foot-patch lookup from the unwrapped env."""
        self.task, self.hm_fn = env._goal_reward, env._hm_pose_fn
        if self.cfg.ac.fine_hm:
            self.fine_fn = env._field.heightmap_pose_fn(tg.FINE_X, tg.FINE_Y)
        if self.cfg.wm.foot_feat:
            self.foot_fn = env._field.foot_patch_fn(self.cfg.wm.foot_feat, self.cfg.wm.foot_res)

    # -------------------------------------------------------- model helpers
    def _foot_patches(self, pos, yaw, feet_rel, feet_z):
        """Heading-frame foot offsets (decoded) at the base pose -> [..., 4, n, n] terrain patches around the feet."""
        rel = feet_rel.reshape(*feet_rel.shape[:-1], 4, 3)
        c, s = jnp.cos(yaw)[..., None], jnp.sin(yaw)[..., None]
        fx = pos[..., 0, None] + c * rel[..., 0] - s * rel[..., 1]
        fy = pos[..., 1, None] + s * rel[..., 0] + c * rel[..., 1]
        return self.foot_fn(jnp.stack([fx, fy], -1), feet_z, yaw)

    def _tf_seq(self, batch, k):
        """The dynamics' terrain input for the first k steps of a replay batch: flat heightmap (+ exact foot patches)."""
        tf = batch["hmap"][:, :k].reshape(batch["hmap"].shape[0], k, -1)
        if not self.cfg.wm.foot_feat:
            return tf
        aux = batch["aux"][:, :k]
        feet = aux[..., go1_state.AUX_FEET].reshape(*aux.shape[:-1], 4, 3)
        patch = self.foot_fn(feet[..., :2], feet[..., 2], go1_state.yaw_from_quat(aux[..., 3:7]))
        return jnp.concatenate([tf, patch.reshape(*patch.shape[:2], -1)], -1)
    def encode(self, wm_params, obs, hmap):
        return self.wm.apply(wm_params, obs, hmap, method=WorldModel.encode)

    def decode_phys(self, wm_params, z):
        """Latent -> exact physical state in raw units (see go1_state.GROUPS)."""
        return self.wm.apply(wm_params, z, method=WorldModel.decode) * self._sd

    def ext_features(self, obs, hmap, aux=None):
        """Goal features (in the observation) + flattened heightmap (+ the fine patch at the true pose when ac.fine_hm):
        the actor / critic extras of REAL states."""
        e = [obs[..., go1_state.GOAL], hmap.reshape(*hmap.shape[:-2], -1)]
        if self.cfg.ac.fine_hm:
            if aux is None:
                raise ValueError("ac.fine_hm needs aux (the base pose) when acting")
            e.append(self._fine(aux[..., :3], gt.yaw_from_quat(aux[..., 3:7])))
        return jnp.concatenate(e, -1)

    def _fine(self, pos, yaw):
        f = self.fine_fn(pos, yaw)
        return f.reshape(*f.shape[:-2], -1)

    def pol_state(self, obs, aux):
        """Exact-state actor input (ac.state_input): [normalised physical state, previous action, foot contacts]."""
        p = self._mask_fz(go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux) / self._sd)
        return jnp.concatenate([p, obs[..., LAST_ACT_PRIV], obs[..., go1_state.CONTACT]], -1)

    def _mask_fz(self, phys):
        """ac.mask_feet_z: zero the absolute foot heights of a (normalised) physical-state vector used as policy input."""
        return phys.at[..., FEET_Z].set(0.0) if self.cfg.ac.mask_feet_z else phys

    def plan(self, ts: TrainState, obs, hmap, aux, key, deterministic=False, ema=False):
        """TD-MPC2-style MPPI around the actor's prior (see ACCfg.plan_*). Each env's candidate perturbation sequences
        [N, H, A] are scored by the imagined return (`_rollout`: analytic reward - unc penalty, critic bootstrap) and refit
        to the top elites for `plan_iters` rounds; the executed action is clip(prior_a0 + perturbation_0). Eval / deterministic
        uses the elite-weighted mean, collection adds the final std of noise (as TD-MPC2 does)."""
        c = self.cfg.ac
        n, N, H, A = obs.shape[0], c.plan_samples, c.plan_horizon, self.spec.act_dim
        E = min(c.plan_elites, N)
        key = jax.random.PRNGKey(0) if key is None else key
        k_roll, k_it, k_fin = jax.random.split(key, 3)
        actor_p = ts.actor_ema if ema else ts.actor
        z0 = self.encode(ts.wm, obs, hmap)
        zin0 = jnp.concatenate([z0, self.ext_features(obs, hmap, aux)], -1)
        prior = jnp.tanh(self.actor.apply(actor_p, zin0)[0])                       # [n, A]
        rep = lambda x: jnp.repeat(x, N, axis=0)                                   # env-major [n * N, ...]
        z0t, obst, auxt = rep(z0), rep(obs), rep(aux)
        keys = jax.random.split(k_roll, H)
        scale = jnp.maximum(1.0, ts.ret_scale)

        def score(delta):                                                          # [n, N, H, A] -> [n, N]
            d = delta.reshape(n * N, H, A).transpose(1, 0, 2)
            zs, z_last, rs, cs, *_ = self._rollout(ts, actor_p, z0t, obst, auxt, keys, delta=d,
                                                   std_override=1e-3, clip_act=True)
            values = self.value(ts.critic_target, jnp.concatenate([zs, z_last[None]], 0))
            return lambda_returns(rs, cs, values, c.gamma, c.lam)[0].reshape(n, N)

        mean, std = jnp.zeros((n, H, A)), jnp.full((n, H, A), c.plan_std)
        for k in jax.random.split(k_it, c.plan_iters):
            eps = jax.random.normal(k, (n, N, H, A))
            delta = jnp.clip(mean[:, None] + std[:, None] * eps, -2.0, 2.0).at[:, 0].set(0.0)   # sample 0 = the prior
            sc = score(delta)
            top, idx = jax.lax.top_k(sc, E)                                        # [n, E]
            el = jnp.take_along_axis(delta, idx[:, :, None, None], axis=1)         # [n, E, H, A]
            w = jax.nn.softmax(c.plan_temp * (top - top[:, :1]) / scale, axis=1)[:, :, None, None]
            mean = jnp.sum(w * el, 1)
            std = jnp.clip(jnp.sqrt(jnp.sum(w * (el - mean[:, None]) ** 2, 1)), 0.05, c.plan_std)
        d0 = mean[:, 0]
        if not deterministic:
            d0 = d0 + std[:, 0] * jax.random.normal(k_fin, d0.shape)
        return jnp.clip(prior + d0, -1.0, 1.0)

    def pol_input(self, wm_params, z, a_prev, pc):
        """Actor / critic state input from a latent z (state_input: decoded state only; decoded_input: latent + decoded state;
        both with the previous action and foot contacts). Plain latent otherwise."""
        if not (self.state_input or self.decoded_input):
            return z
        phys = self._mask_fz(self.wm.apply(wm_params, z, method=WorldModel.decode))
        parts = [phys, a_prev, pc]
        return jnp.concatenate(([z] if self.decoded_input else []) + parts, -1)

    def act(self, ts: TrainState, obs, key, hmap, deterministic=False, ema=False, aux=None):
        if self.cfg.ac.plan_samples > 0 and aux is not None and self.task is not None:
            return self.plan(ts, obs, hmap, aux, key, deterministic, ema)
        base = self.real_pol_base(ts.wm, obs, hmap, aux)
        z = jnp.concatenate([base, self.ext_features(obs, hmap, aux)], -1)
        mean, std = self.actor.apply(ts.actor_ema if ema else ts.actor, z)
        if deterministic:
            return jnp.tanh(mean)
        a, _ = sample_tanh(mean, std, key)
        return a

    # ------------------------------------------------------- world model
    def wm_loss(self, wm_params, target_params, batch, key):
        c = self.cfg.wm
        obs, act, hmap = batch["obs"], batch["act"], batch["hmap"]
        done, trunc, rew = batch["done"], batch["trunc"], batch["rew"]
        k = obs.shape[1] - 1  # prediction steps

        z_all = self.encode(wm_params, obs, hmap)  # [B, K+1, D]
        z0 = z_all[:, 0]
        target = sg(self.encode(target_params, obs[:, 1:], hmap[:, 1:]))

        def body(z, xs):
            a, tf = xs
            z_next = self.wm.apply(wm_params, z, a, tf, method=WorldModel.step)
            r = self.wm.apply(wm_params, z, a, method=WorldModel.reward_symlog)
            cl = self.wm.apply(wm_params, z, a, method=WorldModel.cont_logit)
            ct = self.wm.apply(wm_params, z, a, method=WorldModel.contact_logit)
            rk = self.wm.apply(wm_params, z, a, method=WorldModel.risk_logit) if self.wm.risk else jnp.zeros(())
            return z_next, (z_next, r, cl, ct, rk)

        acts = jnp.swapaxes(act[:, :k], 0, 1)
        tfs = jnp.swapaxes(self._tf_seq(batch, k), 0, 1)
        _, (z_pred, r_pred, c_logit, ct_logit, rk_logit) = jax.lax.scan(body, z0, (acts, tfs))
        z_pred = jnp.swapaxes(z_pred, 0, 1)                                     # [B, K, D]
        r_pred, c_logit = r_pred.T, c_logit.T                                   # [B, K]
        ct_logit = jnp.swapaxes(ct_logit, 0, 1)                                 # [B, K, C]

        # Transition k is inside the episode if no done occurred at steps 0..k-1;
        # predicting z_{k+1} additionally requires done_k == 0.
        alive = jnp.cumprod(1.0 - done[:, :k], axis=1)
        head_mask = jnp.concatenate([jnp.ones_like(alive[:, :1]), alive[:, :-1]], axis=1)
        mean = lambda x, m: jnp.sum(m * x) / jnp.maximum(m.sum(), 1.0)

        # windows in which the episode ends by a real termination (fall), not a time limit, get extra weight in the
        # latent-prediction and decoded-state losses (the model is least accurate, and too optimistic, near falls)
        fall = (jnp.max(done[:, :k] * (1.0 - trunc[:, :k]), axis=1) > 0).astype(jnp.float32)[:, None]
        alive_w = alive * (1.0 + c.done_weight * fall)
        err = jnp.mean((z_pred - target) ** 2, axis=-1)                    # [B, K]
        jepa = mean(err, alive_w)
        var_l, cov_l = _vicreg(z0)
        rew_l = mean((r_pred - symlog(rew[:, :k])) ** 2, head_mask)
        cont_target = 1.0 - done[:, :k] * (1.0 - trunc[:, :k])  # truncation is not termination
        cont_w = 1.0 + c.cont_fall_weight * (1.0 - cont_target)
        cont_l = mean(cont_w * optax.sigmoid_binary_cross_entropy(c_logit, cont_target), head_mask)
        contact_l, contact_m = self._contact_loss(ct_logit, batch["contact"][:, :k], head_mask)
        risk_l, risk_m = 0.0, {}
        if self.wm.risk:  # P(a fall in the rest of the window | z, a): the label is 1 from step j on if a fall ends the window at or after j
            rk_t = jax.lax.cummax(done[:, :k] * (1.0 - trunc[:, :k]), axis=1, reverse=True)
            rk_w = 1.0 + c.risk_pos_weight * rk_t
            rk_p = rk_logit.T
            risk_l = mean(rk_w * optax.sigmoid_binary_cross_entropy(rk_p, rk_t), head_mask)
            risk_m = {"wm/risk": risk_l, "wm/risk_pos": mean(rk_t, head_mask), "wm/risk_pred": mean(jax.nn.sigmoid(rk_p), head_mask)}
        phys_l, phys_m = self._phys_loss(wm_params, z_all, z_pred, batch, alive_w)
        intent_l, intent_m = 0.0, {}
        if c.intent_coef > 0:  # INTACT local intent: a_s..a_{s+B-1} from (z_s, z_{s+B} - z_s, a_{s-1}), gradients into the encoder
            bl = c.intent_block
            n = k - bl + 1
            if n < 1:
                raise ValueError("wm.intent_block must be <= wm.pred_horizon")
            zs, zn = z_all[:, :n], z_all[:, bl:bl + n]
            a_prev = obs[:, :n][..., LAST_ACT_PRIV]
            mu, ls = self.wm.apply(wm_params, zs, zn - zs, a_prev, method=WorldModel.intent)
            a_t = jnp.stack([act[:, i:i + n] for i in range(bl)], 2).reshape(*mu.shape)   # [B, n, bl * A]
            nll = jnp.sum(0.5 * ((a_t - mu) * jnp.exp(-ls)) ** 2 + ls, -1)            # [B, n] (constant dropped)
            m_blk = head_mask[:, bl - 1:bl - 1 + n]                                   # all bl steps inside the episode
            intent_l = mean(nll, m_blk)
            mse = mean(jnp.mean((a_t - mu) ** 2, -1), m_blk)
            intent_m = {"wm/intent_nll": intent_l, "wm/intent_r2": 1.0 - mse / (jnp.mean(jnp.var(a_t.reshape(-1, a_t.shape[-1]), 0)) + 1e-8)}

        loss = (c.jepa_coef * jepa + c.var_coef * var_l + c.cov_coef * cov_l + c.reward_coef * rew_l + c.cont_coef * cont_l
                + c.contact_coef * contact_l + c.phys_coef * phys_l + c.risk_loss_coef * risk_l + c.intent_coef * intent_l)
        ens_m = {}
        if c.ens > 0:
            ens_l, ens_m = self._ens_loss(wm_params, z0, z_pred, target, batch, alive, key)
            loss = loss + c.ens_coef * ens_l

        per_step = jnp.sum(alive * err, 0) / jnp.maximum(alive.sum(0), 1.0)
        metrics = {
            "wm/loss": loss, "wm/jepa": jepa, "wm/vicreg_var": var_l, "wm/vicreg_cov": cov_l,
            "wm/reward": rew_l, "wm/cont": cont_l,
            "wm/pred_err_k1": per_step[0], "wm/pred_err_kK": per_step[-1],
            "wm/latent_std": jnp.mean(jnp.std(z0, axis=0)),
            **_collapse_stats(sg(z0)),
            **contact_m, **phys_m, **ens_m, **risk_m, **intent_m,
        }
        return loss, metrics

    def _contact_loss(self, ct_logit, ct, head_mask):
        """Per-foot contact BCE, upweighting touchdown / liftoff events. ct: [B, K, C] flags after each step."""
        c = self.cfg.wm
        prev = jnp.concatenate([ct[:, :1], ct[:, :-1]], axis=1)
        event = jnp.abs(ct - prev)
        w = (1.0 + (c.contact_pos_weight - 1.0) * ct) * (1.0 + c.contact_event_weight * event)
        m = head_mask[..., None]
        bce = optax.sigmoid_binary_cross_entropy(ct_logit, ct)
        denom = jnp.maximum(m.sum() * ct.shape[-1], 1.0)
        hit = ((ct_logit > 0) == (ct > 0.5)).astype(jnp.float32)
        return jnp.sum(m * w * bce) / denom, {
            "wm/contact": jnp.sum(m * w * bce) / denom,
            "wm/contact_acc": jnp.sum(m * hit) / denom,
            "wm/contact_event_acc": jnp.sum(m * event * hit) / jnp.maximum(jnp.sum(m * event), 1.0),
        }

    def _phys_loss(self, wm_params, z_all, z_pred, batch, alive):
        """Exact-state decoder: error of the decoded physical state from the encoded and the predicted latents."""
        if self.cfg.wm.phys_stopgrad:
            z_all, z_pred = sg(z_all), sg(z_pred)
        tgt = go1_state.phys_targets(batch["obs"], batch["aux"])                 # [B, K+1, P]
        e_enc = jnp.clip((self.decode_phys(wm_params, z_all) - tgt) / self._nom, -10.0, 10.0)
        e_pred = jnp.clip((self.decode_phys(wm_params, z_pred) - tgt[:, 1:]) / self._nom, -10.0, 10.0)
        gw = jnp.ones(e_pred.shape[-1]).at[FEET_Z].set(self.cfg.wm.feet_z_weight)   # per-dimension loss weight
        l_pred = jnp.sum(alive[..., None] * gw * e_pred**2) / (jnp.maximum(alive.sum(), 1.0) * e_pred.shape[-1])
        metrics = {}
        m_last = alive[:, -1]
        for i, name in enumerate(go1_state.NAMES):  # rollout error at step K, in nominal-error units
            sl = e_pred[:, -1, go1_state.OFFS[i]:go1_state.OFFS[i + 1]]
            metrics[f"wm/phys_{name}"] = jnp.sqrt(jnp.sum(m_last[:, None] * sl**2) /
                                                  (jnp.maximum(m_last.sum(), 1.0) * sl.shape[-1]))
        phys_l = jnp.mean(gw * e_enc**2) + l_pred
        return phys_l, {"wm/phys": phys_l, **metrics}

    def _ens_loss(self, wm_params, z0, z_pred, target, batch, alive, key):
        """Each head predicts z_{t+1} from the model's own open-loop z_t (stop-gradient), bootstrap-masked."""
        c, act = self.cfg.wm, batch["act"]
        k = z_pred.shape[1]
        z_in = sg(jnp.concatenate([z0[:, None], z_pred[:, :-1]], 1))
        tf = self._tf_seq(batch, k)
        zp = self.wm.apply(wm_params, z_in, act[:, :k], tf, method=WorldModel.ens_step)       # [E, B, K, D]
        boot = jax.random.bernoulli(key, 0.7, (c.ens, z0.shape[0], 1)).astype(jnp.float32)
        e_h = jnp.mean((zp - target[None]) ** 2, -1)                                          # [E, B, K]
        w = boot * alive[None]
        unc = jnp.sqrt(jnp.mean(jnp.var(zp, 0), -1) + 1e-8)
        return jnp.sum(w * e_h) / jnp.maximum(w.sum(), 1.0), {
            "wm/ens_loss": jnp.sum(w * e_h) / jnp.maximum(w.sum(), 1.0),
            "wm/ens_unc": jnp.sum(alive * unc) / jnp.maximum(alive.sum(), 1.0)}

    def wm_update(self, ts: TrainState, batch, key) -> tuple[TrainState, dict]:
        (_, m), g = jax.value_and_grad(self.wm_loss, has_aux=True)(ts.wm, ts.wm_target, batch, key)
        g, m = self._pmean(g), self._pmean(m)
        upd, opt = self.wm_tx.update(g, ts.wm_opt, ts.wm)
        wm = optax.apply_updates(ts.wm, upd)
        target = optax.incremental_update(wm, ts.wm_target, 1.0 - self.cfg.wm.target_ema)
        m["wm/grad_norm"] = optax.global_norm(g)
        return ts.replace(wm=wm, wm_target=target, wm_opt=opt), m

    # ------------------------------------------ actor-critic in imagination
    def _rollout(self, ts, actor_params, z0, obs0, aux0, keys, delta=None, return_actions=False,
                 std_override=None, clip_act=False):
        """Terrain-grounded imagination: the pose is integrated from decoded velocities, the heightmap and the goal
        features are recomputed at it each step (actor / critic extras and the dynamics' terrain input), and decoded
        states are scored by the AME2 goal reward. Returns the actor's full input per step (latent + extras), the
        final input, rewards, continue probabilities, log-probs and mean contact probability.
        delta [H, B, A] (optional) is a zero perturbation added to the sampled actions (PODS: its gradient is the action
        cotangent); `return_actions` appends the sampled actions [H, B, A] (without delta) to the returned tuple."""
        gr, hm_fn, dt = self.task, self.hm_fn, self.task.dt
        s0 = go1_state.split(go1_state.phys_targets(obs0[..., :go1_state.OBS_DIM], aux0))
        pos0, yaw0 = aux0[..., :3], gt.yaw_from_quat(aux0[..., 3:7])
        gxy, gyaw, tl0 = gt.goal_from_features(pos0, yaw0, obs0[..., go1_state.GOAL])
        a0 = (obs0[..., LAST_ACT_PRIV if (self.state_input or self.decoded_input) else go1_state.LAST_ACT] if self.spec.act_dim == 12   # hierarchy (3-d commands): no previous command in obs
              else jnp.zeros(obs0.shape[:-1] + (self.spec.act_dim,), obs0.dtype))
        nb = z0.shape[0]
        foot_n = self.cfg.wm.foot_feat

        def ext(pos, yaw, tl):
            tf = hm_fn(pos, yaw).reshape(nb, -1)
            e = [gt.goal_features(pos, yaw, gxy, gyaw, tl), tf]
            if self.cfg.ac.fine_hm:   # policy-only fine patch at the integrated pose; the dynamics keep tf
                e.append(self._fine(pos, yaw))
            return jnp.concatenate(e, -1), tf

        a_cfg = self.cfg.ac
        tile_xy = None
        if a_cfg.tile_term:  # tiles are 8 m squares on a grid with centres at (i + 0.5) * TILE
            tile_xy = (jnp.floor(pos0[..., :2] / tg.TILE) + 0.5) * tg.TILE

        def body(carry, xs):
            k, d = xs
            k, k_n = jax.random.split(k)
            z, a_prev, pos, yaw, g_prev, jp_prev, tl, pc_prev = carry
            e, tf = ext(pos, yaw, tl)
            if foot_n:  # terrain patches around the decoded feet
                p = go1_state.split(self.decode_phys(ts.wm, z))
                patch = self._foot_patches(pos, yaw, p["feet_rel"], p["feet_z"])      # [nb, 4, n, n]
                tf = jnp.concatenate([tf, patch.reshape(nb, -1)], -1)
                hm_n = foot_n // 2
                if a_cfg.cut_eta > 0 or a_cfg.edge_penalty > 0:  # share of the 3 x 3 patch under each foot that is not level with its centre
                    core = patch[..., hm_n - 1:hm_n + 2, hm_n - 1:hm_n + 2]
                    uns = jnp.mean(jnp.abs(core - patch[..., hm_n, hm_n, None, None]) > a_cfg.cut_eps, (-1, -2))  # [nb, 4]
            # state_input: decoded state, previous action, previous contact probabilities; decoded_input: the latent too
            zin = jnp.concatenate([self.pol_input(ts.wm, z, a_prev, pc_prev), e], -1)
            mean, std = self.actor.apply(actor_params, zin)
            if a_cfg.imag_std > 0:  # imagination noise decoupled from the actor's (collection) noise
                std = jnp.full_like(mean, a_cfg.imag_std)
            if std_override is not None:    # planning: near-deterministic prior action
                std = jnp.full_like(mean, std_override)
            a, logp = sample_tanh(mean, std, k)
            a_s = a
            a = a + d
            if clip_act:
                a = jnp.clip(a, -1.0, 1.0)
            if a_cfg.cot_clip > 0:
                a = clip_cot(a, a_cfg.cot_clip)
            z1 = self.wm.apply(ts.wm, z, a, tf, method=WorldModel.step)
            if a_cfg.latent_noise > 0:
                z1 = z1 + a_cfg.latent_noise * jax.random.normal(k_n, z1.shape)
            if self.cfg.wm.ens > 0:
                ze = self.wm.apply(ts.wm, z, a, tf, method=WorldModel.ens_step)
                unc = jnp.sqrt(jnp.mean(jnp.var(ze, 0), -1) + 1e-8)
            else:
                unc = jnp.zeros(z.shape[:-1])
            c_prob = jax.nn.sigmoid(self.wm.apply(ts.wm, z, a, method=WorldModel.contact_logit))
            p_cont = (jax.nn.sigmoid(self.wm.apply(ts.wm, z, a, method=WorldModel.cont_logit))
                      if a_cfg.learned_cont else 1.0)
            p1 = go1_state.split(self.decode_phys(ts.wm, z1))
            nxt = {"g": p1["gravity"], "jpos": p1["jpos"], "linvel": p1["linvel"], "gyro": p1["gyro"],
                   "feet_vel": p1["feet_vel"]}
            pos1, yaw1 = gt.pose_step(pos, yaw, nxt["linvel"], nxt["g"], nxt["gyro"], dt)
            tl1 = tl - dt
            # hierarchy (3-d commands): the reward's action terms are zero-weighted, feed it zero joint actions
            ra, rap = (a, a_prev) if a.shape[-1] == 12 else (jnp.zeros(a.shape[:-1] + (12,)),) * 2
            r, d_, _ = gr.reward({"g": g_prev, "jpos": jp_prev}, nxt, pos1, yaw1, gxy, gyaw, tl1, ra, rap, c_prob,
                                tile_xy=tile_xy)
            r = r - a_cfg.unc_coef * unc
            if a_cfg.risk_penalty > 0:  # learned P(fall soon): the actor is pushed away from states the model expects to end in a fall
                r = r - a_cfg.risk_penalty * jax.nn.sigmoid(self.wm.apply(ts.wm, z, a, method=WorldModel.risk_logit))
            if a_cfg.edge_penalty > 0:  # feet in contact on (or next to) a step edge
                r = r - a_cfg.edge_penalty * jnp.sum(c_prob * uns, -1)
            nxt_carry = (z1, a, pos1, yaw1, nxt["g"], nxt["jpos"], tl1, sg(c_prob))
            cut = jnp.zeros(nb)
            if a_cfg.cut_eta > 0:  # TGI's cut: no gradient past a touchdown on poorly supported footing
                cut = sg(jnp.any((c_prob > 0.5) & (pc_prev < 0.5) & (uns > a_cfg.cut_eta), -1)).astype(jnp.float32)
                nxt_carry = jax.tree_util.tree_map(
                    lambda x: jnp.where(cut.reshape((nb,) + (1,) * (x.ndim - 1)) > 0, sg(x), x), nxt_carry)
            return nxt_carry, (zin, r, (1.0 - d_) * p_cont, logp, jnp.mean(c_prob), jnp.mean(unc), jnp.mean(cut), sg(a_s))

        carry0 = (z0, a0, pos0, yaw0, s0["gravity"], s0["jpos"], tl0, obs0[..., go1_state.CONTACT])
        if delta is None:
            delta = jnp.zeros((keys.shape[0], nb, self.spec.act_dim))
        (z_l, a_l, pos_l, yaw_l, _, _, tl_l, pc_l), (zs, rs, cs, logps, p_cts, uncs, cuts, a_ss) = jax.lax.scan(
            body, carry0, (keys, delta))
        base_l = self.pol_input(ts.wm, z_l, a_l, pc_l)
        zin_last = jnp.concatenate([base_l, ext(pos_l, yaw_l, tl_l)[0]], -1)
        out = (zs, zin_last, rs, cs, logps, p_cts, uncs, cuts)
        return out + (a_ss,) if return_actions else out

    def _ac_update_pods(self, ts: TrainState, obs0, key, hmap0, aux0, td_batch=None, sw=None, sq=None) -> tuple[TrainState, dict]:
        """NablaMimic-style bounded actor update: g = d(-return)/d(delta) with delta a zero perturbation of the sampled
        actions (per-sample clipped when ac.cot_clip > 0); the actor regresses tanh(mean) onto a_s - pods_eta * g / rms(g)
        in `pods_steps` minibatch steps (same optimiser, lr and EMA as the ordinary update)."""
        c = self.cfg.ac
        H, B, A = c.horizon, obs0.shape[0], self.spec.act_dim
        z0 = sg(self.encode(ts.wm, obs0, hmap0))
        k_roll, k_perm = jax.random.split(key)
        keys = jax.random.split(k_roll, H)

        def objective(delta):
            zs, z_last, rs, cs, logps, p_cts, uncs, cuts, a_ss = self._rollout(
                ts, ts.actor, z0, obs0, aux0, keys, delta=delta, return_actions=True)
            values = self.value(ts.critic_target, jnp.concatenate([zs, z_last[None]], 0))
            rets = lambda_returns(rs, cs, values, c.gamma, c.lam)
            disc = c.gamma * cs
            weight = sg(jnp.concatenate([jnp.ones_like(disc[:1]), jnp.cumprod(disc, 0)[:-1]], 0))
            scale = jnp.maximum(1.0, ts.ret_scale)
            loss = -jnp.mean(weight * rets) / scale
            spread = sg(jnp.percentile(rets, 95) - jnp.percentile(rets, 5))
            return loss, {"zs": sg(zs), "a_s": a_ss, "rets": sg(rets), "weight": weight, "spread": spread,
                          "ret_mean": jnp.mean(rets), "imag_reward": jnp.mean(rs), "imag_cont": jnp.mean(cs),
                          "imag_unc": jnp.mean(sg(uncs))}

        (a_loss, aux), g = jax.value_and_grad(objective, has_aux=True)(jnp.zeros((H, B, A)))
        g = self._pmean(g)
        aux["spread"] = self._pmean(aux["spread"])
        cap_m = {}
        sw_ = jnp.ones((B,)) if sw is None else sw
        if sw is not None or c.rollout_cap > 0:
            gb = jnp.sqrt(jnp.sum(g * g, (0, 2)) + 1e-30)                       # each rollout's raw gradient norm [B]
            gw = gb * sw_                                                       # after the 1/q weight, before the cap
            wcap = jnp.ones((B,))
            if c.rollout_cap > 0:
                med = jnp.median(gw)
                wcap = jnp.minimum(1.0, c.rollout_cap * med / gw)
                cap_m["ac/cap_frac"] = jnp.mean((wcap < 1.0).astype(jnp.float32))
            g = g * (sw_ * wcap)[None, :, None]
            cap_m["ac/rollout_gn_max_over_med"] = jnp.max(gb) / (jnp.median(gb) + 1e-30)
        g_rms = jnp.sqrt(jnp.mean(g * g) + 1e-30)
        tgt = jnp.clip(aux["a_s"] - c.pods_eta * g / g_rms, -1.0, 1.0)
        zs_f, tgt_f, w_f = aux["zs"].reshape(H * B, -1), tgt.reshape(H * B, A), aux["weight"].reshape(H * B)
        idx = jax.random.permutation(k_perm, H * B)[: (H * B // c.pods_steps) * c.pods_steps].reshape(c.pods_steps, -1)
        anc_f = (sg(jnp.tanh(self.actor.apply(ts.actor_anchor, zs_f)[0])) if c.anchor_coef > 0 else None)

        def reg(carry, ix):
            actor, opt = carry

            def lf(ap):
                mean, _ = self.actor.apply(ap, zs_f[ix])
                d = jnp.mean((jnp.tanh(mean) - tgt_f[ix]) ** 2, -1)
                if anc_f is not None:   # trust region toward the slow anchor actor
                    d = d + c.anchor_coef * jnp.mean((jnp.tanh(mean) - anc_f[ix]) ** 2, -1)
                return jnp.sum(w_f[ix] * d) / (jnp.sum(w_f[ix]) + 1e-6)

            l, gr = jax.value_and_grad(lf)(actor)
            upd, opt = self.actor_tx.update(self._pmean(gr), opt, actor)
            return (optax.apply_updates(actor, upd), opt), l

        (actor, actor_opt), reg_l = jax.lax.scan(reg, (ts.actor, ts.actor_opt), idx)

        def critic_loss(cp):
            loss = jnp.mean(aux["weight"] * sw_[None, :] * (self.critic.apply(cp, aux["zs"]) - aux["rets"]) ** 2)
            if td_batch is not None and c.real_td_coef > 0:
                loss = loss + c.real_td_coef * self._real_td_loss(ts, cp, td_batch)
            return loss

        c_loss, g_c = jax.value_and_grad(critic_loss)(ts.critic)
        upd, critic_opt = self.critic_tx.update(self._pmean(g_c), ts.critic_opt, ts.critic)
        critic = optax.apply_updates(ts.critic, upd)
        critic_target = optax.incremental_update(critic, ts.critic_target, 1.0 - c.critic_ema)
        ret_scale = 0.99 * ts.ret_scale + 0.01 * aux["spread"]
        start_tab = ts.start_tab
        if sq is not None:  # table: running mean of the raw rollout norms (clipped at 30 medians) per start-value quantile
            gcl = jnp.minimum(gb, 30.0 * jnp.median(gb)) / (jnp.median(gb) + 1e-30)
            sums = jnp.zeros((c.start_q,)).at[sq].add(gcl)
            cnt = jnp.zeros((c.start_q,)).at[sq].add(1.0)
            mean_q = jnp.where(cnt > 0, sums / jnp.maximum(cnt, 1.0), start_tab)
            start_tab = jnp.where(cnt > 0, c.start_tab_decay * start_tab + (1.0 - c.start_tab_decay) * mean_q, start_tab)
            cap_m["ac/start_tab_max"] = jnp.max(start_tab) / (jnp.median(start_tab) + 1e-30)
            cap_m["ac/start_tab_min"] = jnp.min(start_tab) / (jnp.median(start_tab) + 1e-30)
            cap_m["ac/start_w_max"] = jnp.max(sw_)
        m = self._pmean({**cap_m, "ac/actor_loss": a_loss, "ac/critic_loss": c_loss, "ac/reg_loss": jnp.mean(reg_l),
                         "ac/imag_return": aux["ret_mean"], "ac/imag_reward": aux["imag_reward"],
                         "ac/imag_cont": aux["imag_cont"], "ac/imag_unc": aux["imag_unc"], "ac/ret_scale": ret_scale,
                         "ac/g_rms": g_rms, "ac/g_max_over_rms": jnp.max(jnp.abs(g)) / g_rms})
        actor_ema = optax.incremental_update(actor, ts.actor_ema, 1.0 - c.ema) if c.ema > 0 else actor
        anchor = ts.actor_anchor
        if c.anchor_coef > 0:
            anchor = optax.incremental_update(actor, ts.actor_anchor, 1.0 - c.anchor_ema)
            m["ac/anchor_dist"] = jnp.sqrt(jnp.mean((jnp.tanh(self.actor.apply(actor, zs_f[:1024])[0]) - anc_f[:1024]) ** 2))
        return ts.replace(actor=actor, actor_ema=actor_ema, actor_opt=actor_opt, critic=critic,
                          critic_opt=critic_opt, critic_target=critic_target, ret_scale=ret_scale,
                          start_tab=start_tab, actor_anchor=anchor), m

    def _real_td_loss(self, ts, critic_params, tb):
        """n-step TD regression of the critic on REAL replay windows tb [B, n+1, ...]: target = sum_k g^k alive_k r_k +
        g^n alive_n V_target(z_n), a done (fall or time limit) ends the return (the time left is in the goal features, so a
        time-limit end is a true terminal)."""
        c = self.cfg.ac
        n = tb["obs"].shape[1] - 1
        z = sg(self.real_pol_base(ts.wm, tb["obs"], tb["hmap"], tb["aux"]))
        zin = jnp.concatenate([z, self.ext_features(tb["obs"], tb["hmap"], tb["aux"])], -1)           # [B, n+1, D]
        alive = jnp.cumprod(1.0 - tb["done"][:, :n], axis=1)
        alive = jnp.concatenate([jnp.ones_like(alive[:, :1]), alive], 1)                   # alive_k, k = 0..n
        disc = c.gamma ** jnp.arange(n)
        boot = self.value(ts.critic_target, zin[:, n])
        target = sg(jnp.sum(disc * alive[:, :n] * tb["rew"][:, :n], 1) + c.gamma ** n * alive[:, n] * boot)
        return jnp.mean((self.critic.apply(critic_params, zin[:, 0]) - target) ** 2)

    def ac_update(self, ts: TrainState, obs0, key, hmap0, aux0, td_batch=None, sw=None, sq=None) -> tuple[TrainState, dict]:
        c = self.cfg.ac
        if c.pods:
            return self._ac_update_pods(ts, obs0, key, hmap0, aux0, td_batch, sw, sq)
        z0 = sg(self.encode(ts.wm, obs0, hmap0))

        def actor_loss(actor_params):
            keys = jax.random.split(key, c.horizon)
            # Gradients flow from returns back through the frozen world model into the actions
            # (analytic policy gradients, as in Dreamer / SHAC / SuperMimic).
            zs, z_last, rs, cs, logps, p_cts, uncs, cuts = self._rollout(ts, actor_params, z0, obs0, aux0, keys)
            z_all = jnp.concatenate([zs, z_last[None]], 0)
            values = self.value(ts.critic_target, z_all)
            rets = lambda_returns(rs, cs, values, c.gamma, c.lam)  # [H, B]
            disc = c.gamma * cs
            weight = sg(jnp.concatenate([jnp.ones_like(disc[:1]), jnp.cumprod(disc, 0)[:-1]], 0))
            spread = sg(jnp.percentile(rets, 95) - jnp.percentile(rets, 5))
            scale = jnp.maximum(1.0, ts.ret_scale)
            entropy = -logps
            loss = -jnp.mean(weight * rets) / scale - c.ent_coef * jnp.mean(weight * entropy)
            aux = {
                "zs": sg(zs), "rets": sg(rets), "weight": weight, "spread": spread,
                "entropy": jnp.mean(entropy), "ret_mean": jnp.mean(rets), "imag_reward": jnp.mean(rs),
                "imag_cont": jnp.mean(cs), "imag_contact": jnp.mean(sg(p_cts)), "imag_unc": jnp.mean(sg(uncs)),
                "cut": jnp.mean(sg(cuts)),
            }
            return loss, aux

        (a_loss, aux), g_a = jax.value_and_grad(actor_loss, has_aux=True)(ts.actor)
        g_a = self._pmean(g_a)
        aux["spread"] = self._pmean(aux["spread"])  # keeps ret_scale identical on every device
        upd, actor_opt = self.actor_tx.update(g_a, ts.actor_opt, ts.actor)
        actor = optax.apply_updates(ts.actor, upd)

        def critic_loss(critic_params):
            v = self.critic.apply(critic_params, aux["zs"])
            return jnp.mean(aux["weight"] * (v - aux["rets"]) ** 2)

        c_loss, g_c = jax.value_and_grad(critic_loss)(ts.critic)
        g_c = self._pmean(g_c)
        upd, critic_opt = self.critic_tx.update(g_c, ts.critic_opt, ts.critic)
        critic = optax.apply_updates(ts.critic, upd)
        critic_target = optax.incremental_update(critic, ts.critic_target, 1.0 - c.critic_ema)
        ret_scale = 0.99 * ts.ret_scale + 0.01 * aux["spread"]

        m = {
            "ac/actor_loss": a_loss, "ac/critic_loss": c_loss, "ac/entropy": aux["entropy"],
            "ac/imag_return": aux["ret_mean"], "ac/imag_reward": aux["imag_reward"],
            "ac/imag_cont": aux["imag_cont"], "ac/imag_contact": aux["imag_contact"], "ac/imag_unc": aux["imag_unc"],
            "ac/cut_frac": aux["cut"], "ac/ret_scale": ret_scale,
            "ac/actor_grad_norm": optax.global_norm(g_a),
        }
        m = self._pmean(m)
        actor_ema = optax.incremental_update(actor, ts.actor_ema, 1.0 - c.ema) if c.ema > 0 else actor
        ts = ts.replace(actor=actor, actor_ema=actor_ema, actor_opt=actor_opt, critic=critic,
                        critic_opt=critic_opt, critic_target=critic_target, ret_scale=ret_scale)
        return ts, m

    # ------------------------------------------------------- fused update
    def update(self, ts: TrainState, rb: replay.Replay, key: jax.Array) -> tuple[TrainState, dict]:
        t = self.cfg.train
        if self.axis:  # same key on every device -> decorrelate the local samples
            key = jax.random.fold_in(key, jax.lax.axis_index(self.axis))
        k_wm, k_ac = jax.random.split(key)
        seq_len = self.cfg.wm.pred_horizon + 1
        wm_batch, ac_batch = self._local(self.cfg.wm.batch), self._local(self.cfg.ac.batch)

        def wm_body(ts, k):
            k_b, k_m = jax.random.split(k)
            batch = replay.sample_mixed(rb, k_b, wm_batch, seq_len, self.cfg.wm.hard_frac, self.cfg.wm.hard_lookahead,
                                         self.cfg.wm.bank_frac)
            return self.wm_update(ts, batch, k_m)

        def ac_body(ts, k):
            k_s, k_i = jax.random.split(k)
            m = self.cfg.ac.start_prio
            sw = sq = None
            if self.cfg.ac.start_draw > 1:  # critic-value-quantile draw from the gradient-norm table, rollouts weighted 1/q
                ac = self.cfg.ac
                cand = replay.sample(rb, k_s, ac_batch * ac.start_draw, 1)
                v = sg(self._start_value(ts, cand["obs"][:, 0], cand["hmap"][:, 0], cand["aux"][:, 0]))
                n_c = v.shape[0]
                rank = jnp.argsort(jnp.argsort(v))                                  # 0 = lowest value
                qi = jnp.minimum((rank * ac.start_q) // n_c, ac.start_q - 1)
                tab = ts.start_tab
                rate = jnp.clip(tab / (jnp.median(tab) + 1e-30), 1.0 / ac.start_rate_max, ac.start_rate_max)
                score = jnp.log(rate[qi]) + jax.random.gumbel(jax.random.fold_in(k_s, 7), v.shape)
                idx = jax.lax.top_k(score, ac_batch)[1]
                b = {kk: vv[idx] for kk, vv in cand.items()}
                sq = qi[idx]
                w = 1.0 / rate[sq]
                sw = w / jnp.mean(w)
            elif m > 1:  # oversample start states, keep the ac_batch with the lowest critic values (soft, Gumbel top-k)
                cand = replay.sample(rb, k_s, ac_batch * m, 1)
                v = sg(self._start_value(ts, cand["obs"][:, 0], cand["hmap"][:, 0], cand["aux"][:, 0]))
                score = -(v - jnp.mean(v)) / (jnp.std(v) + 1e-6) / self.cfg.ac.start_prio_temp
                idx = jax.lax.top_k(score + jax.random.gumbel(jax.random.fold_in(k_s, 7), v.shape), ac_batch)[1]
                b = {kk: vv[idx] for kk, vv in cand.items()}
            else:
                b = replay.sample(rb, k_s, ac_batch, 1)
            td = None
            if self.cfg.ac.real_td_coef > 0:
                td = replay.sample(rb, jax.random.fold_in(k_s, 1), ac_batch, self.cfg.ac.real_td_n + 1)
            return self.ac_update(ts, b["obs"][:, 0], k_i, b["hmap"][:, 0], b["aux"][:, 0], td, sw, sq)

        new, wm_m = jax.lax.scan(wm_body, ts, jax.random.split(k_wm, t.wm_updates))
        new, ac_m = jax.lax.scan(ac_body, new, jax.random.split(k_ac, t.ac_updates))
        metrics = jax.tree_util.tree_map(jnp.mean, {**wm_m, **ac_m})
        # NaN guard: if this iteration's updates left any non-finite parameter, keep the previous train state
        ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in
                                jax.tree_util.tree_leaves((new.wm, new.actor, new.critic, new.ret_scale))]))
        ts = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new, ts)
        metrics = {k: jnp.where(ok, v, 0.0) for k, v in metrics.items()}
        metrics["train/skipped"] = 1.0 - ok.astype(jnp.float32)
        return ts, metrics
