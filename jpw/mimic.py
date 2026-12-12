"""NablaMimic / SuperMimic-style agent: a plain physical-state world model (no JEPA, no encoder) and a windowed
actor-critic whose actor is updated by action-target regression (PODS).

World model: the state is the exact physical state p (go1_state.GROUPS, in units of go1_state.SD) plus the previous
action and the foot-contact flags; the dynamics are a residual MLP p' = p + f(p, a_prev, contact, a, terrain), trained
with an open-loop multi-step loss (wm.pred_horizon steps) weighted by Bryson's-rule nominal errors. The goal reward and
termination are computed analytically from the predicted state (jpw.goal_task), as in jpw.agent.

Actor update (NablaMimic): imagine a window of `ac.horizon` steps from replay start states with the actor's noisy
actions, differentiate the discounted lambda-return with respect to every action (a zero perturbation `delta` added to
each action; the per-sample cotangent is clipped to `ac.cot_clip` x the batch median norm inside the backward pass), form
targets  a* = a - eta * g / rms(g)  (a fixed RMS step of `ac.pods_eta` in action units) and regress the actor mean onto
them in `ac.pods_steps` minibatch steps with a separate Adam.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn

from jpw import go1_state, replay
from jpw import goal_task as gt
from jpw import terrain_grid as tg
from jpw.agent import Agent, TrainState, clip_cot, lambda_returns
from jpw.config import Config
from jpw.models import MLP, Actor, Critic, sample_tanh
from jpw.spec import Spec

sg = jax.lax.stop_gradient
LAST_ACT_PRIV = slice(81, 93)  # noise-free copy of the last action in the privileged observation
CONTACT_N = 4


class StateWM(nn.Module):
    """p_{t+1} = p_t + f(p_t, a_{t-1}, c_t, a_t, terrain_t); contact logits after the step from (p_t, a_t)."""
    hidden: int
    depth: int
    phys_dim: int
    contact_dim: int

    def setup(self):
        self.dynamics = MLP(self.hidden, self.depth, self.phys_dim)
        self.contact_head = MLP(self.hidden, 2, self.contact_dim)

    def step(self, p, a_prev, c, a, tf):
        return p + self.dynamics(jnp.concatenate([p, a_prev, c, a, tf], -1))

    def contact_logit(self, p, a):
        return self.contact_head(jnp.concatenate([p, a], -1))

    def __call__(self, p, a_prev, c, a, tf):
        return self.step(p, a_prev, c, a, tf), self.contact_logit(p, a)


class MimicAgent(Agent):
    def __init__(self, cfg: Config, spec: Spec):
        self.cfg, self.spec = cfg, spec
        self.axis, self.ndev = None, 1
        w, a, t = cfg.wm, cfg.ac, cfg.train
        go1_state.check_layout(spec.obs_dim, spec.aux_dim)
        self._sd, self._nom = jnp.asarray(go1_state.SD), jnp.asarray(go1_state.NOM)
        self.hm_dim = int(jnp.prod(jnp.asarray(spec.hmap_shape)))
        self.wm = StateWM(w.hidden, w.depth, go1_state.PHYS_DIM, spec.contact_dim)
        self.state_dim = go1_state.PHYS_DIM + 12 + CONTACT_N
        self.ext_dim = gt.GOAL_FEAT_DIM + self.hm_dim
        self.hm_fn, self.task, self.foot_fn = None, None, None
        self.actor = Actor(spec.act_dim, a.hidden, a.depth, a.min_std, a.max_std, a.fixed_std)
        self.critic = Critic(a.hidden, a.depth)

        def lr(base, n):
            return base if t.lr_decay_iters <= 0 else optax.cosine_decay_schedule(
                base, t.lr_decay_iters * max(n, 1), alpha=0.1)

        self.wm_tx = optax.chain(optax.clip_by_global_norm(w.grad_clip), optax.adam(lr(w.lr, t.wm_updates)))
        self.actor_tx = optax.adam(lr(a.actor_lr, t.ac_updates * a.pods_steps), b2=a.beta2)
        self.critic_tx = optax.chain(optax.clip_by_global_norm(a.grad_clip),
                                     optax.adam(lr(a.critic_lr, t.ac_updates)))

    def init(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        s = self.spec
        p = jnp.zeros((1, go1_state.PHYS_DIM))
        wm = self.wm.init(k1, p, jnp.zeros((1, 12)), jnp.zeros((1, CONTACT_N)), jnp.zeros((1, s.act_dim)),
                          jnp.zeros((1, self.hm_dim)))
        z = jnp.zeros((1, self.state_dim + self.ext_dim))
        actor, critic = self.actor.init(k2, z), self.critic.init(k3, z)
        copy = lambda tree: jax.tree_util.tree_map(jnp.copy, tree)
        return TrainState(wm=wm, wm_target=copy(wm), actor=actor, actor_ema=copy(actor), critic=critic,
                          critic_target=copy(critic), wm_opt=self.wm_tx.init(wm),
                          actor_opt=self.actor_tx.init(actor), critic_opt=self.critic_tx.init(critic),
                          ret_scale=jnp.ones(()), start_tab=jnp.ones((self.cfg.ac.start_q,)))

    def bind(self, env):
        self.task, self.hm_fn = env._goal_reward, env._hm_pose_fn

    # ----------------------------------------------------------- state
    def state(self, obs, aux):
        """(obs, aux) -> [normalised physical state, previous action, contact flags]."""
        p = go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux) / self._sd
        return jnp.concatenate([p, obs[..., LAST_ACT_PRIV], obs[..., go1_state.CONTACT]], -1)

    def act(self, ts, obs, key, hmap, deterministic=False, ema=False, aux=None):
        z = jnp.concatenate([self.state(obs, aux), self.ext_features(obs, hmap)], -1)
        mean, std = self.actor.apply(ts.actor_ema if ema else ts.actor, z)
        if deterministic:
            return jnp.tanh(mean)
        return sample_tanh(mean, std, key)[0]

    # ----------------------------------------------------- world model
    def wm_loss(self, wm_params, target_params, batch, key):
        c = self.cfg.wm
        obs, act, hmap, aux, done = batch["obs"], batch["act"], batch["hmap"], batch["aux"], batch["done"]
        B, k = obs.shape[0], obs.shape[1] - 1
        tgt = go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux)               # [B, K+1, P] raw
        carry0 = (tgt[:, 0] / self._sd, obs[:, 0, LAST_ACT_PRIV], obs[:, 0, go1_state.CONTACT])
        tfs = jnp.swapaxes(hmap[:, :k].reshape(B, k, -1), 0, 1)

        def body(carry, xs):
            p, a_prev, ct = carry
            a, tf = xs
            p1 = self.wm.apply(wm_params, p, a_prev, ct, a, tf, method=StateWM.step)
            logit = self.wm.apply(wm_params, p, a, method=StateWM.contact_logit)
            return (p1, a, jax.nn.sigmoid(logit)), (p1, logit)

        _, (p_pred, ct_logit) = jax.lax.scan(body, carry0, (jnp.swapaxes(act[:, :k], 0, 1), tfs))
        p_pred, ct_logit = jnp.swapaxes(p_pred, 0, 1), jnp.swapaxes(ct_logit, 0, 1)   # [B, K, P], [B, K, C]
        alive = jnp.cumprod(1.0 - done[:, :k], axis=1)
        head_mask = jnp.concatenate([jnp.ones_like(alive[:, :1]), alive[:, :-1]], axis=1)
        e = jnp.clip((p_pred * self._sd - tgt[:, 1:]) / self._nom, -10.0, 10.0)      # [B, K, P]
        phys_l = jnp.sum(alive[..., None] * e**2) / (jnp.maximum(alive.sum(), 1.0) * e.shape[-1])
        contact_l, contact_m = self._contact_loss(ct_logit, batch["contact"][:, :k], head_mask)
        loss = c.phys_coef * phys_l + c.contact_coef * contact_l
        metrics = {"wm/loss": loss, "wm/phys": phys_l, **contact_m}
        m_last = alive[:, -1]
        for i, name in enumerate(go1_state.NAMES):
            sl = e[:, -1, go1_state.OFFS[i]:go1_state.OFFS[i + 1]]
            metrics[f"wm/phys_{name}"] = jnp.sqrt(jnp.sum(m_last[:, None] * sl**2) /
                                                  (jnp.maximum(m_last.sum(), 1.0) * sl.shape[-1]))
        per_step = jnp.sum(alive * jnp.mean(e**2, -1), 0) / jnp.maximum(alive.sum(0), 1.0)
        metrics["wm/pred_err_k1"], metrics["wm/pred_err_kK"] = per_step[0], per_step[-1]
        return loss, metrics

    # ------------------------------------------------------ imagination
    def _rollout(self, ts, actor_params, obs0, aux0, keys, delta):
        """Window rollout from replay start states. delta [H, B, A] is a zero perturbation added to the sampled actions
        (its gradient is the clipped action cotangent). Returns actor inputs, sampled actions, rewards, continues."""
        gr, hm_fn, dt = self.task, self.hm_fn, self.task.dt
        kappa, nb = self.cfg.ac.cot_clip, obs0.shape[0]
        p0 = go1_state.phys_targets(obs0[..., :go1_state.OBS_DIM], aux0) / self._sd
        pos0, yaw0 = aux0[..., :3], gt.yaw_from_quat(aux0[..., 3:7])
        gxy, gyaw, tl0 = gt.goal_from_features(pos0, yaw0, obs0[..., go1_state.GOAL])
        tile_xy = (jnp.floor(pos0[..., :2] / tg.TILE) + 0.5) * tg.TILE if self.cfg.ac.tile_term else None

        def ext(pos, yaw, tl):
            tf = hm_fn(pos, yaw).reshape(nb, -1)
            return jnp.concatenate([gt.goal_features(pos, yaw, gxy, gyaw, tl), tf], -1), tf

        def body(carry, xs):
            k, d = xs
            p, a_prev, ct, pos, yaw, tl = carry
            e, tf = ext(pos, yaw, tl)
            zin = jnp.concatenate([p, a_prev, ct, e], -1)
            mean, std = self.actor.apply(actor_params, zin)
            a_s, _ = sample_tanh(mean, std, k)
            a = a_s + d
            if kappa > 0:
                a = clip_cot(a, kappa)
            p1 = self.wm.apply(ts.wm, p, a_prev, ct, a, tf, method=StateWM.step)
            ct1 = jax.nn.sigmoid(self.wm.apply(ts.wm, p, a, method=StateWM.contact_logit))
            s0, s1 = go1_state.split(p * self._sd), go1_state.split(p1 * self._sd)
            pos1, yaw1 = gt.pose_step(pos, yaw, s1["linvel"], s1["gravity"], s1["gyro"], dt)
            tl1 = tl - dt
            nxt = {"g": s1["gravity"], "jpos": s1["jpos"], "linvel": s1["linvel"], "gyro": s1["gyro"],
                   "feet_vel": s1["feet_vel"]}
            r, dn, _ = gr.reward({"g": s0["gravity"], "jpos": s0["jpos"]}, nxt, pos1, yaw1, gxy, gyaw, tl1, a, a_prev,
                                 ct1, tile_xy=tile_xy)
            return (p1, a, ct1, pos1, yaw1, tl1), (zin, sg(a_s), r, 1.0 - dn)

        carry0 = (p0, obs0[..., LAST_ACT_PRIV], obs0[..., go1_state.CONTACT], pos0, yaw0, tl0)
        (p_l, a_l, ct_l, pos_l, yaw_l, tl_l), (zs, a_s, rs, cs) = jax.lax.scan(body, carry0, (keys, delta))
        z_last = jnp.concatenate([p_l, a_l, ct_l, ext(pos_l, yaw_l, tl_l)[0]], -1)
        return zs, a_s, z_last, rs, cs

    def ac_update(self, ts, obs0, key, hmap0, aux0, td_batch=None, sw=None, sq=None):  # td_batch / start-draw weights are JEPA-agent options; unused here
        c = self.cfg.ac
        H, B, A = c.horizon, obs0.shape[0], self.spec.act_dim
        k_roll, k_perm = jax.random.split(key)
        keys = jax.random.split(k_roll, H)

        def objective(delta):
            zs, a_s, z_last, rs, cs = self._rollout(ts, ts.actor, obs0, aux0, keys, delta)
            values = self.critic.apply(ts.critic_target, jnp.concatenate([zs, z_last[None]], 0))
            rets = lambda_returns(rs, cs, values, c.gamma, c.lam)
            disc = c.gamma * cs
            weight = sg(jnp.concatenate([jnp.ones_like(disc[:1]), jnp.cumprod(disc, 0)[:-1]], 0))
            scale = jnp.maximum(1.0, ts.ret_scale)
            loss = -jnp.mean(weight * rets) / scale
            spread = sg(jnp.percentile(rets, 95) - jnp.percentile(rets, 5))
            return loss, {"zs": sg(zs), "a_s": a_s, "rets": sg(rets), "weight": weight, "spread": spread,
                          "ret_mean": jnp.mean(rets), "imag_reward": jnp.mean(rs), "imag_cont": jnp.mean(cs)}

        (a_loss, aux), g = jax.value_and_grad(objective, has_aux=True)(jnp.zeros((H, B, A)))
        g = self._pmean(g)
        aux["spread"] = self._pmean(aux["spread"])
        g_rms = jnp.sqrt(jnp.mean(g * g) + 1e-30)
        # loss = -return, so descending the loss = ascending the return: a* = a - eta * g / rms(g)
        tgt = jnp.clip(aux["a_s"] - c.pods_eta * g / g_rms, -1.0, 1.0)
        zs_f, tgt_f, w_f = aux["zs"].reshape(H * B, -1), tgt.reshape(H * B, A), aux["weight"].reshape(H * B)
        idx = jax.random.permutation(k_perm, H * B)[: (H * B // c.pods_steps) * c.pods_steps].reshape(c.pods_steps, -1)

        def reg(carry, ix):
            actor, opt = carry

            def lf(ap):
                mean, _ = self.actor.apply(ap, zs_f[ix])
                return jnp.sum(w_f[ix] * jnp.mean((jnp.tanh(mean) - tgt_f[ix]) ** 2, -1)) / (jnp.sum(w_f[ix]) + 1e-6)

            l, gr = jax.value_and_grad(lf)(actor)
            upd, opt = self.actor_tx.update(self._pmean(gr), opt, actor)
            return (optax.apply_updates(actor, upd), opt), l

        (actor, actor_opt), reg_l = jax.lax.scan(reg, (ts.actor, ts.actor_opt), idx)

        def critic_loss(cp):
            return jnp.mean(aux["weight"] * (self.critic.apply(cp, aux["zs"]) - aux["rets"]) ** 2)

        c_loss, g_c = jax.value_and_grad(critic_loss)(ts.critic)
        upd, critic_opt = self.critic_tx.update(self._pmean(g_c), ts.critic_opt, ts.critic)
        critic = optax.apply_updates(ts.critic, upd)
        critic_target = optax.incremental_update(critic, ts.critic_target, 1.0 - c.critic_ema)
        ret_scale = 0.99 * ts.ret_scale + 0.01 * aux["spread"]
        m = self._pmean({"ac/actor_loss": a_loss, "ac/critic_loss": c_loss, "ac/reg_loss": jnp.mean(reg_l),
                         "ac/imag_return": aux["ret_mean"], "ac/imag_reward": aux["imag_reward"],
                         "ac/imag_cont": aux["imag_cont"], "ac/ret_scale": ret_scale, "ac/g_rms": g_rms,
                         "ac/g_max_over_rms": jnp.max(jnp.abs(g)) / g_rms})
        actor_ema = optax.incremental_update(actor, ts.actor_ema, 1.0 - c.ema) if c.ema > 0 else actor
        return ts.replace(actor=actor, actor_ema=actor_ema, actor_opt=actor_opt, critic=critic,
                          critic_opt=critic_opt, critic_target=critic_target, ret_scale=ret_scale), m


def make_agent(cfg: Config, spec: Spec) -> Agent:
    if cfg.train.agent == "mimic":
        return MimicAgent(cfg, spec)
    if cfg.train.agent == "jepa":
        return Agent(cfg, spec)
    raise ValueError(f"unknown train.agent {cfg.train.agent!r}")
