"""Model-free PPO baseline on Go1Tiles: same env, reward, curriculum and evaluation as the imagination agent.

  python -m jpw.ppo --preset tiles --set env.num_envs=2048 --iters 600 --run-name ppo1

The actor sees the deployable inputs only (noisy proprioception, goal features, heightmap); the critic also sees the
privileged state. Observations are normalised with running statistics. Evaluation is `jpw.eval.evaluate` (the same
success definition: within 0.5 m of the goal at the time limit), run every `--eval-every` iterations and at the end.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import time
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from jpw import go1_state
from jpw.config import build_config
from jpw.envs import get_hmap, get_obs, get_spec, make_env
from jpw.models import MLP, HeightmapCNN

PROPRIO = 48   # the first 48 observation entries: noisy proprioception


class Policy(nn.Module):
    act_dim: int
    hidden: int = 512
    init_std: float = 0.3
    goal: bool = True   # False: command-tracking policy (proprioception incl. the 3-d command + heightmap only)

    @nn.compact
    def __call__(self, obs, hmap):
        parts = [obs[..., :PROPRIO]] + ([obs[..., go1_state.GOAL]] if self.goal else []) + [HeightmapCNN(16, 128)(hmap)]
        x = jnp.concatenate(parts, -1)
        log_std = self.param("log_std", lambda *_: jnp.full((self.act_dim,), np.log(self.init_std), jnp.float32))
        return MLP(self.hidden, 3, self.act_dim)(x), log_std


class Value(nn.Module):
    hidden: int = 512

    @nn.compact
    def __call__(self, obs, hmap):
        return MLP(self.hidden, 3, 1)(jnp.concatenate([obs, HeightmapCNN(16, 128)(hmap)], -1))[..., 0]


@struct.dataclass
class PPOState:
    pi: Any
    v: Any
    opt: Any
    mean: jax.Array
    var: jax.Array
    count: jax.Array


class PPO:
    def __init__(self, spec, args):
        self.spec, self.args = spec, args
        self.pi, self.v = Policy(spec.act_dim, goal=not getattr(args, "no_goal", False)), Value()
        self.tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))

    def init(self, key):
        k1, k2 = jax.random.split(key)
        obs, hm = jnp.zeros((1, self.spec.obs_dim)), jnp.zeros((1, *self.spec.hmap_shape))
        pi, v = self.pi.init(k1, obs, hm), self.v.init(k2, obs, hm)
        d = self.spec.obs_dim
        return PPOState(pi, v, self.tx.init((pi, v)), jnp.zeros(d), jnp.ones(d), jnp.asarray(1e-4))

    def _norm(self, ts, obs):
        return jnp.clip((obs - ts.mean) / jnp.sqrt(ts.var + 1e-4), -10.0, 10.0)

    def dist(self, pi, ts, obs, hmap):
        return self.pi.apply(pi, self._norm(ts, obs), hmap)

    def sample(self, ts, obs, hmap, key):
        mean, log_std = self.dist(ts.pi, ts, obs, hmap)
        a = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
        return a, self._logp(mean, log_std, a)

    @staticmethod
    def _logp(mean, log_std, a):
        return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)

    def value(self, v, ts, obs, hmap):
        return self.v.apply(v, self._norm(ts, obs), hmap)

    def act(self, ts, obs, key, hmap, deterministic=False, ema=False, aux=None):   # the interface jpw.eval expects
        mean, _ = self.dist(ts.pi, ts, obs, hmap)
        return jnp.clip(mean, -1.0, 1.0)

    def loss(self, params, ts, b):
        pi, v = params
        mean, log_std = self.dist(pi, ts, b["obs"], b["hm"])
        logp = self._logp(mean, log_std, b["a"])
        ratio = jnp.exp(logp - b["logp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        a = self.args
        pg = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv))
        vl = jnp.mean((self.value(v, ts, b["obs"], b["hm"]) - b["ret"]) ** 2)
        ent = jnp.mean(jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e), -1))
        return pg + 0.5 * vl - a.ent * ent, {"pg": pg, "vf": vl, "std": jnp.exp(log_std).mean()}

    def iteration(self, env, ts, es, key):
        """Collect `unroll` steps from every env, then `epochs` passes of minibatch PPO. Returns (ts, es, key, info)."""
        a = self.args

        def body(carry, _):
            es, key = carry
            key, k = jax.random.split(key)
            obs, hm = get_obs(es.obs), get_hmap(es.obs)
            act, logp = self.sample(ts, obs, hm, k)
            nxt = env.step(es, jnp.clip(act, -1.0, 1.0))
            out = {"obs": obs, "hm": hm, "a": act, "logp": logp, "r": nxt.reward.astype(jnp.float32),
                   "d": nxt.done.astype(jnp.float32), "v": self.value(ts.v, ts, obs, hm),
                   "cell": nxt.info["ended_cell"], "gd": nxt.info["goal_dist"],
                   "trunc": nxt.info["truncation"].astype(jnp.float32)}
            return (nxt, key), out

        (es, key), tr = jax.lax.scan(body, (es, key), None, length=a.unroll)
        last_v = self.value(ts.v, ts, get_obs(es.obs), get_hmap(es.obs))

        def gae(nxt, xs):
            r, d, v, v_next = xs
            delta = r + a.gamma * (1 - d) * v_next - v
            adv = delta + a.gamma * a.lam * (1 - d) * nxt
            return adv, adv

        v_next = jnp.concatenate([tr["v"][1:], last_v[None]], 0)
        _, adv = jax.lax.scan(gae, jnp.zeros_like(last_v), (tr["r"], tr["d"], tr["v"], v_next), reverse=True)
        flat = {k: tr[k].reshape(-1, *tr[k].shape[2:]) for k in ("obs", "hm", "a", "logp")}
        flat["adv"], flat["ret"] = adv.reshape(-1), (adv + tr["v"]).reshape(-1)
        n = flat["adv"].shape[0]
        mb = n // a.minibatches

        def epoch(carry, k):
            params, opt = carry
            perm = jax.random.permutation(k, n)[: mb * a.minibatches].reshape(a.minibatches, mb)

            def step(carry, idx):
                params, opt = carry
                (_, m), g = jax.value_and_grad(self.loss, has_aux=True)(params, ts, {x: y[idx] for x, y in flat.items()})
                upd, opt = self.tx.update(g, opt, params)
                return (optax.apply_updates(params, upd), opt), m

            return jax.lax.scan(step, (params, opt), perm)

        key, k = jax.random.split(key)
        ((pi, v), opt), m = jax.lax.scan(epoch, ((ts.pi, ts.v), ts.opt), jax.random.split(k, a.epochs))
        # running observation statistics (parallel Welford update over this batch)
        o = flat["obs"]
        bm, bv, bc = o.mean(0), o.var(0), o.shape[0]
        tot = ts.count + bc
        d = bm - ts.mean
        mean = ts.mean + d * bc / tot
        var = (ts.var * ts.count + bv * bc + d**2 * ts.count * bc / tot) / tot
        ts = ts.replace(pi=pi, v=v, opt=opt, mean=mean, var=var, count=tot)
        info = {"reward": jnp.mean(tr["r"]), "done": jnp.mean(tr["d"]), **jax.tree_util.tree_map(jnp.mean, m),
                "cell": tr["cell"], "d": tr["d"], "trunc": tr["trunc"], "gd": tr["gd"]}
        return ts, es, key, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="tiles")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--run-name", default="ppo")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--unroll", type=int, default=24)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-goal", action="store_true", help="command-tracking policy (use with --set env.cmd_mode=1)")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=256)
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args(argv)

    from jpw.curriculum import SuccessGuidedSampler
    from jpw.eval import evaluate

    cfg = build_config(args.preset, args.set)
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"JAX {jax.__version__} | devices={jax.devices()}", flush=True)
    env = make_env(cfg.env)
    n = cfg.env.num_envs
    key = jax.random.PRNGKey(args.seed)
    key, k_env, k_init = jax.random.split(key, 3)
    es = jax.jit(env.reset)(jax.random.split(k_env, n))
    spec = get_spec(es, env.action_size)
    ppo = PPO(spec, args)
    ts = ppo.init(k_init)
    grid, e = env.unwrapped._grid, cfg.env
    sampler = SuccessGuidedSampler(grid.num_levels, grid.types, grid.prior(), e.sgs_window, e.sgs_target, e.sgs_kappa,
                                   e.sgs_temperature, neighbor=e.sgs_neighbor)

    def set_weights(es, w):
        return es.replace(info={**es.info, "cur_w": jnp.broadcast_to(jnp.asarray(w, jnp.float32), (n, len(w)))})

    es = set_weights(es, sampler.weights())
    step = jax.jit(lambda ts, es, key: ppo.iteration(env, ts, es, key), donate_argnums=(0,))
    best, t0, env_steps = -1.0, time.time(), 0

    def save(tag, it):
        with open(os.path.join(run_dir, f"ckpt_{tag}.pkl"), "wb") as f:
            pickle.dump({"it": it, "env_steps": env_steps, "ts": jax.device_get(ts), "cfg": cfg.to_dict()}, f)

    def run_eval(it, episodes, seed):
        ecfg = copy.deepcopy(cfg)
        ecfg.env.num_envs, ecfg.env.domain_randomization, ecfg.env.hmap_noise = 256, False, 0.0
        return evaluate(ecfg, ppo, ts, spec, episodes, seed=seed)

    for it in range(args.iters):
        ts, es, key, info = step(ts, es, key)
        env_steps += args.unroll * n
        cell, d, tr, gd = (np.asarray(x) for x in jax.device_get((info["cell"], info["d"], info["trunc"], info["gd"])))
        fin = d > 0
        if cfg.env.curriculum:  # env.curriculum=false: tile weights stay at the fixed prior
            sampler.update(cell[fin].astype(np.int64), (tr[fin] > 0) & (gd[fin] < 0.5))
            es = set_weights(es, sampler.weights())
        if it % args.log_every == 0 or it == args.iters - 1:
            print(f"[it {it} steps {env_steps}] reward/step={float(info['reward']):.4f} done={float(info['done']):.4f} "
                  f"pg={float(info['pg']):.4f} vf={float(info['vf']):.3f} std={float(info['std']):.3f} "
                  f"sps={env_steps / (time.time() - t0):.0f}", flush=True)
        if cfg.env.cmd_mode and it % args.eval_every == 0:   # tracker: per-terrain-type failure rate instead of goal success
            ty = cell % len(grid.types)
            tr_f = np.asarray(jax.device_get(info["trunc"])) > 0
            fail = (d > 0) & ~tr_f
            print("TYPES it=%d " % it + "  ".join(f"{t}={fail[ty == k].mean():.4f}" for k, t in enumerate(grid.types)), flush=True)
        elif args.eval_every and it > 0 and it % args.eval_every == 0:
            res = run_eval(it, args.eval_episodes, it)
            s = res["goal_success_rate"]
            print(f"EVAL it={it} success={s:.3f} return={res['return']:.1f} (best {max(best, s):.3f})", flush=True)
            if s > best:
                best = s
                save("best", it)
    save("final", args.iters - 1)
    if cfg.env.cmd_mode:
        return
    res = run_eval(args.iters, 1024, 1234)
    by_type = "  ".join(f"{k}={s / max(c, 1):.2f}" for k, (c, s) in res["by_type"].items())
    print(f"FINAL success={res['goal_success_rate']:.3f} return={res['return']:.1f} TYPES {by_type}", flush=True)


if __name__ == "__main__":
    main()
