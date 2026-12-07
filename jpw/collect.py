"""Jitted rollout collection."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jpw.agent import Agent
from jpw.envs import get_hmap, get_obs


def make_collect(env, agent: Agent, n_steps: int, par=None):
    """Returns collect(ts, env_state, key, ep_ret) -> (env_state, key, ep_ret, chunk).

    `chunk` is a dict of time-major arrays [n_steps, N, ...] in replay layout, plus per-step finished-episode
    return sums / counts ("fin_sum", "fin_cnt") and, for the curriculum, the tile of every finished episode
    ("ep_cell") and its final goal distance ("ep_gd"). With `par` (a jpw.parallel.Parallel) the envs / outputs
    are kept sharded over the mesh.
    """

    def collect(ts, env_state, key, ep_ret):
        def body(carry, _):
            es, key, ep_ret = carry
            key, k = jax.random.split(key)
            obs = get_obs(es.obs)
            hmap = get_hmap(es.obs)
            a = agent.act(ts, obs, k, hmap, aux=es.info["aux"].astype(jnp.float32))
            nxt = env.step(es, a)
            done = nxt.done.astype(jnp.float32)
            trunc = nxt.info["truncation"].astype(jnp.float32)
            reward = nxt.reward.astype(jnp.float32)
            ep_ret = ep_ret + reward
            fin_sum = jnp.sum(jnp.where(done > 0, ep_ret, 0.0))
            fin_cnt = jnp.sum(done)
            ep_ret = jnp.where(done > 0, 0.0, ep_ret)
            out = {"obs": obs, "act": a, "rew": reward, "done": done, "trunc": trunc, "hmap": hmap,
                   "contact": nxt.info["contact"].astype(jnp.float32), "aux": es.info["aux"].astype(jnp.float32),  # aux: physical state at the time of obs
                   "ep_cell": nxt.info["ended_cell"], "ep_gd": nxt.info["goal_dist"],
                   "fin_sum": fin_sum, "fin_cnt": fin_cnt}
            return (nxt, key, ep_ret), out

        (es, key, ep_ret), out = jax.lax.scan(body, (env_state, key, ep_ret), None, length=n_steps)
        if par is not None:
            n = ep_ret.shape[0]
            es, ep_ret = par.constrain_env((es, ep_ret), n)
            out = par.constrain_time(out)
        return es, key, ep_ret, out

    return jax.jit(collect)
