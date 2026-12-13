"""Evaluate a checkpoint on Go1Tiles with the EMA actor (if the run used ac.ema > 0), deterministically.

  python -m jpw.eval --ckpt runs/<run>/ckpt_final.pkl --episodes 256
  python -m jpw.eval --ckpt ... --types stones gap --levels 0 1        # only some tile types / difficulty levels
  python -m jpw.eval --ckpt ... --set env.domain_randomization=true env.hmap_noise=0.02

Every env plays exactly ONE full episode per round (rounds = ceil(episodes / num_envs)); later episodes of an env
are not counted. (Counting episodes as they finish is biased: early failures respawn and fail again, so the first
`episodes` finished episodes are mostly short failures and successes, which need the full time limit, never get counted.)

Tiles are drawn so that every (type, level) is evaluated equally often (the curriculum weights and the training
prior are ignored), or only the chosen types / levels. Evaluation defaults to no domain randomisation and no heightmap noise; pass --set to stress it.

Prints: EVAL (return, length, final distance to the goal, success = within 0.5 m at the time limit, timeout share),
ENDED-BY (which termination condition held when episodes ended), TYPES and LEVELS (success per tile type / level
with the episode count in brackets).
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint
from jpw.config import apply_overrides
from jpw.envs import get_hmap, get_obs, get_spec, make_env

WHY = ("tilt", "belly", "fell", "left_tile", "base_done")


def evaluate(cfg, agent, ts, spec, episodes: int, seed: int = 0, only_types=None, only_levels=None) -> dict:
    env = make_env(cfg.env)
    n = cfg.env.num_envs
    grid = env.unwrapped._grid
    n_cells, nt = grid.num_cells, len(grid.types)
    sel = np.ones((grid.num_levels, nt), np.float32)
    if only_types:
        sel *= np.asarray([[t in only_types for t in grid.types]], np.float32)
    if only_levels is not None:
        sel *= np.asarray([[lv in only_levels] for lv in range(grid.num_levels)], np.float32)
    w = jnp.asarray((sel / sel.sum()).reshape(-1))
    if hasattr(agent, "bind") and getattr(agent, "task", 1) is None:   # the MPPI planner needs the goal reward / heightmap lookup
        agent.bind(env.unwrapped)
    reset = jax.jit(env.reset)

    @jax.jit
    def step(ts, state, ret, length, alive):  # ts is an argument, not a closure constant
        a = agent.act(ts, get_obs(state.obs), None, get_hmap(state.obs), deterministic=True, ema=cfg.ac.ema > 0,
                      aux=state.info["aux"].astype(jnp.float32))
        nxt = env.step(state, a)
        done = (nxt.done > 0) & alive                 # only an env's first episode of the round counts
        ret = ret + nxt.reward
        length = length + 1
        gd, trunc = nxt.info["goal_dist"], nxt.info["truncation"] > 0  # success = reached (< 0.5 m) at the time limit
        ok = done & trunc & (gd < 0.5)
        stats = jnp.stack([jnp.sum(jnp.where(done, ret, 0.0)), jnp.sum(jnp.where(done, length, 0)),
                           jnp.sum(done), jnp.sum(jnp.where(done, gd, 0.0)), jnp.sum(ok), jnp.sum(done & trunc)])
        why = jnp.sum(nxt.info["why"] * done[:, None].astype(jnp.float32), 0)
        cell_n = jnp.zeros(n_cells).at[nxt.info["ended_cell"]].add(done.astype(jnp.float32))
        cell_s = jnp.zeros(n_cells).at[nxt.info["ended_cell"]].add(ok.astype(jnp.float32))
        return (nxt, ret, length, alive & ~done), stats, cell_n, cell_s, why

    cell_n, cell_s, why_tot, tot = np.zeros(n_cells), np.zeros(n_cells), np.zeros(5), np.zeros(6)
    key = jax.random.PRNGKey(seed)
    for _ in range(-(-episodes // n)):
        key, k_env, k_cell = jax.random.split(key, 3)
        # the first episode of every env starts on a tile drawn from `w` (the reset key carries the tile as a third column)
        keys = jax.random.split(k_env, n)
        cells = jax.random.categorical(k_cell, jnp.log(w + 1e-12), shape=(n,)).astype(keys.dtype)
        state = reset(jnp.concatenate([keys, cells[:, None]], -1))
        got = get_spec(state, env.action_size)
        if got != spec:
            raise ValueError(f"checkpoint was made for {spec}, but this env produces {got}")
        state = state.replace(info={**state.info, "cur_w": jnp.broadcast_to(w, (n, n_cells))})
        carry = (state, jnp.zeros(n), jnp.zeros(n, jnp.int32), jnp.ones(n, bool))
        for _ in range(cfg.env.episode_length + 1):   # every episode ends by the time limit
            carry, stats, c_n, c_s, why = step(ts, *carry)
            tot += np.asarray(stats)
            cell_n += np.asarray(c_n)
            cell_s += np.asarray(c_s)
            why_tot += np.asarray(why)
            if not bool(carry[3].any()):
                break
    ret, length, count, dist, success, n_trunc = tot
    c = max(count, 1)
    by_type = {name: (float(cell_n.reshape(-1, nt)[:, j].sum()), float(cell_s.reshape(-1, nt)[:, j].sum()))
               for j, name in enumerate(grid.types)}
    by_level = [(float(cell_n.reshape(-1, nt)[i].sum()), float(cell_s.reshape(-1, nt)[i].sum()))
                for i in range(grid.num_levels)]
    return {"episodes": int(count), "return": ret / c, "length": length / c, "final_dist_m": dist / c,
            "goal_success_rate": success / c, "timeout_frac": n_trunc / c,
            "why": why_tot, "by_type": by_type, "by_level": by_level}


def load_any(path: str):
    """(cfg, spec, agent, ts, meta) from a jpw.train checkpoint (jpw.checkpoint) or a jpw.ppo checkpoint (a plain pickle of
    {it, env_steps, ts: PPOState, cfg}; the PPO policy reads the noisy proprio, goal features and heightmap)."""
    import pickle

    class _Unpickler(pickle.Unpickler):  # jpw.ppo runs as `python -m jpw.ppo`, so its classes were pickled as __main__.X
        def find_class(self, module, name):
            if module == "__main__":
                module = "jpw.ppo"
            return super().find_class(module, name)

    with open(path, "rb") as f:
        blob = _Unpickler(f).load()
    if "version" in blob:
        return checkpoint.load(path)
    from types import SimpleNamespace

    from jpw import go1_state
    from jpw.config import Config
    from jpw.ppo import PPO
    from jpw.spec import Spec

    cfg = Config.from_dict(blob["cfg"])
    spec = Spec(obs_dim=go1_state.GOAL_OBS_DIM, act_dim=12, hmap_shape=(12, 8), contact_dim=4, aux_dim=19)
    cfg.ac.ema = 0.0  # PPO has no EMA actor
    agent = PPO(spec, SimpleNamespace(lr=3e-4, no_goal=False))
    return cfg, spec, agent, blob["ts"], {"it": blob["it"], "env_steps": blob["env_steps"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--types", nargs="*", default=None, help="evaluate only these terrain types")
    p.add_argument("--levels", nargs="*", type=int, default=None, help="evaluate only these difficulty levels")
    args = p.parse_args(argv)

    cfg, spec, agent, ts, meta = load_any(args.ckpt)
    cfg.env.num_envs = args.num_envs
    cfg.env.domain_randomization = False
    cfg.env.hmap_noise = 0.0
    apply_overrides(cfg, args.set)
    print(f"loaded {args.ckpt} (it={meta['it']}, env_steps={meta['env_steps']})", flush=True)
    res = evaluate(cfg, agent, ts, spec, args.episodes, args.seed, args.types, args.levels)
    by_type, by_level, why = res.pop("by_type"), res.pop("by_level"), res.pop("why")
    print("EVAL " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))
    print("ENDED-BY (share of episodes whose termination condition held; timeouts excluded) " +
          "  ".join(f"{k}={x / max(res['episodes'], 1):.2f}" for k, x in zip(WHY, why)))
    print("TYPES  " + "  ".join(f"{k}={s / max(n_, 1):.2f}({int(n_)})" for k, (n_, s) in by_type.items()))
    print("LEVELS " + "  ".join(f"L{i}={s / max(n_, 1):.2f}({int(n_)})" for i, (n_, s) in enumerate(by_level)))
    return {**res, "by_type": by_type, "by_level": by_level, "why": why}


if __name__ == "__main__":
    main()
