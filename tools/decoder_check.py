"""Decoder check for a decoded-input (ac.state_input + ac.decoded_only) checkpoint, no training.

Plays one full episode per env with the deterministic actor (as jpw.eval does, uniform over tiles) and, on every live step, compares
  - the decoded state decode(encode(obs)) with the exact state, per state group, in nominal-error units (go1_state.NOM; 1 = the
    loss's nominal error), overall and per tile type;
  - the actor's action with the decoded input vs with the exact input on the same state (RMS difference in action units [-1, 1]).
If the action difference is small, decoding error is not what separates D2 from the exact-state arm L2.

  python tools/decoder_check.py --ckpt /marimo/runs/<run>/ckpt_final.pkl --num-envs 256 --set env.terrain_seed=1
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint
from jpw import go1_state as gs
from jpw.config import apply_overrides
from jpw.envs import get_hmap, get_obs, make_env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)

    cfg, spec, agent, ts, meta = checkpoint.load(args.ckpt)
    if not cfg.ac.state_input:
        raise SystemExit("needs a state_input checkpoint (the actor must read the physical-state vector)")
    cfg.env.num_envs, cfg.env.domain_randomization, cfg.env.hmap_noise = args.num_envs, False, 0.0
    apply_overrides(cfg, args.set)
    env = make_env(cfg.env)
    n, grid = cfg.env.num_envs, env.unwrapped._grid
    nt, n_cells = len(grid.types), grid.num_cells
    w = jnp.full((n_cells,), 1.0 / n_cells)
    nom, sd = jnp.asarray(gs.NOM), jnp.asarray(gs.SD)
    actor_p = ts.actor_ema if cfg.ac.ema > 0 else ts.actor

    @jax.jit
    def step(state, alive):
        obs, hm, aux = get_obs(state.obs), get_hmap(state.obs), state.info["aux"].astype(jnp.float32)
        z = agent.encode(ts.wm, obs, hm)
        dec = agent.decode_phys(ts.wm, z)                                   # raw units
        exact = gs.phys_targets(obs[..., :gs.OBS_DIM], aux)
        e2 = ((dec - exact) / nom) ** 2                                     # [n, P]
        tail = [obs[..., 81:93], obs[..., gs.CONTACT]]
        ext = agent.ext_features(obs, hm)
        # the policy-input path (ac.mask_feet_z zeroes the absolute foot heights for both)
        a_dec = jnp.tanh(agent.actor.apply(actor_p, jnp.concatenate([agent._mask_fz(dec / sd)] + tail + [ext], -1))[0])
        a_ex = jnp.tanh(agent.actor.apply(actor_p, jnp.concatenate([agent._mask_fz(exact / sd)] + tail + [ext], -1))[0])
        da2 = jnp.mean((a_dec - a_ex) ** 2, -1)                             # [n]
        nxt = env.step(state, a_dec)
        m = alive.astype(jnp.float32)
        tile = state.info["cell"] % nt
        return nxt, alive & ~(nxt.done > 0), m, e2, da2, tile

    reset = jax.jit(env.reset)
    key = jax.random.PRNGKey(args.seed)
    k_env, k_cell = jax.random.split(key)
    cells = jax.random.categorical(k_cell, jnp.log(w), shape=(n,)).astype(jnp.uint32)
    keys = jax.random.split(k_env, n)
    state = reset(jnp.concatenate([keys, cells[:, None].astype(keys.dtype)], -1))
    state = state.replace(info={**state.info, "cur_w": jnp.broadcast_to(w, (n, n_cells))})
    alive = jnp.ones(n, bool)
    sum_e2, cnt, sum_da2 = np.zeros(gs.PHYS_DIM), 0.0, 0.0
    t_e2, t_cnt, t_da2 = np.zeros((nt, gs.PHYS_DIM)), np.zeros(nt), np.zeros(nt)
    for _ in range(cfg.env.episode_length):
        state, alive_n, m, e2, da2, tile = step(state, alive)
        m, e2, da2, tile = map(np.asarray, (m, e2, da2, tile))
        sum_e2 += (m[:, None] * e2).sum(0); cnt += m.sum(); sum_da2 += (m * da2).sum()
        np.add.at(t_e2, tile, m[:, None] * e2); np.add.at(t_cnt, tile, m); np.add.at(t_da2, tile, m * da2)
        alive = alive_n
        if not bool(alive.any()):
            break

    def groups(v, c):
        return "  ".join(f"{name}={np.sqrt(v[gs.OFFS[i]:gs.OFFS[i + 1]].sum() / (max(c, 1) * (gs.OFFS[i + 1] - gs.OFFS[i]))):.2f}"
                         for i, name in enumerate(gs.NAMES))

    print(f"loaded {args.ckpt} (it={meta['it']}) steps={int(cnt)}")
    print(f"DECODE  rms error in nominal units (1 = loss nominal), all live steps: {groups(sum_e2, cnt)}")
    print(f"ACTION  rms |a(decoded input) - a(exact input)| = {np.sqrt(sum_da2 / max(cnt, 1)):.4f} (actions in [-1, 1]; collection noise std 0.1)")
    for j, name in enumerate(grid.types):
        print(f"TILE {name:12s} n={int(t_cnt[j]):6d}  action_rms={np.sqrt(t_da2[j] / max(t_cnt[j], 1)):.4f}  {groups(t_e2[j], t_cnt[j])}")


if __name__ == "__main__":
    main()
