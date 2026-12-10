"""Evaluate a velocity-command tracker (jpw.ppo --no-goal, env.cmd_mode=1): per terrain type, hold a fixed command and
report survival and the achieved forward speed / yaw rate.

  python -m jpw.tracker_eval --ckpt runs/tracker_velcmd_seed0/ckpt_final.pkl --level 3 --cmd 0.6 0.0 0.0
"""
from __future__ import annotations

import argparse
import copy
import pickle
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from jpw import goal_task as gt
from jpw.config import build_config
from jpw.envs import get_hmap, get_obs, get_spec, make_env
from jpw.ppo import PPO


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--cmd", type=float, nargs=3, default=[0.6, 0.0, 0.0])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--n", type=int, default=128, help="envs per terrain type")
    args = p.parse_args(argv)

    class _Unpickler(pickle.Unpickler):   # jpw.ppo checkpoints are written while it runs as __main__
        def find_class(self, module, name):
            return super().find_class("jpw.ppo" if module == "__main__" else module, name)

    with open(args.ckpt, "rb") as f:
        ck = _Unpickler(f).load()
    cfg = build_config("tiles", [])
    cfg.env.cmd_mode, cfg.env.curriculum = 1, False
    cfg.env.num_envs = args.n
    env = make_env(cfg.env)
    grid = env.unwrapped._grid
    types = list(grid.types)
    nt, n = len(types), args.n
    ppo = PPO(SimpleNamespace(act_dim=12), SimpleNamespace(no_goal=True, lr=3e-4))
    ts = jax.device_put(ck["ts"])
    cmd = jnp.asarray(args.cmd, jnp.float32)

    @jax.jit
    def run(key, cell):
        keys = jax.vmap(lambda k, c: jnp.concatenate([k, c[None].astype(k.dtype)]))(jax.random.split(key, n), cell)
        es = env.reset(keys)
        alive, failed = jnp.ones(n), jnp.zeros(n)
        vx_sum, wz_sum, cnt = jnp.zeros(n), jnp.zeros(n), jnp.zeros(n)

        def body(carry, _):
            es, alive, failed, vx_sum, wz_sum, cnt = carry
            info = {**es.info, "command": jnp.broadcast_to(cmd, (n, 3)),
                    "steps_until_next_cmd": jnp.full((n,), 10 ** 6, jnp.int32)}
            es = es.replace(info=info)
            a = ppo.act(ts, get_obs(es.obs), None, get_hmap(es.obs), deterministic=True)
            es = env.step(es, a)
            q, qd = es.data.qpos, es.data.qvel
            yaw = gt.yaw_from_quat(q[:, 3:7])
            vx = qd[:, 0] * jnp.cos(yaw) + qd[:, 1] * jnp.sin(yaw)
            alive_next = alive * (1.0 - (es.done > 0).astype(jnp.float32))
            failed = jnp.maximum(failed, alive * (es.info["why"][:, :3].max(-1) > 0).astype(jnp.float32))   # tilt / belly / fell
            vx_sum += vx * alive
            wz_sum += qd[:, 5] * alive
            cnt += alive
            return (es, alive_next, failed, vx_sum, wz_sum, cnt), None

        (es, alive, failed, vx_sum, wz_sum, cnt), _ = jax.lax.scan(
            body, (es, alive, failed, vx_sum, wz_sum, cnt), None, length=args.steps)
        return failed, vx_sum / jnp.maximum(cnt, 1.0), wz_sum / jnp.maximum(cnt, 1.0)

    print(f"command {args.cmd}  level {args.level}  steps {args.steps}")
    for k, t in enumerate(types):
        cell = jnp.full((n,), args.level * nt + k, jnp.int32)
        failed, vx, wz = (np.asarray(x) for x in run(jax.random.PRNGKey(k), cell))
        print(f"{t:12s} fall_rate={failed.mean():.2f} vx={vx.mean():+.2f} (cmd {args.cmd[0]:+.2f}) wz={wz.mean():+.2f} "
              f"(cmd {args.cmd[2]:+.2f})", flush=True)


if __name__ == "__main__":
    main()
