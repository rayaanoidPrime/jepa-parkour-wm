"""Train a JEPA world model and a terrain-grounded policy inside it on Go1Tiles.

Each iteration:
  1. collect `collect_steps` steps from every simulator env with the current policy,
  2. append them to the on-device replay buffer,
  3. take `wm_updates` JEPA world-model steps and `ac_updates` imagination actor-critic steps,
  4. feed the finished episodes to the success-guided curriculum, which re-weights the tiles.

Usage:
  python -m jpw.train --preset tiles_smoke                # short check on real MJX envs
  python -m jpw.train --preset tiles --set train.num_devices=2 env.num_envs=2048 wm.batch=1024 ac.batch=2048
  python -m jpw.train --preset tiles --set train.resume=runs/x/ckpt_0001000.pkl        # continue a run
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint, replay
from jpw.mimic import make_agent
from jpw.collect import make_collect
from jpw.config import build_config
from jpw.curriculum import SuccessGuidedSampler
from jpw.envs import get_spec, make_env
from jpw.parallel import Parallel, replica_diff


def _check_spec(what: str, got, want) -> None:
    if got != want:
        raise ValueError(f"{what} was made for {got}, but this env produces {want}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--run-name", default=None)
    args = p.parse_args(argv)

    from jpw.tracking import Tracker  # after arg parsing so --help doesn't need wandb

    cfg = build_config(args.preset, args.set)
    t = cfg.train
    job = os.environ.get("SLURM_JOB_ID", "local")
    run_name = args.run_name or f"{cfg.env.name}-s{t.seed}-{job}"
    run_dir = os.path.join(t.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"JAX {jax.__version__} | backend={jax.default_backend()} | devices={jax.devices()}", flush=True)
    tracker = Tracker(cfg, run_name, run_dir)

    env = make_env(cfg.env)
    n = cfg.env.num_envs
    par = None
    if t.num_devices != 1:
        par = Parallel(t.num_devices)
        par.check(n, cfg.wm.batch, cfg.ac.batch)
        print(f"data parallel over {par.n} devices: {n // par.n} envs, wm.batch={cfg.wm.batch // par.n}, "
              f"ac.batch={cfg.ac.batch // par.n} per device", flush=True)
    key = jax.random.PRNGKey(t.seed)
    key, k_env, k_agent = jax.random.split(key, 3)
    env_keys = jax.random.split(k_env, n)
    env_state = par.reset_env(env, env_keys, n) if par else jax.jit(env.reset)(env_keys)
    spec = get_spec(env_state, env.action_size)
    print(f"env={cfg.env.name} num_envs={n} spec={spec}", flush=True)

    agent = make_agent(cfg, spec)
    base_env = env.unwrapped
    agent.bind(base_env)
    ts = agent.init(k_agent)
    start_it, env_steps = 0, 0
    if t.resume:
        _, ck_spec, _, ts, meta = checkpoint.load(t.resume)
        _check_spec(f"checkpoint {t.resume}", ck_spec, spec)
        start_it, env_steps = meta["it"] + 1, meta["env_steps"]
        print(f"resumed from {t.resume} (it={meta['it']}, env_steps={env_steps})", flush=True)
    if par:
        ts = par.replicate(ts)

    seq_len = cfg.wm.pred_horizon + 1
    if par:
        rb, rb_sh = par.init_replay(t.replay_capacity, n, spec)
    else:
        rb = replay.init(t.replay_capacity, n, spec)
        if cfg.wm.bank_frac > 0:   # persistent per-terrain failure bank (windows of the world-model sequence length)
            nt = len(base_env._grid.types)
            key, k_bank = jax.random.split(key)
            rb = rb.replace(bank=replay.init_bank(rb.data, cfg.wm.bank_per_type, seq_len, nt, k_bank))
            print(f"failure bank: {nt} terrain types x {cfg.wm.bank_per_type} windows of {seq_len} steps", flush=True)
    if par and cfg.wm.bank_frac > 0:
        raise ValueError("wm.bank_frac is not supported with multi-device replay (jpw.parallel)")
    filled = 0

    sampler = None
    if cfg.env.curriculum:
        grid = base_env._grid
        e = cfg.env
        sampler = SuccessGuidedSampler(grid.num_levels, grid.types, grid.prior(), e.sgs_window, e.sgs_target,
                                       e.sgs_kappa, e.sgs_temperature, neighbor=e.sgs_neighbor,
                                       uniform_mix=e.sgs_uniform_mix)

        def set_weights(es, w):  # per-env copy of the curriculum weights, read by FreshAutoReset at every respawn
            cur = jnp.broadcast_to(jnp.asarray(w, jnp.float32), (n, len(w)))
            cur = par.put_env(cur) if par else cur
            return es.replace(info={**es.info, "cur_w": cur})

        env_state = set_weights(env_state, sampler.weights())

    collect = make_collect(env, agent, t.collect_steps, par=par)
    if par:
        add = par.make_add(rb_sh)
        update = par.make_learner(agent, rb)
    else:
        add = jax.jit(replay.add_chunk, donate_argnums=(0,))
        update = jax.jit(agent.update, donate_argnums=(0,))

    if cfg.wm.reset_every > 0:
        if par:
            raise ValueError("wm.reset_every is not supported with multi-device training (jpw.parallel)")
        shrink = jax.jit(lambda ts_, k_: agent.shrink_perturb_wm(ts_, k_, cfg.wm.reset_alpha))
    ep_ret = jnp.zeros((n,), jnp.float32)
    if par:
        ep_ret = par.put_env(ep_ret)
    ep_sum, ep_cnt = 0.0, 0.0
    window_steps, window_t0 = 0, time.time()
    last_m: dict = {}

    def save_ckpt(it: int, tag: str) -> None:
        path = os.path.join(run_dir, f"ckpt_{tag}.pkl")
        checkpoint.save(path, cfg, spec, ts, it, env_steps)
        print(f"saved {path}", flush=True)

    best_succ = -1.0

    def eval_best(it: int) -> None:
        nonlocal best_succ
        from jpw.eval import evaluate
        ecfg = copy.deepcopy(cfg)
        ecfg.env.num_envs, ecfg.env.domain_randomization, ecfg.env.hmap_noise = 256, False, 0.0
        res = evaluate(ecfg, agent, ts, spec, t.eval_episodes, seed=it)
        succ = res["goal_success_rate"]
        tracker.log({"eval/success": succ, "eval/return": res["return"], "eval/best": max(best_succ, succ)},
                    step=env_steps)
        print(f"EVAL it={it} success={succ:.3f} return={res['return']:.1f} (best {max(best_succ, succ):.3f})", flush=True)
        if succ > best_succ:
            best_succ = succ
            save_ckpt(it, "best")

    last_it = start_it - 1
    for it in range(start_it, t.iters):
        last_it = it
        env_state, key, ep_ret, out = collect(ts, env_state, key, ep_ret)
        if sampler is not None:
            cell, done, trunc, gd = (np.asarray(x) for x in jax.device_get(
                (out["ep_cell"], out["done"], out["trunc"], out["ep_gd"])))
            fin = done > 0
            sampler.update(cell[fin].astype(np.int64), (trunc[fin] > 0) & (gd[fin] < 0.5))
            env_state = set_weights(env_state, sampler.weights())
        rb = add(rb, {k: v for k, v in out.items() if k in replay.FIELDS or k == "ep_cell"})
        filled = min(filled + t.collect_steps, t.replay_capacity)
        env_steps += t.collect_steps * n
        window_steps += t.collect_steps * n

        if it >= t.warmup_iters and filled >= seq_len:
            key, k = jax.random.split(key)
            if cfg.ac.anchor_coef > 0 and it < cfg.ac.anchor_start:   # anchor follows the actor until anchor_start
                ts = ts.replace(actor_anchor=jax.tree_util.tree_map(jnp.copy, ts.actor))
            ts, last_m = update(ts, rb, k)
            if cfg.wm.reset_every > 0 and it > t.warmup_iters and it % cfg.wm.reset_every == 0:
                key, k_r = jax.random.split(key)
                ts = shrink(ts, k_r)
                print(f"wm shrink-and-perturb at it={it} (alpha={cfg.wm.reset_alpha})", flush=True)

        ep_sum += float(jnp.sum(out["fin_sum"]))
        ep_cnt += float(jnp.sum(out["fin_cnt"]))

        if it % t.log_every == 0 or it == t.iters - 1:
            jax.block_until_ready(ts.wm)
            dt = time.time() - window_t0
            m = {k: v for k, v in jax.device_get(last_m).items()}
            m.update({
                "env/reward_per_step": float(jnp.mean(out["rew"])),
                "env/done_rate": float(jnp.mean(out["done"])),
                "env/episodes": ep_cnt,
                "perf/env_sps": window_steps / max(dt, 1e-6),
                "perf/iter": it,
            })
            if ep_cnt > 0:
                m["env/ep_return"] = ep_sum / ep_cnt
            if sampler is not None:
                m.update(sampler.log_dict())
            tracker.log(m, step=env_steps)
            ep_sum, ep_cnt, window_steps, window_t0 = 0.0, 0.0, 0, time.time()

        if t.ckpt_every and it > 0 and it % t.ckpt_every == 0:
            save_ckpt(it, "latest" if t.ckpt_overwrite else f"{it:07d}")
        if t.eval_every and par is None and it > t.warmup_iters and it % t.eval_every == 0:
            eval_best(it)

    if t.ckpt_every and last_it >= start_it:
        save_ckpt(last_it, "final")
    if par and last_it >= start_it:
        print(f"replica sync check: max param diff across devices = {replica_diff(ts):.3g}", flush=True)
    tracker.finish()
    return ts


if __name__ == "__main__":
    main()
