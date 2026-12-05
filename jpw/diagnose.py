"""Diagnose why success degrades late in imagination training, from saved checkpoints.

  python -m jpw.diagnose --ckpts runs/C1/ckpt_0002500.pkl runs/C1/ckpt_0003000.pkl ... [--episodes 1024]

Per checkpoint it prints
  EVAL     success of the EMA actor on uniformly drawn tiles (`--episodes`, several seeds: separates noise from decline)
  MODEL    open-loop world-model error along the policy's REAL trajectories (teacher-forced with the real actions), in
           nominal-error units of the decoded physical state, at horizons 1/8/32, plus the ensemble disagreement there
  IMAGINE  closed-loop imagination from real start states: imagined vs real reward sum over the same 32 steps (windows
           without a real termination), and imagined survival probability vs the real survival fraction
Exploitation shows up as imagined reward >> real reward and/or survival(imagined) >> survival(real) growing over training.
Supports foot_feat == 0 checkpoints.
"""
from __future__ import annotations

import argparse
import copy

import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint, go1_state
from jpw.collect import make_collect
from jpw.envs import make_env
from jpw.eval import evaluate
from jpw.models import WorldModel


def model_diag(path: str, n: int = 256, T: int = 72, H: int = 32, starts=(0, 8, 16, 24, 32), seed: int = 0):
    cfg, spec, agent, ts, meta = checkpoint.load(path)
    if cfg.wm.foot_feat:
        raise ValueError("model_diag supports foot_feat == 0 only")
    cfg.env.num_envs = n
    env = make_env(cfg.env)
    agent.bind(env.unwrapped)
    agent.cfg.ac.unc_coef = 0.0                      # raw (unpenalised) imagined reward
    grid = env.unwrapped._grid
    nt, nl = len(grid.types), grid.num_levels
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    cells = jax.random.randint(k2, (n,), 0, grid.num_cells).astype(jax.random.split(k1, n).dtype)
    state = jax.jit(env.reset)(jnp.concatenate([jax.random.split(k1, n), cells[:, None]], -1))
    state = state.replace(info={**state.info, "cur_w": jnp.full((n, grid.num_cells), 1.0 / grid.num_cells)})
    collect = make_collect(env, agent, T)
    _, key, _, out = collect(ts, state, key, jnp.zeros(n))
    out = jax.device_get(out)
    obs, act, rew, done, hm, aux = (jnp.asarray(out[k]) for k in ("obs", "act", "rew", "done", "hmap", "aux"))
    tgt = go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux)                 # [T, N, P]
    nom = agent._nom
    res = {k: [] for k in ("err1", "err8", "err32", "unc1", "unc32", "imag", "real", "surv_i", "surv_r", "ens")}
    gt = {}
    grp = {name: [] for name in go1_state.NAMES}
    for t0 in starts:
        alive_k = jnp.cumprod(1.0 - done[t0:t0 + H], 0)                              # alive after step k (done at k kills)
        valid_k = jnp.concatenate([jnp.ones((1, n)), alive_k[:-1]], 0)               # transition k inside the episode
        z0 = agent.encode(ts.wm, obs[t0], hm[t0])

        def body(z, xs):
            a, h = xs
            z1 = agent.wm.apply(ts.wm, z, a, h.reshape(n, -1), method=WorldModel.step)
            ze = agent.wm.apply(ts.wm, z, a, h.reshape(n, -1), method=WorldModel.ens_step) if cfg.wm.ens > 0 else None
            u = jnp.sqrt(jnp.mean(jnp.var(ze, 0), -1) + 1e-8) if ze is not None else jnp.zeros(n)
            return z1, (z1, u)

        _, (zp, u) = jax.lax.scan(body, z0, (act[t0:t0 + H], hm[t0:t0 + H]))
        e = jnp.clip((agent.decode_phys(ts.wm, zp) - tgt[t0 + 1:t0 + H + 1]) / nom, -10, 10)   # [H, N, P]
        mean = lambda x, m: float(jnp.sum(m * x) / jnp.maximum(m.sum(), 1.0))
        tot = jnp.sqrt(jnp.mean(e ** 2, -1))
        for k, name in ((0, "err1"), (7, "err8"), (H - 1, "err32")):
            res[name].append(mean(tot[k], valid_k[k]))
        res["unc1"].append(mean(u[0], valid_k[0])); res["unc32"].append(mean(u[H - 1], valid_k[H - 1]))
        for i, name in enumerate(go1_state.NAMES):
            sl = e[H - 1, :, go1_state.OFFS[i]:go1_state.OFFS[i + 1]]
            grp[name].append(mean(jnp.sqrt(jnp.mean(sl ** 2, -1)), valid_k[H - 1]))
        key, k = jax.random.split(key)
        zs, zl, rs, cs, *_ = agent._rollout(ts, ts.actor, z0, obs[t0], aux[t0], jax.random.split(k, H))
        if t0 == starts[0]:                                 # per-sample gradient of the imagined return w.r.t. z0
            for Hg in (8, 32):
                kk = jax.random.split(k, Hg)
                disc = 0.99 ** jnp.arange(Hg)[:, None]

                def ret(z):
                    _, _, r_, *_ = agent._rollout(ts, ts.actor, z, obs[t0], aux[t0], kk)
                    return jnp.sum(disc * r_)

                gn = jnp.sqrt(jnp.sum(jax.grad(ret)(z0) ** 2, -1))
                q = np.asarray(jnp.percentile(gn, jnp.array([50.0, 90.0, 99.0, 99.9])))
                res[f"gt{Hg}"] = [float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(gn.max()), float(jnp.mean(gn))]
        surv_i = jnp.prod(cs, 0)
        ok = alive_k[-1] > 0                                                         # real episode survived all H steps
        real = jnp.sum(rew[t0:t0 + H], 0)
        res["imag"].append(float(jnp.sum(jnp.where(ok, rs.sum(0), 0)) / jnp.maximum(ok.sum(), 1)))
        res["real"].append(float(jnp.sum(jnp.where(ok, real, 0)) / jnp.maximum(ok.sum(), 1)))
        res["surv_i"].append(float(surv_i.mean())); res["surv_r"].append(float(ok.mean()))
    gt = {k: res.pop(k) for k in list(res) if k.startswith("gt")}
    r = {k: float(np.mean(v)) for k, v in res.items() if v}
    r["gt"] = gt
    g = {k: float(np.mean(v)) for k, v in grp.items()}
    return meta, r, g


def eval_diag(path: str, episodes: int, seeds=(0, 1)):
    cfg, spec, agent, ts, meta = checkpoint.load(path)
    ecfg = copy.deepcopy(cfg)
    ecfg.env.num_envs, ecfg.env.domain_randomization, ecfg.env.hmap_noise = 512, False, 0.0
    vals, bt, bl = [], {}, None
    for s in seeds:
        res = evaluate(ecfg, agent, ts, spec, episodes, seed=1000 + s)
        vals.append(res["goal_success_rate"])
        for k, (n_, ok) in res["by_type"].items():
            a, b = bt.get(k, (0.0, 0.0)); bt[k] = (a + n_, b + ok)
        lv = res["by_level"]
        bl = lv if bl is None else [(a + n_, b + ok) for (a, b), (n_, ok) in zip(bl, lv)]
    return meta, vals, (bt, bl)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args(argv)
    for path in args.ckpts:
        if not args.no_eval:
            meta, vals, (bt, bl) = eval_diag(path, args.episodes)
            print(f"EVAL    {path} it={meta['it']} success={[round(float(v), 3) for v in vals]} mean={np.mean(vals):.3f}", flush=True)
            print("TYPES   it=%d " % meta["it"] + " ".join(f"{k}={ok / max(n_, 1):.2f}" for k, (n_, ok) in bt.items()), flush=True)
            print("LEVELS  it=%d " % meta["it"] + " ".join(f"L{i}={ok / max(n_, 1):.2f}" for i, (n_, ok) in enumerate(bl)), flush=True)
        meta, r, g = model_diag(path)
        print(f"MODEL   it={meta['it']} err@1={r['err1']:.3f} err@8={r['err8']:.3f} err@32={r['err32']:.3f} "
              f"unc@1={r['unc1']:.3f} unc@32={r['unc32']:.3f}", flush=True)
        for hk, q in r.get("gt", {}).items():
            print(f"GRADTAIL it={meta['it']} {hk}: |dR/dz0| median={q[0]:.3g} p90={q[1]:.3g} p99={q[2]:.3g} p99.9={q[3]:.3g} max={q[4]:.3g} "
                  f"mean={q[5]:.3g} tail(p99.9/median)={q[3] / max(q[0], 1e-12):.1f}", flush=True)
        print("        err@32 by group: " + " ".join(f"{k}={v:.2f}" for k, v in g.items()), flush=True)
        print(f"IMAGINE it={meta['it']} imag_reward_sum={r['imag']:.2f} real_reward_sum={r['real']:.2f} "
              f"imag/real={r['imag'] / max(abs(r['real']), 1e-6):.2f} survival imagined={r['surv_i']:.3f} real={r['surv_r']:.3f}", flush=True)


if __name__ == "__main__":
    main()
