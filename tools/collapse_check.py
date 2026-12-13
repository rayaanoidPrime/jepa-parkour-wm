"""Late-collapse check: did the world model or the policy break first? (no training)

  python tools/collapse_check.py --early runs/X/ckpt_best.pkl --late runs/X/ckpt_final.pkl [--n 1024] [--T 72]

Collects the same tiles / seeds with the EARLY policy and with the LATE policy (training terrain), then scores
BOTH world models on BOTH data sets, teacher-forced with the real actions:
  MODEL  wm=<early|late> data=<early|late>: decoded-state error at 1 / 8 / 32 steps (nominal units, as jpw.diagnose),
         and the encode->decode reconstruction error at step 0 (the D2 policy's input error).
  If the late model is worse than the early one on the EARLY policy's data, the model itself degraded (plasticity /
  drift); if it is only worse on the late policy's data, the data got harder (the policy broke first).
HEALTH per checkpoint: parameter norm per top-level module (wm, actor, critic), tau-dormant fraction (Sokar et al.
2023, tau = 0.025) of the SiLU units after each LayerNorm in the encoder and the actor, effective rank of the latent,
and the actor's saturated-action share (|tanh mean| > 0.99).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint, go1_state
from jpw.collect import make_collect
from jpw.envs import make_env
from jpw.models import WorldModel


def collect(cfg, agent, ts, n, T, seed):
    cfg.env.num_envs = n
    env = make_env(cfg.env)
    agent.bind(env.unwrapped)
    grid = env.unwrapped._grid
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    cells = jax.random.randint(k2, (n,), 0, grid.num_cells).astype(jax.random.split(k1, n).dtype)
    state = jax.jit(env.reset)(jnp.concatenate([jax.random.split(k1, n), cells[:, None]], -1))
    state = state.replace(info={**state.info, "cur_w": jnp.full((n, grid.num_cells), 1.0 / grid.num_cells)})
    _, _, _, out = make_collect(env, agent, T)(ts, state, key, jnp.zeros(n))
    out = jax.device_get(out)
    return {k: jnp.asarray(out[k]) for k in ("obs", "act", "done", "hmap", "aux")}


def model_err(agent, ts, d, starts=(0, 16, 32), H=32):
    obs, act, done, hm, aux = d["obs"], d["act"], d["done"], d["hmap"], d["aux"]
    n = obs.shape[1]
    tgt = go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux)
    nom = agent._nom
    mean = lambda x, m: float(jnp.sum(m * x) / jnp.maximum(m.sum(), 1.0))
    res = {"rec0": [], "err1": [], "err8": [], "err32": []}
    for t0 in starts:
        alive = jnp.cumprod(1.0 - done[t0:t0 + H], 0)
        valid = jnp.concatenate([jnp.ones((1, n)), alive[:-1]], 0)
        z0 = agent.encode(ts.wm, obs[t0], hm[t0])
        rec = jnp.clip((agent.decode_phys(ts.wm, z0) - tgt[t0]) / nom, -10, 10)
        res["rec0"].append(float(jnp.mean(jnp.sqrt(jnp.mean(rec ** 2, -1)))))

        def body(z, xs):
            a, h = xs
            z1 = agent.wm.apply(ts.wm, z, a, h.reshape(n, -1), method=WorldModel.step)
            return z1, z1

        _, zp = jax.lax.scan(body, z0, (act[t0:t0 + H], hm[t0:t0 + H]))
        e = jnp.clip((agent.decode_phys(ts.wm, zp) - tgt[t0 + 1:t0 + H + 1]) / nom, -10, 10)
        tot = jnp.sqrt(jnp.mean(e ** 2, -1))
        for k, name in ((0, "err1"), (7, "err8"), (H - 1, "err32")):
            res[name].append(mean(tot[k], valid[k]))
    return {k: float(np.mean(v)) for k, v in res.items()}


def dormant(acts, tau=0.025):
    """Share of units whose mean |activation| is <= tau x the layer's mean (Sokar et al. 2023)."""
    fr = []
    for h in acts:
        s = jnp.mean(jnp.abs(h.reshape(-1, h.shape[-1])), 0)
        fr.append(float(jnp.mean(s <= tau * jnp.mean(s))))
    return float(np.mean(fr)) if fr else float("nan")


def ln_silu(fn):
    """Run fn under capture_intermediates and return silu(LayerNorm outputs)."""
    _, st = fn()
    leaves = []

    def walk(t):
        if isinstance(t, dict):
            for v in t.values():
                walk(v)
        elif isinstance(t, (tuple, list)):
            for v in t:
                walk(v)
        else:
            leaves.append(t)
    walk(st.get("intermediates", {}))
    return [nn.silu(x) for x in leaves if hasattr(x, "ndim") and x.ndim >= 2]


def health(agent, ts, d):
    obs, hm, aux = d["obs"][::8].reshape(-1, d["obs"].shape[-1]), d["hmap"][::8], d["aux"][::8].reshape(-1, d["aux"].shape[-1])
    hm = hm.reshape(-1, *hm.shape[-2:])
    norm = lambda t: float(jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree_util.tree_leaves(t))))
    out = {"norm_wm": norm(ts.wm), "norm_actor": norm(ts.actor), "norm_critic": norm(ts.critic)}
    is_ln = lambda mdl, name: isinstance(mdl, nn.LayerNorm)
    enc_acts = ln_silu(lambda: agent.wm.apply(ts.wm, obs, hm, method=WorldModel.encode,
                                              capture_intermediates=is_ln, mutable=["intermediates"]))
    out["dormant_enc"] = dormant(enc_acts)
    z = agent.encode(ts.wm, obs, hm)
    sv = jnp.linalg.svd(z - z.mean(0), compute_uv=False)
    p = sv / jnp.sum(sv)
    out["latent_erank"] = float(jnp.exp(-jnp.sum(p * jnp.log(p + 1e-12))))
    zin = jnp.concatenate([agent.real_pol_base(ts.wm, obs, hm, aux), agent.ext_features(obs, hm, aux)], -1)
    act_acts = ln_silu(lambda: agent.actor.apply(ts.actor_ema if agent.cfg.ac.ema > 0 else ts.actor, zin,
                                                 capture_intermediates=is_ln, mutable=["intermediates"]))
    out["dormant_actor"] = dormant(act_acts)
    mean, _ = agent.actor.apply(ts.actor_ema if agent.cfg.ac.ema > 0 else ts.actor, zin)
    out["act_saturated"] = float(jnp.mean(jnp.abs(jnp.tanh(mean)) > 0.99))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--early", required=True)
    p.add_argument("--late", required=True)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--T", type=int, default=72)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ck = {"early": checkpoint.load(a.early), "late": checkpoint.load(a.late)}
    data = {}
    for name, (cfg, spec, agent, ts, meta) in ck.items():
        data[name] = collect(cfg, agent, ts, a.n, a.T, a.seed)
        print(f"DATA  policy={name} it={meta.get('iteration', '?')} done_share={float(data[name]['done'].mean()):.4f}", flush=True)
    for wm_name, (cfg, spec, agent, ts, meta) in ck.items():
        for d_name in ("early", "late"):
            r = model_err(agent, ts, data[d_name])
            print(f"MODEL wm={wm_name:5s} data={d_name:5s} rec0={r['rec0']:.3f} err1={r['err1']:.3f} "
                  f"err8={r['err8']:.3f} err32={r['err32']:.3f}", flush=True)
    for name, (cfg, spec, agent, ts, meta) in ck.items():
        h = health(agent, ts, data["early"])
        print(f"HEALTH {name:5s} " + " ".join(f"{k}={v:.4g}" for k, v in h.items()), flush=True)


if __name__ == "__main__":
    main()
