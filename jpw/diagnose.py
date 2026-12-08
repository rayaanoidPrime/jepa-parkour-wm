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
from jpw import goal_task as gt
from jpw.collect import make_collect
from jpw.envs import make_env
from jpw.eval import evaluate
from jpw.models import WorldModel


def _mimic_model_diag(cfg, agent, ts, meta, n, T, H, starts, seed):
    """MODEL / DRIFT / IMAGINE for the plain-state agent (jpw.mimic): the same measurements as `model_diag`, with the
    physical-state model in place of the latent one (no ensemble, so no unc / gradient-agreement rows)."""
    from jpw.mimic import LAST_ACT_PRIV, StateWM
    cfg.env.num_envs = n
    env = make_env(cfg.env)
    agent.bind(env.unwrapped)
    grid = env.unwrapped._grid
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    cells = jax.random.randint(k2, (n,), 0, grid.num_cells).astype(jax.random.split(k1, n).dtype)
    state = jax.jit(env.reset)(jnp.concatenate([jax.random.split(k1, n), cells[:, None]], -1))
    state = state.replace(info={**state.info, "cur_w": jnp.full((n, grid.num_cells), 1.0 / grid.num_cells)})
    _, key, _, out = make_collect(env, agent, T)(ts, state, key, jnp.zeros(n))
    out = jax.device_get(out)
    obs, act, rew, done, hm, aux = (jnp.asarray(out[k]) for k in ("obs", "act", "rew", "done", "hmap", "aux"))
    tgt = go1_state.phys_targets(obs[..., :go1_state.OBS_DIM], aux)
    sd, nom = agent._sd, agent._nom
    res = {k: [] for k in ("err1", "err8", "err32", "imag", "real", "surv_i", "surv_r")}
    drift, grp = {}, {name: [] for name in go1_state.NAMES}
    gr_, hm_fn = agent.task, agent.hm_fn
    mean = lambda x, m: float(jnp.sum(m * x) / jnp.maximum(m.sum(), 1.0))
    for t0 in starts:
        alive_k = jnp.cumprod(1.0 - done[t0:t0 + H], 0)
        valid_k = jnp.concatenate([jnp.ones((1, n)), alive_k[:-1]], 0)
        pos0, yaw0 = aux[t0][..., :3], gt.yaw_from_quat(aux[t0][..., 3:7])

        def body(c, xs):                     # real actions, model state; pose integrated from the decoded velocities
            p, a_prev, ct, pos_, yaw_ = c
            a, h = xs
            tf_ = hm_fn(pos_, yaw_).reshape(n, -1)
            p1 = agent.wm.apply(ts.wm, p, a_prev, ct, a, tf_, method=StateWM.step)
            ct1 = jax.nn.sigmoid(agent.wm.apply(ts.wm, p, a, method=StateWM.contact_logit))
            s1 = go1_state.split(p1 * sd)
            pos1, yaw1 = gt.pose_step(pos_, yaw_, s1["linvel"], s1["gravity"], s1["gyro"], gr_.dt)
            return (p1, a, ct1, pos1, yaw1), (p1, pos1, yaw1, tf_)

        c0 = (tgt[t0] / sd, obs[t0][..., LAST_ACT_PRIV], obs[t0][..., go1_state.CONTACT], pos0, yaw0)
        _, (pp, pos_f, yaw_f, tf_f) = jax.lax.scan(body, c0, (act[t0:t0 + H], hm[t0:t0 + H]))
        e = jnp.clip((pp * sd - tgt[t0 + 1:t0 + H + 1]) / nom, -10, 10)
        tot = jnp.sqrt(jnp.mean(e ** 2, -1))
        for k, name in ((0, "err1"), (7, "err8"), (H - 1, "err32")):
            res[name].append(mean(tot[k], valid_k[k]))
        for i, name in enumerate(go1_state.NAMES):
            sl = e[H - 1, :, go1_state.OFFS[i]:go1_state.OFFS[i + 1]]
            grp[name].append(mean(jnp.sqrt(jnp.mean(sl ** 2, -1)), valid_k[H - 1]))
        pos_r = aux[t0 + 1:t0 + H + 1][..., :3]
        yaw_r = gt.yaw_from_quat(aux[t0 + 1:t0 + H + 1][..., 3:7])
        g_f = go1_state.split(pp * sd)["gravity"]
        g_r = go1_state.split(tgt[t0 + 1:t0 + H + 1])["gravity"]
        dh = jnp.mean(jnp.abs(tf_f - hm[t0:t0 + H].reshape(H, n, -1)), -1)
        for kk_, nm in ((7, "8"), (15, "16"), (H - 1, "32")):
            for q, v in (("dxy", jnp.linalg.norm(pos_f[..., :2] - pos_r[..., :2], axis=-1)),
                         ("dz", jnp.abs(pos_f[..., 2] - pos_r[..., 2])),
                         ("dyaw", jnp.abs(gt.wrap_angle(yaw_f - yaw_r))), ("dg", jnp.linalg.norm(g_f - g_r, axis=-1)),
                         ("dhm", dh)):
                drift.setdefault(q + nm, []).append(mean(v[kk_], valid_k[kk_]))
        key, k = jax.random.split(key)
        _, _, _, rs, cs = agent._rollout(ts, ts.actor, obs[t0], aux[t0], jax.random.split(k, H),
                                         jnp.zeros((H, n, act.shape[-1])))
        ok = alive_k[-1] > 0
        res["imag"].append(float(jnp.sum(jnp.where(ok, rs.sum(0), 0)) / jnp.maximum(ok.sum(), 1)))
        res["real"].append(float(jnp.sum(jnp.where(ok, jnp.sum(rew[t0:t0 + H], 0), 0)) / jnp.maximum(ok.sum(), 1)))
        res["surv_i"].append(float(jnp.prod(cs, 0).mean())); res["surv_r"].append(float(ok.mean()))
    r = {k: float(np.mean(v)) for k, v in res.items()}
    r["unc1"] = r["unc32"] = float("nan")
    r["drift"] = {k: float(np.mean(v)) for k, v in drift.items()}
    return meta, r, {k: float(np.mean(v)) for k, v in grp.items()}


def model_diag(path: str, n: int = 1024, T: int = 72, H: int = 32, starts=(0, 8, 16, 24, 32), seed: int = 0):
    cfg, spec, agent, ts, meta = checkpoint.load(path)
    if cfg.train.agent == "mimic":
        return _mimic_model_diag(cfg, agent, ts, meta, n, T, H, starts, seed)
    if cfg.wm.foot_feat:
        raise ValueError("model_diag supports foot_feat == 0 only")
    cfg.env.num_envs = n
    env = make_env(cfg.env)
    agent.bind(env.unwrapped)
    unc_train = agent.cfg.ac.unc_coef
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
    gns = {}
    drift = {}
    grp = {name: [] for name in go1_state.NAMES}
    # per-tile-type stats: windows that start inside the ORIGINAL episode (no reset before t0), type = initial tile type
    ttype = np.asarray(cells % nt)
    pt = {}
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
        for Hg in (8, 32):                                   # per-sample gradient of the imagined return w.r.t. z0
            kk = jax.random.split(k, Hg)
            disc = 0.99 ** jnp.arange(Hg)[:, None]

            def ret(z):
                _, _, r_, *_ = agent._rollout(ts, ts.actor, z, obs[t0], aux[t0], kk)
                return jnp.sum(disc * r_)

            gns.setdefault(Hg, []).append(jnp.sqrt(jnp.sum(jax.grad(ret)(z0) ** 2, -1)))
        # pose-integration drift: roll the model with the REAL actions but integrate the pose from decoded velocities and
        # query the terrain at that pose (exactly what imagination does); compare to the real pose and gravity
        gr_, hm_fn = agent.task, agent.hm_fn
        pos_i, yaw_i = aux[t0][..., :3], gt.yaw_from_quat(aux[t0][..., 3:7])
        tf0 = go1_state.split(tgt[t0])

        def dbody(c, xs):
            z, pos_, yaw_ = c
            a, kk_ = xs
            tf_ = hm_fn(pos_, yaw_).reshape(n, -1)
            z1 = agent.wm.apply(ts.wm, z, a, tf_, method=WorldModel.step)
            p1 = go1_state.split(agent.decode_phys(ts.wm, z1))
            pos1, yaw1 = gt.pose_step(pos_, yaw_, p1["linvel"], p1["gravity"], p1["gyro"], gr_.dt)
            return (z1, pos1, yaw1), (pos1, yaw1, p1["gravity"], tf_)

        _, (pos_f, yaw_f, g_f, tf_f) = jax.lax.scan(dbody, (z0, pos_i, yaw_i), (act[t0:t0 + H], jnp.arange(H)))
        pos_r = aux[t0 + 1:t0 + H + 1][..., :3]
        yaw_r = gt.yaw_from_quat(aux[t0 + 1:t0 + H + 1][..., 3:7])
        g_r = go1_state.split(tgt[t0 + 1:t0 + H + 1])["gravity"]
        dxy = jnp.linalg.norm(pos_f[..., :2] - pos_r[..., :2], axis=-1)
        dz = jnp.abs(pos_f[..., 2] - pos_r[..., 2])
        dyaw = jnp.abs(gt.wrap_angle(yaw_f - yaw_r))
        dg = jnp.linalg.norm(g_f - g_r, axis=-1)
        hm_real = hm[t0:t0 + H].reshape(H, n, -1)
        dh = jnp.mean(jnp.abs(tf_f - hm_real), -1)
        for kk_, nm in ((7, "8"), (15, "16"), (H - 1, "32")):
            for q, v in (("dxy", dxy), ("dz", dz), ("dyaw", dyaw), ("dg", dg), ("dhm", dh)):
                drift.setdefault(q + nm, []).append(mean(v[kk_], valid_k[kk_]))
        surv_i = jnp.prod(cs, 0)
        ok = alive_k[-1] > 0                                                         # real episode survived all H steps
        in_ep = np.asarray(jnp.prod(1.0 - done[:t0], 0) > 0) if t0 > 0 else np.ones(n, bool)
        e32_n, vi_n, vr_n, v32_n = (np.asarray(x) for x in (tot[H - 1], surv_i, ok.astype(jnp.float32), valid_k[H - 1]))
        for j in range(nt):
            mk = in_ep & (ttype == j)
            d = pt.setdefault((t0, j), np.zeros(5))
            d += [mk.sum(), (mk * v32_n * e32_n).sum(), (mk * v32_n).sum(), (mk * vi_n).sum(), (mk * vr_n).sum()]
        real = jnp.sum(rew[t0:t0 + H], 0)
        res["imag"].append(float(jnp.sum(jnp.where(ok, rs.sum(0), 0)) / jnp.maximum(ok.sum(), 1)))
        res["real"].append(float(jnp.sum(jnp.where(ok, real, 0)) / jnp.maximum(ok.sum(), 1)))
        res["surv_i"].append(float(surv_i.mean())); res["surv_r"].append(float(ok.mean()))
    agent.cfg.ac.unc_coef = unc_train                    # training reward penalties for the gradient test
    r_ga = grad_agreement(agent, ts, obs, aux, hm)
    r = {k: float(np.mean(v)) for k, v in res.items() if v}
    r["ga"] = r_ga
    r["drift"] = {k: float(np.mean(v)) for k, v in drift.items()}
    r["gt"] = {}
    for Hg, lst in gns.items():
        gn = jnp.concatenate(lst)
        q = np.asarray(jnp.percentile(gn, jnp.array([50.0, 90.0, 99.0, 99.9])))
        r["gt"][f"gt{Hg}"] = [float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(gn.max()), float(jnp.mean(gn))]
    r["pertype"] = {t0: {grid.types[j]: (lambda d: (int(d[0]), d[1] / max(d[2], 1.0), d[3] / max(d[0], 1.0),
                                                   d[4] / max(d[0], 1.0)))(pt[(t0, j)]) for j in range(nt)} for t0 in starts}
    g = {k: float(np.mean(v)) for k, v in grp.items()}
    return meta, r, g


def grad_agreement(agent, ts, obs, aux, hm, keys_seed=0, B=512, pairs=((0, 8), (16, 24))):
    """Actor-gradient signal-to-noise: the cosine between the training actor gradients computed on two independent batches of
    start states (exactly the actor loss of `Agent.ac_update`, with the training reward penalties). A cosine near 0 means the
    gradient is mostly noise, and Adam (which normalises the update magnitude) then random-walks the policy."""
    from jpw.agent import lambda_returns
    c = agent.cfg.ac

    def loss(ap, t0, key):
        o, a_, h = obs[t0, :B], aux[t0, :B], hm[t0, :B]
        z0 = jax.lax.stop_gradient(agent.encode(ts.wm, o, h))
        zs, zl, rs, cs, logps, *_ = agent._rollout(ts, ap, z0, o, a_, jax.random.split(key, c.horizon))
        values = agent.critic.apply(ts.critic_target, jnp.concatenate([zs, zl[None]], 0))
        rets = lambda_returns(rs, cs, values, c.gamma, c.lam)
        disc = c.gamma * cs
        w = jax.lax.stop_gradient(jnp.concatenate([jnp.ones_like(disc[:1]), jnp.cumprod(disc, 0)[:-1]], 0))
        return -jnp.mean(w * rets) / jnp.maximum(1.0, ts.ret_scale) - c.ent_coef * jnp.mean(w * -logps)

    flat = lambda g: jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(g)])
    out = []
    for i, (ta, tb) in enumerate(pairs):
        ka, kb = jax.random.split(jax.random.PRNGKey(keys_seed + i))
        ga, gb = flat(jax.grad(loss)(ts.actor, ta, ka)), flat(jax.grad(loss)(ts.actor, tb, kb))
        cos = float(jnp.dot(ga, gb) / (jnp.linalg.norm(ga) * jnp.linalg.norm(gb) + 1e-12))
        # same batch, different imagination noise: how much of the gradient is sampling noise of the rollout itself
        ga2 = flat(jax.grad(loss)(ts.actor, ta, kb))
        cos_same = float(jnp.dot(ga, ga2) / (jnp.linalg.norm(ga) * jnp.linalg.norm(ga2) + 1e-12))
        out.append((cos, cos_same, float(jnp.linalg.norm(ga))))
    return {"cos_batches": float(np.mean([o[0] for o in out])), "cos_same_batch": float(np.mean([o[1] for o in out])),
            "gnorm": float(np.mean([o[2] for o in out]))}


def eval_diag(path: str, episodes: int, seeds=(0, 1)):
    cfg, spec, agent, ts, meta = checkpoint.load(path)
    ecfg = copy.deepcopy(cfg)
    ecfg.env.num_envs, ecfg.env.domain_randomization, ecfg.env.hmap_noise = 512, False, 0.0
    vals, bt, bl, why, neps = [], {}, None, np.zeros(5), 0
    for s in seeds:
        res = evaluate(ecfg, agent, ts, spec, episodes, seed=1000 + s)
        vals.append(res["goal_success_rate"])
        why += np.asarray(res["why"]); neps += res["episodes"]
        for k, (n_, ok) in res["by_type"].items():
            a, b = bt.get(k, (0.0, 0.0)); bt[k] = (a + n_, b + ok)
        lv = res["by_level"]
        bl = lv if bl is None else [(a + n_, b + ok) for (a, b), (n_, ok) in zip(bl, lv)]
    return meta, vals, (bt, bl, why / max(neps, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--late", action="store_true",
                   help="also sample model windows deep into the episode (steps 0..288) and print per-tile-type error / survival (PERTYPE)")
    args = p.parse_args(argv)
    for path in args.ckpts:
        if not args.no_eval:
            meta, vals, (bt, bl, why) = eval_diag(path, args.episodes)
            print(f"EVAL    {path} it={meta['it']} success={[round(float(v), 3) for v in vals]} mean={np.mean(vals):.3f}", flush=True)
            print("TYPES   it=%d " % meta["it"] + " ".join(f"{k}={ok / max(n_, 1):.2f}" for k, (n_, ok) in bt.items()), flush=True)
            print("ENDEDBY it=%d " % meta["it"] + " ".join(f"{k}={v:.3f}" for k, v in zip(("tilt", "belly", "fell", "left_tile", "base_done"), why)), flush=True)
            print("LEVELS  it=%d " % meta["it"] + " ".join(f"L{i}={ok / max(n_, 1):.2f}" for i, (n_, ok) in enumerate(bl)), flush=True)
        if args.late:
            meta, r, g = model_diag(path, T=300, starts=(0, 32, 64, 128, 192, 256))
        else:
            meta, r, g = model_diag(path)
        print(f"MODEL   it={meta['it']} err@1={r['err1']:.3f} err@8={r['err8']:.3f} err@32={r['err32']:.3f} "
              f"unc@1={r['unc1']:.3f} unc@32={r['unc32']:.3f}", flush=True)
        for hk, q in r.get("gt", {}).items():  # (JEPA agent only)
            print(f"GRADTAIL it={meta['it']} {hk}: |dR/dz0| median={q[0]:.3g} p90={q[1]:.3g} p99={q[2]:.3g} p99.9={q[3]:.3g} max={q[4]:.3g} "
                  f"mean={q[5]:.3g} tail(p99.9/median)={q[3] / max(q[0], 1e-12):.1f}", flush=True)
        ga = r.get("ga")
        if ga:
            print(f"GRADAGREE it={meta['it']} cos(batch A, batch B)={ga['cos_batches']:.3f} cos(same batch, new noise)={ga['cos_same_batch']:.3f} "
                  f"|g|={ga['gnorm']:.3g}", flush=True)
        dr = r["drift"]
        print(f"DRIFT   it={meta['it']} " + " ".join(f"{nm}: xy={dr['dxy' + nm]:.3f}m z={dr['dz' + nm]:.3f}m yaw={dr['dyaw' + nm]:.3f} "
              f"grav={dr['dg' + nm]:.3f} hmap={dr['dhm' + nm]:.3f} |" for nm in ("8", "16", "32")), flush=True)
        print("        err@32 by group: " + " ".join(f"{k}={v:.2f}" for k, v in g.items()), flush=True)
        for t0, d in r.get("pertype", {}).items():
            if args.late:
                print(f"PERTYPE it={meta['it']} t0={t0} (err@32 | survival imagined/real | n): " + " ".join(
                    f"{k}={v[1]:.2f}|{v[2]:.2f}/{v[3]:.2f}|{v[0]}" for k, v in d.items()), flush=True)
        print(f"IMAGINE it={meta['it']} imag_reward_sum={r['imag']:.2f} real_reward_sum={r['real']:.2f} "
              f"imag/real={r['imag'] / max(abs(r['real']), 1e-6):.2f} survival imagined={r['surv_i']:.3f} real={r['surv_r']:.3f}", flush=True)


if __name__ == "__main__":
    main()
