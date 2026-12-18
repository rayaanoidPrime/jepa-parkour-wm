"""Deployable student trained through imagination (docs/PLAN_DEPLOY.md milestone P5; the Super Visual Mimic route).

Starts from a DAgger student (`jpw.student`) and keeps the privileged teacher, its world model and its critic frozen.
Each iteration:
  1. the student acts in the real env (its own sensors, plus exploration noise); start states are stored with the student's
     sensor state (proprio history, the delayed terrain frames, the odometry error) and the teacher's action;
  2. from a batch of start states, the student drives the teacher's world model for `horizon` steps. Its inputs are rebuilt
     at every imagined step from the imagined state: proprio from the decoded state, goal features at the integrated pose
     (with the start state's odometry error), terrain rendered (or looked up) at the integrated pose `latency` steps back,
     without gradient through the renderer. Rewards are the analytic goal reward; the teacher's critic bootstraps;
  3. PODS update (as the teacher's, `ac.pods`): g = d(-return)/d(delta) for a zero perturbation of the student's actions,
     target a_s - eta * g / rms(g); the student regresses on it, plus `align_coef` x the teacher's action at the same
     imagined state and `dagger_coef` x the teacher's action on real states.

    python -m jpw.student_imag --init runs/student_dagger_depth_seed0/ckpt_final.pkl --run-name student_imag_depth_seed0
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jpw import go1_state
from jpw import goal_task as gt
from jpw.agent import LAST_ACT_PRIV, clip_cot, lambda_returns
from jpw.envs import get_hmap, get_obs, make_env
from jpw.models import WorldModel
from jpw.student import PROP_DIM, Sensors, StudentNet, evaluate_student, load, load_teacher, save

sg = jax.lax.stop_gradient


@dataclass
class ImagCfg:
    iters: int = 2000
    num_envs: int = 2048
    collect_steps: int = 4
    buffer: int = 60_000
    batch: int = 512              # imagined start states per update
    horizon: int = 0              # 0 = the teacher's ac.horizon
    pods_eta: float = 0.05
    pods_steps: int = 4
    imag_std: float = 0.1         # student action noise in imagination and collection
    align_coef: float = 0.1       # teacher action at imagined states
    dagger_coef: float = 1.0      # teacher action at real states
    lr: float = 1e-4
    prop_noise: float = 0.01      # x the group scale, on the decoded proprio fed to the student
    eval_every: int = 250
    eval_episodes: int = 512
    seed: int = 0

    def to_dict(self):
        return dataclasses.asdict(self)


def _rms(x):
    return jnp.sqrt(jnp.mean(x * x) + 1e-12)



class Imagination:
    """The student driving the frozen teacher's world model (used by `train` and by tools/student_imag_check.py).

    rollout(params, b, keys, delta, policy="student", actions=None, clean=False) from a batch of start states `b` (replay
    layout: obs, hmap, aux, hist, frames [B, L+1, ...], odo). policy: "student" (its action + imag_std noise), "teacher" (the
    teacher's deterministic action at the imagined state) or "given" (`actions` [H, B, A], open loop). clean: no proprio or
    terrain noise. Returns per-step teacher inputs (critic), rewards, continues, the student's inputs, the student's action
    (noisy, the one executed when policy == "student"), the teacher's action, the student's deterministic action, and the
    imagined pose."""

    def __init__(self, agent, ts, net, scfg, sens, imag_std, prop_noise):
        self.agent, self.ts, self.net, self.scfg, self.sens = agent, ts, net, scfg, sens
        self.imag_std, self.prop_noise = imag_std, prop_noise
        a_cfg = agent.cfg.ac
        self.a_cfg = a_cfg
        self.t_actor = ts.actor_ema if a_cfg.ema > 0 else ts.actor
        self.prop_sd = jnp.asarray(np.concatenate([go1_state.SD[go1_state.OFFS[i]:go1_state.OFFS[i + 1]]
                                                   for i in (1, 3, 4, 5)]))   # gyro, gravity, jpos, jvel scales

    def terrain_at(self, pos, yaw, g_b, key, clean=False):
        scfg, hm_fn = self.scfg, self.agent.hm_fn
        if scfg.terrain == "depth":
            from jpw.depth import depth_noise, quat_from_yaw_gravity
            d = self.sens.cam(pos, quat_from_yaw_gravity(yaw, g_b))
            if clean:
                return d
            return depth_noise(d, key, scfg.max_range, pix_std=scfg.depth_pix_std, offset_std=scfg.depth_offset_std,
                               hole_p=scfg.depth_hole_p)
        if scfg.terrain == "hmap":
            h = hm_fn(pos, yaw)
            if clean:
                return h
            k1, k2 = jax.random.split(key)
            h = h + scfg.hmap_cell_std * jax.random.normal(k1, h.shape)
            return jnp.where(jax.random.uniform(k2, h.shape) < scfg.hmap_drop_p, 0.0, h)
        return jnp.zeros((pos.shape[0], 1, 1))

    def rollout(self, params, b, keys, delta, policy="student", actions=None, clean=False):
        agent, ts, net, a_cfg = self.agent, self.ts, self.net, self.a_cfg
        gr, hm_fn, dt = agent.task, agent.hm_fn, agent.task.dt
        obs0, aux0 = b["obs"], b["aux"]
        nb = obs0.shape[0]
        z0 = sg(agent.encode(ts.wm, obs0, b["hmap"]))
        s0 = go1_state.split(go1_state.phys_targets(obs0[..., :go1_state.OBS_DIM], aux0))
        pos0, yaw0 = aux0[:, :3], gt.yaw_from_quat(aux0[:, 3:7])
        gxy, gyaw, tl0 = gt.goal_from_features(pos0, yaw0, obs0[..., go1_state.GOAL])
        odo = b["odo"]
        std = 0.0 if clean else self.imag_std
        if actions is None:
            actions = jnp.zeros_like(delta)

        def t_in(z, a_prev, pc, pos, yaw, tl):
            e = jnp.concatenate([gt.goal_features(pos, yaw, gxy, gyaw, tl), hm_fn(pos, yaw).reshape(nb, -1)], -1)
            return jnp.concatenate([agent.pol_input(ts.wm, z, a_prev, pc), e], -1)

        def body(carry, xs):
            k, d, a_given = xs
            k_a, k_t, k_p = jax.random.split(k, 3)
            z, a_prev, pos, yaw, g_prev, jp_prev, tl, pc, hist, frames = carry
            zin = t_in(z, a_prev, pc, pos, yaw, tl)
            a_t = sg(jnp.tanh(agent.actor.apply(self.t_actor, zin)[0]))
            goal = gt.goal_features(pos.at[:, :2].add(odo[:, :2]), yaw + odo[:, 2], gxy, gyaw, tl)
            inp = (hist, goal, frames[0])
            a_det = net.apply(params, *inp)
            a_s = sg(jnp.clip(a_det + std * jax.random.normal(k_a, a_t.shape), -1, 1))
            base = {"student": a_s, "teacher": a_t, "given": a_given}[policy]
            a = base + d
            if a_cfg.cot_clip > 0:
                a = clip_cot(a, a_cfg.cot_clip)
            tf = hm_fn(pos, yaw).reshape(nb, -1)
            z1 = agent.wm.apply(ts.wm, z, a, tf, method=WorldModel.step)
            c_prob = jax.nn.sigmoid(agent.wm.apply(ts.wm, z, a, method=WorldModel.contact_logit))
            p1 = go1_state.split(agent.decode_phys(ts.wm, z1))
            nxt = {"g": p1["gravity"], "jpos": p1["jpos"], "linvel": p1["linvel"], "gyro": p1["gyro"],
                   "feet_vel": p1["feet_vel"]}
            pos1, yaw1 = gt.pose_step(pos, yaw, nxt["linvel"], nxt["g"], nxt["gyro"], dt)
            tl1 = tl - dt
            r, d_, _ = gr.reward({"g": g_prev, "jpos": jp_prev}, nxt, pos1, yaw1, gxy, gyaw, tl1, a, a_prev, c_prob)
            prop = jnp.concatenate([p1["gyro"], p1["gravity"], p1["jpos"], p1["jvel"]], -1)
            if not clean:
                prop = prop + self.prop_noise * self.prop_sd * jax.random.normal(k_p, prop.shape)
            prop = jnp.concatenate([prop, a], -1)
            hist1 = jnp.concatenate([hist[:, 1:], prop[:, None]], 1)
            fr = self.terrain_at(sg(pos1), sg(yaw1), sg(nxt["g"]), k_t, clean)
            frames1 = jnp.concatenate([frames[1:], fr[None].astype(frames.dtype)], 0)
            carry1 = (z1, a, pos1, yaw1, nxt["g"], nxt["jpos"], tl1, sg(c_prob), hist1, frames1)
            return carry1, (zin, r, 1.0 - d_, jax.tree_util.tree_map(sg, inp), a_s, a_t, sg(a_det), sg(pos1), sg(yaw1),
                            sg(fr))

        carry0 = (z0, obs0[..., LAST_ACT_PRIV],
                  pos0, yaw0, s0["gravity"], s0["jpos"], tl0, obs0[..., go1_state.CONTACT],
                  b["hist"].astype(jnp.float32), jnp.moveaxis(b["frames"].astype(jnp.float32), 1, 0))
        carry, (zins, rs, cs, inps, a_ss, a_ts, a_dets, poss, yaws, frs) = jax.lax.scan(body, carry0, (keys, delta, actions))
        z_l, a_l, pos_l, yaw_l, _, _, tl_l, pc_l = carry[:8]
        return {"zins": zins, "zin_last": t_in(z_l, a_l, pc_l, pos_l, yaw_l, tl_l), "rs": rs, "cs": cs, "inps": inps,
                "a_s": a_ss, "a_t": a_ts, "a_det": a_dets, "pos": poss, "yaw": yaws, "frame_new": frs}


def train(icfg: ImagCfg, init_path: str, run_dir: str, log=print):
    scfg, params, blob = load(init_path)
    if scfg.rnn > 0:
        raise NotImplementedError("student_imag supports only the feed-forward student (rnn=0) for now")
    teacher_path = blob["teacher"]
    tcfg, spec, agent, teacher_act = load_teacher(teacher_path)
    from jpw.eval import load_any
    ts = load_any(teacher_path)[3]
    a_cfg, w_cfg = tcfg.ac, tcfg.wm
    if not (a_cfg.state_input and a_cfg.decoded_only) or w_cfg.foot_feat or w_cfg.ens or a_cfg.learned_cont or a_cfg.fine_hm:
        raise ValueError("student_imag supports teachers like D2A01 (decoded-state input, no foot patches, ensemble, "
                         "learned continue or fine heightmap)")
    H = icfg.horizon or a_cfg.horizon
    tcfg.env.num_envs = n = icfg.num_envs
    env = make_env(tcfg.env)
    agent.bind(env.unwrapped)
    sens = Sensors(scfg, env, float(env.unwrapped.dt))
    net = StudentNet(scfg, spec.act_dim)
    L = scfg.latency

    key = jax.random.PRNGKey(icfg.seed)
    key, k_env = jax.random.split(key)
    es = jax.jit(env.reset)(jax.random.split(k_env, n))
    hshape = get_hmap(es.obs).shape[1:]
    ps = sens.init(n, hshape)
    tshape = sens.terr_shape(hshape)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(icfg.lr))
    opt = tx.init(params)
    cap, store = icfg.buffer, jnp.float16
    buf = {"obs": jnp.zeros((cap, spec.obs_dim)), "hmap": jnp.zeros((cap, *hshape)), "aux": jnp.zeros((cap, spec.aux_dim)),
           "hist": jnp.zeros((cap, scfg.hist, PROP_DIM), store), "frames": jnp.zeros((cap, L + 1, *tshape), store),
           "odo": jnp.zeros((cap, 3)), "act": jnp.zeros((cap, spec.act_dim))}

    # ------------------------------------------------------------------ real collection (student acts)
    @jax.jit
    def collect(params, es, ps, first, key, ep):
        def body(carry, _):
            es, ps, first, key, ep = carry
            key, k_o, k_a = jax.random.split(key, 3)
            ps, (hist, goal, terr) = sens.observe(ps, es, first, k_o)
            obs, hmap, aux = get_obs(es.obs), get_hmap(es.obs), es.info["aux"].astype(jnp.float32)
            a_t = teacher_act(obs, hmap, aux)
            a_s = jnp.clip(net.apply(params, hist, goal, terr) + icfg.imag_std * jax.random.normal(k_a, a_t.shape), -1, 1)
            nxt = env.step(es, a_s)
            done = nxt.done > 0
            ok = done & (nxt.info["truncation"] > 0) & (nxt.info["goal_dist"] < 0.5)
            ep = ep + jnp.stack([jnp.sum(done), jnp.sum(ok)])
            row = {"obs": obs, "hmap": hmap, "aux": aux, "hist": hist.astype(store),
                   "frames": jnp.moveaxis(ps["frames"], 0, 1).astype(store), "odo": ps["odo"], "act": a_t}
            return (nxt, ps, done, key, ep), row

        (es, ps, first, key, ep), out = jax.lax.scan(body, (es, ps, first, key, ep), None, length=icfg.collect_steps)
        return es, ps, first, key, ep, jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), out)

    @jax.jit
    def insert(buf, chunk, ptr):
        idx = (ptr + jnp.arange(chunk["act"].shape[0])) % cap
        return jax.tree_util.tree_map(lambda b, c: b.at[idx].set(c.astype(b.dtype)), buf, chunk)

    imag = Imagination(agent, ts, net, scfg, sens, icfg.imag_std, icfg.prop_noise)

    def rollout(params, b, keys, delta):
        o = imag.rollout(params, b, keys, delta)
        return o["zins"], o["zin_last"], o["rs"], o["cs"], o["inps"], o["a_s"], o["a_t"]

    def objective(delta, params, b, keys):
        zins, zin_last, rs, cs, inps, a_ss, a_ts = rollout(params, b, keys, delta)
        values = agent.value(ts.critic_target, jnp.concatenate([zins, zin_last[None]], 0))
        rets = lambda_returns(rs, cs, values, a_cfg.gamma, a_cfg.lam)
        disc = a_cfg.gamma * cs
        weight = sg(jnp.concatenate([jnp.ones_like(disc[:1]), jnp.cumprod(disc, 0)[:-1]], 0))
        loss = -jnp.mean(weight * rets) / jnp.maximum(1.0, ts.ret_scale)
        return loss, {"inps": inps, "a_s": a_ss, "a_t": a_ts, "weight": weight, "ret": jnp.mean(rets),
                      "rew": jnp.mean(rs), "cont": jnp.mean(cs)}

    def fit_loss(params, inp, tgt, w, a_t, real):
        a = net.apply(params, *inp)
        l_pods = jnp.mean(w * jnp.sum((a - tgt) ** 2, -1)) / jnp.maximum(jnp.mean(w), 1e-6)
        l_align = jnp.mean(jnp.sum((a - a_t) ** 2, -1))
        ar = net.apply(params, real["hist"].astype(jnp.float32), real["goal"], real["terr"].astype(jnp.float32))
        l_dag = jnp.mean(jnp.sum((ar - real["act"]) ** 2, -1))
        return l_pods + icfg.align_coef * l_align + icfg.dagger_coef * l_dag, (l_pods, l_align, l_dag)

    real_goal = lambda b: gt.goal_features(
        b["aux"][:, :3].at[:, :2].add(b["odo"][:, :2]), gt.yaw_from_quat(b["aux"][:, 3:7]) + b["odo"][:, 2],
        *gt.goal_from_features(b["aux"][:, :3], gt.yaw_from_quat(b["aux"][:, 3:7]), b["obs"][..., go1_state.GOAL]))

    @jax.jit
    def update(params, opt, buf, size, key):
        k_b, k_r, k_p = jax.random.split(key, 3)
        idx = jax.random.randint(k_b, (icfg.batch,), 0, size)
        b = jax.tree_util.tree_map(lambda x: x[idx], buf)
        keys = jax.random.split(k_r, H)
        delta = jnp.zeros((H, icfg.batch, spec.act_dim))
        (_, info), g = jax.value_and_grad(objective, has_aux=True)(delta, params, b, keys)
        tgt = jnp.clip(info["a_s"] - icfg.pods_eta * g / _rms(g), -1.0, 1.0)
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        inp = tuple(flat(x) for x in info["inps"])
        tgt, w, a_t = flat(tgt), info["weight"].reshape(-1), flat(info["a_t"])
        real = {"hist": b["hist"], "goal": real_goal(b), "terr": b["frames"][:, 0], "act": b["act"]}
        m = tgt.shape[0]
        perm = jax.random.permutation(k_p, m).reshape(icfg.pods_steps, -1)

        def step(carry, ix):
            params, opt = carry
            sub = lambda x: x[ix]
            (l, parts), gr_ = jax.value_and_grad(fit_loss, has_aux=True)(
                params, tuple(sub(x) for x in inp), sub(tgt), sub(w), sub(a_t), real)
            u, opt = tx.update(gr_, opt, params)
            return (optax.apply_updates(params, u), opt), jnp.stack([l, *parts])

        (params, opt), ls = jax.lax.scan(step, (params, opt), perm)
        stats = {"loss": ls[:, 0].mean(), "pods": ls[:, 1].mean(), "align": ls[:, 2].mean(), "dagger": ls[:, 3].mean(),
                 "imag_ret": info["ret"], "imag_rew": info["rew"], "imag_cont": info["cont"], "g_rms": _rms(g)}
        return params, opt, stats

    first, ep = jnp.ones(n, bool), jnp.zeros(2)
    ptr = size = 0
    t0 = time.time()
    best = -1.0
    os.makedirs(run_dir, exist_ok=True)
    for it in range(icfg.iters):
        es, ps, first, key, ep, chunk = collect(params, es, ps, first, key, ep)
        buf = insert(buf, chunk, ptr)
        m = chunk["act"].shape[0]
        ptr, size = (ptr + m) % cap, min(size + m, cap)
        key, k = jax.random.split(key)
        params, opt, st = update(params, opt, buf, size, k)
        if it % 25 == 0:
            e = np.asarray(ep)
            log(f"it={it} " + " ".join(f"{k_}={float(v):.4f}" for k_, v in st.items()) +
                f" train_success={e[1] / max(e[0], 1):.3f} episodes={int(e[0])} t={time.time() - t0:.0f}s")
            ep = jnp.zeros(2)
        if (it + 1) % icfg.eval_every == 0 or it == icfg.iters - 1:
            r = evaluate_student(scfg, net, params, load_teacher(teacher_path)[0], icfg.eval_episodes)
            log(f"EVAL it={it} success={r['goal_success_rate']:.3f} episodes={r['episodes']} " +
                " ".join(f"{k_}={v:.2f}" for k_, v in r["by_type"].items()))
            extra = {"imag_cfg": icfg.to_dict(), "init": init_path}
            save(os.path.join(run_dir, "ckpt_latest.pkl"), scfg, params, teacher_path, it, extra)
            if r["goal_success_rate"] > best:
                best = r["goal_success_rate"]
                save(os.path.join(run_dir, "ckpt_best.pkl"), scfg, params, teacher_path, it, {**extra, "success": best})
    save(os.path.join(run_dir, "ckpt_final.pkl"), scfg, params, teacher_path, icfg.iters - 1,
         {"imag_cfg": icfg.to_dict(), "init": init_path})
    return params


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="DAgger student checkpoint (jpw.student) to start from")
    p.add_argument("--run-name", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="ImagCfg overrides")
    args = p.parse_args(argv)
    icfg = ImagCfg()
    for s in args.set:
        k, v = s.split("=", 1)
        setattr(icfg, k, type(getattr(icfg, k))(v))
    print(f"student_imag {args.run_name}: {icfg.to_dict()} init={args.init}", flush=True)
    train(icfg, args.init, os.path.join(args.runs_dir, args.run_name), log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
