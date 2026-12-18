"""Deployable student policy (docs/PLAN_DEPLOY.md, milestones P2-P4): reads only what a real Go1 has, learns from a frozen
privileged teacher (a jpw.train / jpw.ppo checkpoint, D2A01 by default) by DAgger.

Student input, per step:
  * proprio history: the last `hist` noisy proprio vectors (gyro, gravity, joint pos, joint vel, last action = obs[3:45];
    no base linear velocity, no command, nothing privileged);
  * goal features computed from a drifting odometry estimate of the pose (random walk, reset every episode);
  * terrain, delayed by `latency` control steps, by `terrain`:
      depth : head depth image (jpw.depth, MuJoCo Warp; NVIDIA only) + Super Visual Mimic-style noise,
      hmap  : the 12 x 8 heightmap with elevation-map noise (per-episode offset, per-cell noise, dropout; DTC-like),
      none  : blind (lower bound).

DAgger: the env executes the teacher's action with probability beta (annealed 1 -> 0) and the student's otherwise; the
student regresses the teacher's deterministic action on every visited state.

    python -m jpw.student --teacher runs/<teacher>/ckpt_final.pkl --terrain depth --run-name student_depth_seed0
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import pickle
import time
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jpw import go1_state
from jpw import goal_task as gt
from jpw.envs import get_hmap, get_obs, get_spec, make_env

PROP = slice(3, 45)          # gyro, gravity, joint pos - default, joint vel, last action (noisy sensors)
PROP_DIM = PROP.stop - PROP.start
VERSION = 1


@dataclass
class StudentCfg:
    terrain: str = "depth"        # depth | hmap | none
    hist: int = 10                # proprio history length (steps)
    latency: int = 3              # terrain delay (control steps of 20 ms)
    # depth camera (jpw.depth)
    depth_w: int = 87
    depth_h: int = 58
    fovy: float = 58.0
    pitch_deg: float = 30.0
    max_range: float = 3.0
    depth_pix_std: float = 0.03
    depth_offset_std: float = 0.03
    depth_hole_p: float = 0.02
    # noisy heightmap
    hmap_cell_std: float = 0.03
    hmap_offset_std: float = 0.05
    hmap_drop_p: float = 0.05
    # odometry drift (random walk, per sqrt(second))
    odo_xy_std: float = 0.05
    odo_yaw_std: float = 0.02
    # network
    hidden: int = 512
    depth: int = 3
    # recurrent memory (PLAN_DEPLOY 4b, R1): GRU width; 0 = the feed-forward student. With rnn > 0 the replay buffer
    # keeps time-ordered per-env trajectories and the student is trained on windows of seq_len steps by truncated
    # BPTT; the first `burn` steps of a window only warm up the hidden state (no loss), hidden starts at zero.
    rnn: int = 0
    seq_len: int = 32
    burn: int = 8
    # DAgger
    lr: float = 3e-4
    batch: int = 4096
    buffer: int = 200_000
    collect_steps: int = 8
    updates: int = 8
    beta_iters: int = 1000        # teacher-execution probability decays linearly 1 -> 0 over these iterations
    iters: int = 3000
    num_envs: int = 2048
    eval_every: int = 250
    eval_episodes: int = 512
    seed: int = 0

    def to_dict(self):
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------------------------------------- network
class StudentNet(nn.Module):
    """[proprio history, goal features, terrain] -> action mean in (-1, 1).

    Feed-forward (cfg.rnn == 0): apply(params, prop, goal, terr) -> action.
    Recurrent (cfg.rnn > 0):     apply(params, h, prop, goal, terr) -> (h', action); a GRU over the input features,
    whose output joins the features in the MLP trunk. Use `act` below to handle both and the episode resets."""
    cfg: StudentCfg
    act_dim: int = 12

    @nn.compact
    def __call__(self, *args):
        c = self.cfg
        if c.rnn > 0:
            h, prop, goal, terr = args
        else:
            prop, goal, terr = args
        x = [nn.elu(nn.Dense(256)(prop.reshape(*prop.shape[:-2], -1))), goal]
        if c.terrain == "depth":
            t = terr[..., None] / c.max_range
            t = nn.elu(nn.Conv(16, (5, 5), strides=2)(t))
            t = nn.elu(nn.Conv(32, (3, 3), strides=2)(t))
            t = nn.elu(nn.Conv(32, (3, 3), strides=2)(t))
            x.append(nn.elu(nn.Dense(128)(t.reshape(*t.shape[:-3], -1))))
        elif c.terrain == "hmap":
            x.append(nn.elu(nn.Dense(128)(terr.reshape(*terr.shape[:-2], -1))))
        f = jnp.concatenate(x, -1)
        if c.rnn > 0:
            h, o = nn.GRUCell(features=c.rnn)(h, f)
            f = jnp.concatenate([o, f], -1)
        for _ in range(c.depth):
            f = nn.elu(nn.LayerNorm()(nn.Dense(c.hidden)(f)))
        a = jnp.tanh(nn.Dense(self.act_dim)(f))
        return (h, a) if c.rnn > 0 else a


def init_hidden(scfg, n):
    return jnp.zeros((n, max(scfg.rnn, 1)))


def init_params(net, scfg, key, tshape):
    args = (jnp.zeros((1, scfg.hist, PROP_DIM)), jnp.zeros((1, gt.GOAL_FEAT_DIM)), jnp.zeros((1, *tshape)))
    return net.init(key, *((init_hidden(scfg, 1),) if scfg.rnn > 0 else ()), *args)


def act(net, scfg, params, h, first, inp):
    """One student step for both kinds of net: h [N, rnn] is zeroed where `first` (a new episode) -> (h', action)."""
    if scfg.rnn > 0:
        h = jnp.where(first[:, None], 0.0, h)
        return net.apply(params, h, *inp)
    return h, net.apply(params, *inp)


# ---------------------------------------------------------------------------------------------------- observations
class Sensors:
    """Builds the student's input from env states, carrying the history, the delayed terrain frames and the odometry
    error of every env (`ps`, a dict of arrays)."""

    def __init__(self, cfg: StudentCfg, env, dt: float):
        self.cfg, self.dt = cfg, dt
        self.cam = None
        if cfg.terrain == "depth":
            from jpw.depth import DepthCamera
            self.cam = DepthCamera.from_env(env.unwrapped, width=cfg.depth_w, height=cfg.depth_h, fovy=cfg.fovy,
                                            pitch_deg=cfg.pitch_deg, max_range=cfg.max_range)
        elif cfg.terrain not in ("hmap", "none"):
            raise ValueError(f"student terrain must be depth, hmap or none, got {cfg.terrain!r}")

    def terr_shape(self, hmap_shape):
        c = self.cfg
        return {"depth": (c.depth_h, c.depth_w), "hmap": tuple(hmap_shape), "none": (1, 1)}[c.terrain]

    def init(self, n, hmap_shape):
        c = self.cfg
        return {"hist": jnp.zeros((n, c.hist, PROP_DIM)),
                "frames": jnp.zeros((c.latency + 1, n, *self.terr_shape(hmap_shape))),
                "odo": jnp.zeros((n, 3)), "hoff": jnp.zeros((n,))}

    def _terrain(self, obs, hmap, aux, key, hoff):
        c = self.cfg
        if c.terrain == "depth":
            from jpw.depth import depth_noise
            d = self.cam(aux[:, :3], aux[:, 3:7])
            return depth_noise(d, key, c.max_range, pix_std=c.depth_pix_std, offset_std=c.depth_offset_std,
                               hole_p=c.depth_hole_p)
        if c.terrain == "hmap":
            k1, k2 = jax.random.split(key)
            h = hmap + hoff[:, None, None] + c.hmap_cell_std * jax.random.normal(k1, hmap.shape)
            return jnp.where(jax.random.uniform(k2, hmap.shape) < c.hmap_drop_p, 0.0, h)
        return jnp.zeros((obs.shape[0], 1, 1))

    def observe(self, ps, es, first, key):
        """ps, env state es, first [N] bool (es starts a new episode) -> (ps', (prop_hist, goal, terrain))."""
        c = self.cfg
        k_t, k_o, k_h = jax.random.split(key, 3)
        obs, hmap = get_obs(es.obs), get_hmap(es.obs)
        aux = es.info["aux"].astype(jnp.float32)
        f = first[:, None]
        prop = obs[:, PROP]
        hist = jnp.where(f[:, :, None], jnp.broadcast_to(prop[:, None], ps["hist"].shape),
                         jnp.concatenate([ps["hist"][:, 1:], prop[:, None]], 1))
        hoff = jnp.where(first, c.hmap_offset_std * jax.random.normal(k_h, first.shape), ps["hoff"])
        fr = self._terrain(obs, hmap, aux, k_t, hoff)
        fm = first.reshape(1, -1, *([1] * (fr.ndim - 1)))
        frames = jnp.where(fm, jnp.broadcast_to(fr[None], ps["frames"].shape),
                           jnp.concatenate([ps["frames"][1:], fr[None]], 0))
        step_std = jnp.array([c.odo_xy_std, c.odo_xy_std, c.odo_yaw_std]) * np.sqrt(self.dt)
        odo = jnp.where(f, 0.0, ps["odo"] + step_std * jax.random.normal(k_o, ps["odo"].shape))
        pos, yaw = aux[:, :3], gt.yaw_from_quat(aux[:, 3:7])
        goal = es.info["goal"]
        t_left = obs[:, go1_state.GOAL][:, 4] * gt.EPISODE_S
        g = gt.goal_features(pos.at[:, :2].add(odo[:, :2]), yaw + odo[:, 2], goal[:, :2], goal[:, 2], t_left)
        return {"hist": hist, "frames": frames, "odo": odo, "hoff": hoff}, (hist, g, frames[0])


# ----------------------------------------------------------------------------------------------------------- teacher
def load_teacher(path):
    from jpw.eval import load_any
    cfg, spec, agent, ts, meta = load_any(path)
    ema = getattr(cfg.ac, "ema", 0) > 0

    def act(obs, hmap, aux):
        return agent.act(ts, obs, None, hmap, deterministic=True, ema=ema, aux=aux)

    return cfg, spec, agent, act


# ------------------------------------------------------------------------------------------------------------- train
def save(path, scfg, params, teacher, it, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    blob = {"version": VERSION, "kind": "student", "scfg": scfg.to_dict(), "teacher": teacher, "it": int(it),
            "params": jax.device_get(params), **(extra or {})}
    with open(path + ".tmp", "wb") as f:
        pickle.dump(blob, f)
    os.replace(path + ".tmp", path)


def load(path):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    if blob.get("kind") != "student":
        raise ValueError(f"{path} is not a student checkpoint")
    return StudentCfg(**blob["scfg"]), blob["params"], blob


def evaluate_student(scfg, net, params, tcfg, episodes, terrain_seed=0, seed=0, num_envs=512):
    """Held-out style evaluation (deterministic student, no DR): success = within 0.5 m of the goal at the time limit."""
    cfg = tcfg
    cfg.env.num_envs, cfg.env.domain_randomization, cfg.env.hmap_noise = num_envs, False, 0.0
    cfg.env.terrain_seed = terrain_seed
    env = make_env(cfg.env)
    sens = Sensors(scfg, env, float(env.unwrapped.dt))
    grid = env.unwrapped._grid
    n, nt = num_envs, len(grid.types)
    w = jnp.full((grid.num_cells,), 1.0 / grid.num_cells)
    reset = jax.jit(env.reset)

    @jax.jit
    def step(params, es, ps, h, first, alive, key):
        key, k = jax.random.split(key)
        ps, inp = sens.observe(ps, es, first, k)
        h, a = act(net, scfg, params, h, first, inp)
        nxt = env.step(es, a)
        done = (nxt.done > 0) & alive
        ok = done & (nxt.info["truncation"] > 0) & (nxt.info["goal_dist"] < 0.5)
        cn = jnp.zeros(grid.num_cells).at[nxt.info["ended_cell"]].add(done.astype(jnp.float32))
        cs = jnp.zeros(grid.num_cells).at[nxt.info["ended_cell"]].add(ok.astype(jnp.float32))
        return nxt, ps, h, nxt.done > 0, alive & ~done, key, jnp.sum(done), jnp.sum(ok), cn, cs

    key = jax.random.PRNGKey(seed)
    tot_n = tot_s = 0.0
    cell_n, cell_s = np.zeros(grid.num_cells), np.zeros(grid.num_cells)
    for _ in range(-(-episodes // n)):
        key, k_env, k_cell = jax.random.split(key, 3)
        keys = jax.random.split(k_env, n)
        cells = jax.random.categorical(k_cell, jnp.log(w), shape=(n,)).astype(keys.dtype)
        es = reset(jnp.concatenate([keys, cells[:, None]], -1))
        es = es.replace(info={**es.info, "cur_w": jnp.broadcast_to(w, (n, grid.num_cells))})
        ps = sens.init(n, get_hmap(es.obs).shape[1:])
        h = init_hidden(scfg, n)
        first, alive = jnp.ones(n, bool), jnp.ones(n, bool)
        for _ in range(cfg.env.episode_length + 1):
            es, ps, h, first, alive, key, dn, ds, cn, cs = step(params, es, ps, h, first, alive, key)
            tot_n += float(dn); tot_s += float(ds); cell_n += np.asarray(cn); cell_s += np.asarray(cs)
            if not bool(alive.any()):
                break
    by_type = {t: float(cell_s.reshape(-1, nt)[:, j].sum() / max(cell_n.reshape(-1, nt)[:, j].sum(), 1))
               for j, t in enumerate(grid.types)}
    return {"episodes": int(tot_n), "goal_success_rate": tot_s / max(tot_n, 1), "by_type": by_type}


def train(scfg: StudentCfg, teacher_path: str, run_dir: str, log=print):
    tcfg, spec, agent, teacher_act = load_teacher(teacher_path)
    tcfg.env.num_envs = scfg.num_envs
    env = make_env(tcfg.env)
    if hasattr(agent, "bind"):
        agent.bind(env.unwrapped)
    sens = Sensors(scfg, env, float(env.unwrapped.dt))
    net = StudentNet(scfg, spec.act_dim)
    key = jax.random.PRNGKey(scfg.seed)
    key, k_net, k_env = jax.random.split(key, 3)
    n = scfg.num_envs
    es = jax.jit(env.reset)(jax.random.split(k_env, n))
    if get_spec(es, env.action_size) != spec:
        raise ValueError("teacher checkpoint and env disagree on the observation layout")
    hshape = get_hmap(es.obs).shape[1:]
    ps = sens.init(n, hshape)
    tshape = sens.terr_shape(hshape)
    params = init_params(net, scfg, k_net, tshape)
    rec = scfg.rnn > 0
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(scfg.lr))
    opt = tx.init(params)
    store = jnp.float16                       # depth frames dominate the buffer; half precision is enough
    # feed-forward: a flat ring of i.i.d. samples [cap, ...]; recurrent: a time-major ring [T, n, ...] of per-env
    # trajectories (same number of samples), from which windows of seq_len consecutive steps are drawn
    lead = (max(scfg.buffer // n, scfg.seq_len + scfg.collect_steps), n) if rec else (scfg.buffer,)
    cap = lead[0]
    buf = {"hist": jnp.zeros((*lead, scfg.hist, PROP_DIM), store), "goal": jnp.zeros((*lead, gt.GOAL_FEAT_DIM)),
           "terr": jnp.zeros((*lead, *tshape), store), "act": jnp.zeros((*lead, spec.act_dim)),
           "first": jnp.zeros(lead, bool)}

    @jax.jit
    def collect(params, es, ps, h, first, key, beta, ep):
        def body(carry, _):
            es, ps, h, first, key, ep = carry
            key, k_o, k_m = jax.random.split(key, 3)
            ps, (hist, goal, terr) = sens.observe(ps, es, first, k_o)
            obs, hmap = get_obs(es.obs), get_hmap(es.obs)
            a_t = teacher_act(obs, hmap, es.info["aux"].astype(jnp.float32))
            h, a_s = act(net, scfg, params, h, first, (hist, goal, terr))
            use_t = jax.random.uniform(k_m, (n,)) < beta
            nxt = env.step(es, jnp.where(use_t[:, None], a_t, a_s))
            done = nxt.done > 0
            ok = done & (nxt.info["truncation"] > 0) & (nxt.info["goal_dist"] < 0.5)
            ep = ep + jnp.stack([jnp.sum(done), jnp.sum(ok)])
            return (nxt, ps, h, done, key, ep), {"hist": hist.astype(store), "goal": goal,
                                                 "terr": terr.astype(store), "act": a_t, "first": first}

        (es, ps, h, first, key, ep), out = jax.lax.scan(body, (es, ps, h, first, key, ep), None,
                                                        length=scfg.collect_steps)
        if not rec:
            out = jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), out)
        return es, ps, h, first, key, ep, out

    @jax.jit
    def insert(buf, chunk, ptr):
        m = chunk["act"].shape[0]             # samples (flat) or time steps (recurrent)
        idx = (ptr + jnp.arange(m)) % cap
        return jax.tree_util.tree_map(lambda b, c: b.at[idx].set(c), buf, chunk)

    def loss_fn(params, b):
        if not rec:
            a = net.apply(params, b["hist"].astype(jnp.float32), b["goal"], b["terr"].astype(jnp.float32))
            return jnp.mean(jnp.sum((a - b["act"]) ** 2, -1))

        def step(h, x):                       # one time step of a [L, B] window
            return act(net, scfg, params, h, x["first"],
                       (x["hist"].astype(jnp.float32), x["goal"], x["terr"].astype(jnp.float32)))
        _, a = jax.lax.scan(step, init_hidden(scfg, b["act"].shape[1]), b)
        err = jnp.sum((a - b["act"]) ** 2, -1)                       # [L, B]
        w = (jnp.arange(err.shape[0]) >= scfg.burn)[:, None]
        return jnp.sum(err * w) / (jnp.sum(w) * err.shape[1])

    def sample(buf, size, ptr, k):
        if not rec:
            idx = jax.random.randint(k, (scfg.batch,), 0, size)
            return jax.tree_util.tree_map(lambda x: x[idx], buf)
        L, B = scfg.seq_len, max(scfg.batch // (scfg.seq_len - scfg.burn), 1)
        k1, k2 = jax.random.split(k)
        start = ptr - size + jax.random.randint(k1, (B,), 0, size - L + 1)   # oldest valid step = ptr - size
        t = (start[None, :] + jnp.arange(L)[:, None]) % cap                  # [L, B] consecutive steps
        e = jax.random.randint(k2, (B,), 0, n)[None, :]
        return jax.tree_util.tree_map(lambda x: x[t, e], buf)

    @jax.jit
    def update(params, opt, buf, size, ptr, key):
        def body(carry, k):
            params, opt = carry
            l, g = jax.value_and_grad(loss_fn)(params, sample(buf, size, ptr, k))
            u, opt = tx.update(g, opt, params)
            return (optax.apply_updates(params, u), opt), l
        (params, opt), ls = jax.lax.scan(body, (params, opt), jax.random.split(key, scfg.updates))
        return params, opt, ls.mean()

    first = jnp.ones(n, bool)
    h = init_hidden(scfg, n)
    ep = jnp.zeros(2)
    ptr = size = 0
    best = -1.0
    t0 = time.time()
    for it in range(scfg.iters):
        beta = max(0.0, 1.0 - it / max(scfg.beta_iters, 1))
        es, ps, h, first, key, ep, chunk = collect(params, es, ps, h, first, key, jnp.float32(beta), ep)
        buf = insert(buf, chunk, ptr)
        m = chunk["act"].shape[0]
        ptr, size = (ptr + m) % cap, min(size + m, cap)
        key, k = jax.random.split(key)
        if rec and size < scfg.seq_len:       # not one full window collected yet
            l = jnp.nan
        else:
            params, opt, l = update(params, opt, buf, size, ptr, k)
        if it % 25 == 0:
            e = np.asarray(ep)
            log(f"it={it} beta={beta:.3f} loss={float(l):.4f} train_success={e[1] / max(e[0], 1):.3f} "
                f"episodes={int(e[0])} t={time.time() - t0:.0f}s")
            ep = jnp.zeros(2)
        last = it == scfg.iters - 1
        if (it + 1) % scfg.eval_every == 0 or last:
            r = evaluate_student(scfg, net, params, load_teacher(teacher_path)[0], scfg.eval_episodes)
            log(f"EVAL it={it} success={r['goal_success_rate']:.3f} episodes={r['episodes']} " +
                " ".join(f"{k}={v:.2f}" for k, v in r["by_type"].items()))
            save(os.path.join(run_dir, "ckpt_latest.pkl"), scfg, params, teacher_path, it)
            if r["goal_success_rate"] > best:
                best = r["goal_success_rate"]
                save(os.path.join(run_dir, "ckpt_best.pkl"), scfg, params, teacher_path, it, {"success": best})
    save(os.path.join(run_dir, "ckpt_final.pkl"), scfg, params, teacher_path, scfg.iters - 1)
    return params


def _overrides(scfg, sets):
    for s in sets:
        k, v = s.split("=", 1)
        cur = getattr(scfg, k)
        setattr(scfg, k, type(cur)(v) if not isinstance(cur, bool) else v.lower() in ("1", "true", "yes"))
    return scfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", help="teacher checkpoint (jpw.train or jpw.ppo)")
    p.add_argument("--terrain", default=None, choices=["depth", "hmap", "none"])
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="StudentCfg overrides")
    p.add_argument("--eval", default=None, help="evaluate this student checkpoint instead of training")
    p.add_argument("--terrain-seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1024)
    args = p.parse_args(argv)
    if args.eval:
        scfg, params, blob = load(args.eval)
        tcfg = load_teacher(blob["teacher"])[0]
        r = evaluate_student(scfg, StudentNet(scfg, 12), params, tcfg, args.episodes, args.terrain_seed)
        print(f"EVAL goal_success_rate={r['goal_success_rate']:.4f} episodes={r['episodes']}")
        print("TYPES  " + "  ".join(f"{k}={v:.2f}" for k, v in r["by_type"].items()))
        return r
    scfg = _overrides(StudentCfg(), args.set)
    if args.terrain:
        scfg.terrain = args.terrain
    name = args.run_name or f"student_{scfg.terrain}_seed{scfg.seed}"
    run_dir = os.path.join(args.runs_dir, name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"student {name}: {scfg.to_dict()} teacher={args.teacher}", flush=True)
    train(scfg, args.teacher, run_dir, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
