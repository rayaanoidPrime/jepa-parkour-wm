"""Why does the imagination-trained student (P5) not improve? Compare imagination with the simulator from the same states.

From N real mid-episode states (the student drives `--warmup` steps first), the student acts for K steps in the simulator,
deterministically. From the same start states the teacher's world model is rolled out (jpw.student_imag.Imagination, no noise):
  A. open loop with the SAME actions: pose drift, decoded-proprio error (per group, in units of the real spread), error of the
     newest terrain frame (depth in metres, rendered at the imagined pose vs at the true pose), goal-feature error, and how far
     the student's action on imagined inputs is from its action on the real inputs;
  B. closed loop, student vs teacher acting: imagined reward over K steps against the real reward over the same steps (the
     teacher's real rollout restarts the simulator from the same states). Student imag/real >> teacher imag/real means the
     student exploits the frozen model.
Steps after a real episode end are masked.

    python tools/student_imag_check.py --student runs/student_dagger_depth_seed0/ckpt_final.pkl
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from jpw import goal_task as gt
from jpw.envs import get_hmap, get_obs, make_env
from jpw.student import Sensors, StudentNet, load, load_teacher
from jpw.student_imag import Imagination

GROUPS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "jpos": slice(6, 18), "jvel": slice(18, 30)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    scfg, params, blob = load(a.student)
    if scfg.rnn > 0:
        raise NotImplementedError("student_imag_check supports only the feed-forward student (rnn=0)")
    tcfg, spec, agent, teacher_act = load_teacher(blob["teacher"])
    from jpw.eval import load_any
    ts = load_any(blob["teacher"])[3]
    tcfg.env.num_envs, tcfg.env.domain_randomization, tcfg.env.hmap_noise = a.n, False, 0.0
    env = make_env(tcfg.env)
    agent.bind(env.unwrapped)
    sens = Sensors(scfg, env, float(env.unwrapped.dt))
    net = StudentNet(scfg, spec.act_dim)
    imag = Imagination(agent, ts, net, scfg, sens, imag_std=0.0, prop_noise=0.0)
    n, K = a.n, a.k

    @jax.jit
    def real_step(es, ps, first, key, use_teacher):
        key, k = jax.random.split(key)
        ps, (hist, goal, terr) = sens.observe(ps, es, first, k)
        obs, hmap, aux = get_obs(es.obs), get_hmap(es.obs), es.info["aux"].astype(jnp.float32)
        a_s = net.apply(params, hist, goal, terr)
        a_t = teacher_act(obs, hmap, aux)
        act = jnp.where(use_teacher, a_t, a_s)
        clean = (sens.cam(aux[:, :3], aux[:, 3:7]) if scfg.terrain == "depth"     # true pose, no noise
                 else imag.terrain_at(aux[:, :3], gt.yaw_from_quat(aux[:, 3:7]), obs[:, 6:9], k, clean=True))
        nxt = env.step(es, act)
        row = {"obs": obs, "hmap": hmap, "aux": aux, "hist": hist, "goal": goal, "frames": jnp.moveaxis(ps["frames"], 0, 1),
               "odo": ps["odo"], "a": act, "a_s": a_s, "rew": nxt.reward, "done": nxt.done, "clean": clean}
        return nxt, ps, nxt.done > 0, key, row

    key = jax.random.PRNGKey(a.seed)
    key, k_env = jax.random.split(key)
    es = jax.jit(env.reset)(jax.random.split(k_env, n))
    ps = sens.init(n, get_hmap(es.obs).shape[1:])
    first = jnp.ones(n, bool)
    for _ in range(a.warmup):
        es, ps, first, key, _ = real_step(es, ps, first, key, False)
    snap = (es, ps, first, key)

    def run_real(use_teacher):
        es, ps, first, key = snap
        rows = []
        for _ in range(K):
            es, ps, first, key, row = real_step(es, ps, first, key, use_teacher)
            rows.append(row)
        return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *rows)   # [K, N, ...]

    rs_ = run_real(False)
    rt_ = run_real(True)
    b = {k_: rs_[k_][0] for k_ in ("obs", "hmap", "aux", "hist", "frames", "odo")}   # start states = the first real step's inputs
    alive = np.asarray(jnp.cumprod(1.0 - rs_["done"].astype(jnp.float32), 0))      # [K, N]: 1 while the real episode runs
    alive = np.concatenate([np.ones_like(alive[:1]), alive[:-1]], 0)
    alive_t = np.asarray(jnp.cumprod(1.0 - rt_["done"].astype(jnp.float32), 0))
    alive_t = np.concatenate([np.ones_like(alive_t[:1]), alive_t[:-1]], 0)
    keys = jax.random.split(key, K)
    zeros = jnp.zeros((K, n, spec.act_dim))
    roll = jax.jit(lambda pol, acts: imag.rollout(params, b, keys, zeros, policy=pol, actions=acts, clean=True),
                   static_argnums=0)

    # ---- A: open loop with the real actions (the imagined step t+1 corresponds to the real row t+1)
    o = roll("given", rs_["a"])
    real_pos, real_yaw = np.asarray(rs_["aux"][1:, :, :3]), np.asarray(gt.yaw_from_quat(rs_["aux"][1:, :, 3:7]))
    im_pos, im_yaw = np.asarray(o["pos"][:-1]), np.asarray(o["yaw"][:-1])
    m = alive[1:]
    wm = lambda x: float(np.sum(m * x) / max(m.sum(), 1))
    print(f"A. open loop, same actions, {n} states, {K} steps (masked after real episode ends)")
    real_prop = np.asarray(rs_["hist"][1:, :, -1])                       # the newest proprio the student sees at real t+1
    im_prop = np.asarray(o["inps"][0][1:, :, -1])
    spread = real_prop.reshape(-1, real_prop.shape[-1]).std(0) + 1e-6
    real_goal, im_goal = np.asarray(rs_["goal"][1:]), np.asarray(o["inps"][1][1:])
    real_clean = np.asarray(rs_["clean"][1:])
    im_new = np.asarray(o["frame_new"][:-1])
    a_real, a_imag = np.asarray(rs_["a_s"][1:]), np.asarray(o["a_det"][1:])
    print("step  xy_drift_m  yaw_err_rad  " + "  ".join(f"{g}_err/spread" for g in GROUPS) + "  goal_err  terrain_mae  student_act_rms")
    for t in (0, 3, 7, 15, K - 2):
        if t >= K - 1:
            continue
        mt = m[t]
        av = lambda x: float(np.sum(mt * x) / max(mt.sum(), 1))
        xy = np.linalg.norm(real_pos[t, :, :2] - im_pos[t, :, :2], axis=-1)
        yaw = np.abs(np.angle(np.exp(1j * (real_yaw[t] - im_yaw[t]))))
        ge = {g: av(np.sqrt(np.mean(((im_prop[t, :, s] - real_prop[t, :, s]) / spread[s]) ** 2, -1))) for g, s in GROUPS.items()}
        goal_e = av(np.sqrt(np.mean((im_goal[t] - real_goal[t]) ** 2, -1)))
        ter = av(np.mean(np.abs(im_new[t] - real_clean[t]).reshape(n, -1), -1))
        act = av(np.sqrt(np.mean((a_imag[t] - a_real[t]) ** 2, -1)))
        print(f"{t + 1:4d}  {av(xy):10.3f}  {av(yaw):11.3f}  " + "  ".join(f"{ge[g]:14.2f}" for g in GROUPS) +
              f"  {goal_e:8.3f}  {ter:11.3f}  {act:15.3f}")
    print("reference: student action spread over states (rms) %.3f; real reward per step %.3f, imagined (same actions) %.3f"
          % (float(np.sqrt(np.mean(a_real.var(1)))), wm(np.asarray(rs_["rew"][1:])), wm(np.asarray(o["rs"][1:]))))

    # ---- B: closed loop, student vs teacher
    print(f"\nB. closed loop over {K} steps: reward per step (alive-masked), imagined vs real")
    for name, pol, rr, al in (("student", "student", rs_, alive), ("teacher", "teacher", rt_, alive_t)):
        oc = roll(pol, zeros)
        im = float(np.sum(al * np.asarray(oc["rs"])) / al.sum())
        re = float(np.sum(al * np.asarray(rr["rew"])) / al.sum())
        im_cont = float(np.mean(np.asarray(oc["cs"])))
        surv = float(alive[-1].mean() if name == "student" else alive_t[-1].mean())
        print(f"{name:8s} real {re:.3f}  imagined {im:.3f}  ratio {im / max(re, 1e-6):.2f}  "
              f"real survival {surv:.3f}  imagined continue {im_cont:.3f}")


if __name__ == "__main__":
    main()
