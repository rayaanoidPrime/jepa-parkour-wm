"""Last steps before a stones episode ends: base uprightness, height, speed, feet height above local ground, feet over a slit.
  python scripts/diag_stones2.py CKPT [level]"""
import sys

import jax, jax.numpy as jnp, numpy as np

from jpw import checkpoint
from jpw.envs import get_hmap, get_obs, make_env

ck, lvl = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
cfg, spec, agent, ts, meta = checkpoint.load(ck)
N = 16
cfg.env.num_envs, cfg.env.domain_randomization, cfg.env.hmap_noise = N, False, 0.0
env = make_env(cfg.env)
u = env.unwrapped
grid, field, feet = u._grid, u._field, u._feet_site_id
cell = lvl * len(grid.types) + grid.types.index("stones")
keys = jax.random.split(jax.random.PRNGKey(1), N)
st = jax.jit(env.reset)(jnp.concatenate([keys, jnp.full((N, 1), cell, keys.dtype)], -1))
st = st.replace(info={**st.info, "cur_w": jnp.zeros((N, grid.num_cells)).at[:, cell].set(1.0)})
up, uh = cfg.env.use_privileged, cfg.env.use_heightmap


@jax.jit
def step(st):
    a = agent.act(ts, get_obs(st.obs, up), None, get_hmap(st.obs, uh), deterministic=True, ema=cfg.ac.ema > 0)
    n = env.step(st, a)
    q, fx = n.data.qpos, n.data.site_xpos[:, feet]
    gnd_f = field.height(fx[..., 0], fx[..., 1])
    gnd_b = field.height(q[:, 0], q[:, 1])
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    upv = 1 - 2 * (x * x + y * y)
    slit = gnd_f < gnd_b[:, None] - 0.08                                  # foot over ground clearly below the base's stone
    return n, upv, q[:, 2] - gnd_b, jnp.linalg.norm(n.data.qvel[:, :2], axis=-1), fx[..., 2] - gnd_f, slit


hist = []
first = np.full(N, -1)
why = np.zeros((N, 5))
for t in range(400):
    st, upv, hb, sp, fh, slit = step(st)
    hist.append((np.asarray(upv), np.asarray(hb), np.asarray(sp), np.asarray(fh), np.asarray(slit)))
    d = (np.asarray(st.done) > 0) & (first < 0)
    first[d] = t
    why[d] = np.asarray(st.info["why"])[d]
    if (first >= 0).all():
        break
names = ("tilt", "belly", "fell", "left", "base")
shown = 0
for e in range(N):
    if first[e] < 0 or shown >= 6:
        continue
    shown += 1
    t1 = first[e]
    print(f"\nenv{e}: ended t={t1} by " + ",".join(n for n, w in zip(names, why[e]) if w > 0))
    print("  t   up    hb   speed  foot-heights(FL FR RL RR)       feet-over-slit")
    for t in range(max(0, t1 - 12), t1 + 1, 2):
        upv, hb, sp, fh, slit = (h[e] for h in hist[t])
        print(f"{t:4d} {upv:+.2f} {hb:.2f} {sp:.2f}   {np.round(fh,2)}   {slit.astype(int)}")
tot = np.array([np.asarray(h[4]).any(-1) for h in hist])  # [T, N]
print("\nSUMMARY steps with any foot over a slit, per env:", tot.sum(0).tolist())
