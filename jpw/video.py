"""Render an MP4 of a checkpoint's policy (EMA actor, deterministic) on chosen tiles of Go1Tiles.

  python -m jpw.video --ckpt runs/<run>/ckpt_best.pkl --out policy.mp4
  python -m jpw.video --ckpt ... --tiles flat:0 gap:3 stairs_up:5 --seed 1

Each tile is one episode (`type:level`), played until it ends or times out, rendered with a camera that follows the
base; the goal is the red sphere. Needs MuJoCo's offscreen renderer (MUJOCO_GL=egl or osmesa) and imageio-ffmpeg.
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from jpw import checkpoint
from jpw.envs import get_hmap, get_obs, make_env

DEFAULT_TILES = ("flat:0", "slope_up:5", "stairs_up:4", "boxes:5", "rough:6", "gap:3", "climb_up:3", "stairs_down:5")


def rollout(cfg, agent, ts, env, cell: int, seed: int):
    """One episode on tile `cell` (level * num_types + type). Returns (qpos [T, nq], goal [3], reached, steps)."""
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    act = jax.jit(lambda ts, s: agent.act(ts, get_obs(s.obs), None, get_hmap(s.obs), deterministic=True,
                                          ema=cfg.ac.ema > 0))
    key = jax.random.split(jax.random.PRNGKey(seed), 1)
    state = reset(jnp.concatenate([key, jnp.asarray([[cell]], key.dtype)], -1))
    goal = np.asarray(state.info["goal"][0])
    qpos = [np.asarray(state.data.qpos[0])]
    for _ in range(cfg.env.episode_length):
        state = step(state, act(ts, state))
        if float(state.done[0]) > 0:
            break
        qpos.append(np.asarray(state.data.qpos[0]))
    reached = float(state.info["goal_dist"][0]) < 0.5
    return np.stack(qpos), goal, reached, len(qpos)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="policy.mp4")
    p.add_argument("--tiles", nargs="*", default=list(DEFAULT_TILES), help="type:level, e.g. gap:3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--size", type=int, nargs=2, default=(480, 360), metavar=("W", "H"))
    args = p.parse_args(argv)

    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw

    cfg, spec, agent, ts, meta = checkpoint.load(args.ckpt)
    cfg.env.num_envs, cfg.env.domain_randomization, cfg.env.hmap_noise = 1, False, 0.0
    env = make_env(cfg.env)
    base = env.unwrapped
    agent.task, agent.hm_fn = base._goal_reward, base._hm_pose_fn
    types = base._grid.types
    model = base._mj_model
    w, h = args.size
    model.vis.global_.offwidth, model.vis.global_.offheight = max(w, model.vis.global_.offwidth), max(h, model.vis.global_.offheight)
    # The scene has no light and a dark textured floor, so the default render is almost black: brighten the headlight
    # and give the floor a plain light colour (render-only, the physics model is untouched).
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:], model.vis.headlight.specular[:] = 0.55, 0.85, 0.3
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    model.geom_matid[floor] = -1
    model.geom_rgba[floor] = [0.66, 0.62, 0.55, 1.0]
    model.vis.rgba.haze[:] = [0.7, 0.8, 0.9, 1.0]
    renderer = mujoco.Renderer(model, height=h, width=w)
    data = mujoco.MjData(model)
    stride = max(1, round(1.0 / (base.dt * args.fps)))
    print(f"loaded {args.ckpt} (it={meta['it']}); {len(args.tiles)} tiles, one frame every {stride} steps", flush=True)

    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=7, macro_block_size=1)
    for n, spec_str in enumerate(args.tiles):
        kind, level = spec_str.split(":")
        cell = int(level) * len(types) + types.index(kind)
        qpos, goal, reached, steps = rollout(cfg, agent, ts, env, cell, args.seed + n)
        gz = float(base._field.height(goal[0], goal[1]))
        label = f"{kind} L{level}  {'reached the goal' if reached else 'ended'} ({steps} steps)"
        print(label, flush=True)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 2.2, 140.0, -22.0
        for t in range(0, len(qpos), stride):
            data.qpos[:] = qpos[t]
            mujoco.mj_forward(model, data)
            cam.lookat[:] = qpos[t][:3]
            renderer.update_scene(data, camera=cam)
            scn = renderer.scene
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.12, 0, 0]),
                                np.array([goal[0], goal[1], gz + 0.15]), np.eye(3).reshape(-1), np.array([1, 0, 0, 1], np.float32))
            scn.ngeom += 1
            img = Image.fromarray(renderer.render())
            ImageDraw.Draw(img).text((8, 6), label, fill=(255, 255, 255))
            writer.append_data(np.asarray(img))
    writer.close()
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
