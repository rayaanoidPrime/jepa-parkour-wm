"""Batched head depth camera for the deployable student (docs/PLAN_DEPLOY.md sections 3.3 and 3.7).

The terrain is ray-traced by MuJoCo Warp's batch renderer (heightfield supported, NVIDIA only) in a small standalone scene:
the Go1Tiles heightfield plus one free body carrying the camera. `DepthCamera(...)(pos, quat)` is a JAX function (a Warp
`jax_callable`), so it can be called inside `jax.jit` and `jax.lax.scan` (collection and imagination), but not under
`jax.vmap`: call it on the whole batch. It never carries gradients (the student learns through the dynamics, as in
Super Visual Mimic). Needs the `.[depth]` extra (mujoco 4.1 + mujoco-warp); everything else in jpw runs without it.

Depth is z-depth (along the optical axis) in metres, misses and ranges beyond `max_range` read `max_range`.
The noise model (`depth_noise`) and the pose helpers are pure JAX and are also used without the renderer.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def quat_from_yaw_gravity(yaw, g_b):
    """Base orientation (w, x, y, z) from the heading angle and the body-frame gravity direction (roll and pitch):
    used for imagined poses, where only the yaw and the decoded gravity are known."""
    g = g_b / (jnp.linalg.norm(g_b, axis=-1, keepdims=True) + 1e-8)
    pitch = jnp.arcsin(jnp.clip(g[..., 0], -1.0, 1.0))
    roll = jnp.arctan2(-g[..., 1], -g[..., 2])
    cy, sy = jnp.cos(yaw / 2), jnp.sin(yaw / 2)
    cp, sp = jnp.cos(pitch / 2), jnp.sin(pitch / 2)
    cr, sr = jnp.cos(roll / 2), jnp.sin(roll / 2)
    return jnp.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                      cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)


def depth_noise(depth, key, max_range, min_range=0.3, pix_std=0.03, offset_std=0.03, hole_p=0.02, edge_p=0.3,
                edge_thresh=0.15):
    """Super Visual Mimic-style depth corruption (Table 4 of arXiv 2612.23596, distributions not stated there): per-pixel
    Gaussian noise and a per-image offset (std 3 cm each), random holes, dropout of pixels at depth edges; then clip to
    [min_range, max_range] and dropped pixels read 0. depth [..., H, W]."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    lead = depth.shape[:-2]
    d = depth + pix_std * jax.random.normal(k1, depth.shape) + offset_std * jax.random.normal(k2, lead + (1, 1))
    gx = jnp.abs(jnp.diff(depth, axis=-1, append=depth[..., -1:]))
    gy = jnp.abs(jnp.diff(depth, axis=-2, append=depth[..., -1:, :]))
    edge = jnp.maximum(gx, gy) > edge_thresh
    drop = (jax.random.uniform(k3, depth.shape) < hole_p) | (edge & (jax.random.uniform(k4, depth.shape) < edge_p))
    d = jnp.clip(d, min_range, max_range)
    return jnp.where(drop, 0.0, d)


def normalise_depth(depth, max_range):
    """[0, max_range] m -> [0, 1] network input (0 = no return)."""
    return depth / max_range


class DepthCamera:
    """Head-mounted depth camera over a MuJoCo heightfield, rendered by MuJoCo Warp, callable from jitted JAX.

    hfield_data [nrow, ncol] in [0, 1], hfield_size (sx, sy, sz, base), hfield_pos (x, y, z) as in the MuJoCo model.
    Camera: `mount` metres in the base frame, looking forward and `pitch_deg` down, vertical field of view `fovy`.
    """

    def __init__(self, hfield_data, hfield_size, hfield_pos, width=87, height=58, fovy=58.0, pitch_deg=30.0,
                 mount=(0.27, 0.0, 0.05), znear=0.02, max_range=3.0):
        import mujoco
        import warp as wp
        import mujoco_warp as mjw

        self.W, self.H, self.max_range = int(width), int(height), float(max_range)
        data = np.asarray(hfield_data, np.float32)
        nr, nc = data.shape
        spec = mujoco.MjSpec()
        hf = spec.add_hfield(name="hf", nrow=nr, ncol=nc, size=[float(x) for x in hfield_size])
        hf.userdata = data.reshape(-1).tolist()
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="hf", pos=[float(x) for x in hfield_pos],
                                group=0)
        b = spec.worldbody.add_body(name="base", pos=[0, 0, 1])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], group=3)   # not rendered
        p = np.deg2rad(pitch_deg)
        fwd = np.array([np.cos(p), 0.0, -np.sin(p)])
        right = np.array([0.0, -1.0, 0.0])
        up = np.cross(right, fwd)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([right, up, -fwd], 1).flatten())   # MuJoCo cameras look along -z
        b.add_camera(name="depth", pos=list(mount), quat=list(q), fovy=fovy, resolution=[self.W, self.H])
        mjm = spec.compile()
        a = mjm.hfield_adr[0]
        mjm.hfield_data[a:a + nr * nc] = data.reshape(-1)   # userdata only satisfies the compiler; set the heights
        # the near/far planes are relative to the model extent (~119 m for the tile grid): set them in metres
        mjm.vis.map.znear = znear / mjm.stat.extent
        mjm.vis.map.zfar = 4.0 * max_range / mjm.stat.extent
        self._mujoco, self._wp, self._mjw, self.mjm = mujoco, wp, mjw, mjm
        self.m = mjw.put_model(mjm)
        self._ctx: dict[int, tuple] = {}

        W, H, R = self.W, self.H, self.max_range

        @wp.kernel
        def _extract(src: wp.array2d(dtype=wp.float32), adr: int, out: wp.array3d(dtype=wp.float32)):
            w, pix = wp.tid()
            v = src[w, adr + pix]
            if v <= 0.0 or v > R:
                v = R
            out[w, pix // W, pix % W] = v

        def _render(qpos: wp.array2d(dtype=wp.float32), depth: wp.array3d(dtype=wp.float32)):
            n = qpos.shape[0]
            d, rc, adr = self.context(n)
            wp.copy(d.qpos, qpos)
            mjw.kinematics(self.m, d)
            mjw.camlight(self.m, d)
            mjw.refit_bvh(self.m, d, rc)
            mjw.render(self.m, d, rc)
            wp.launch(_extract, dim=(n, H * W), inputs=[rc.depth_data, adr], outputs=[depth])

        jc = getattr(wp, "jax_callable", None)
        mode = getattr(wp, "JaxCallableGraphMode", None)
        if jc is None:
            from warp.jax_experimental.ffi import GraphMode as mode, jax_callable as jc  # older Warp
        self._call = jc(_render, num_outputs=1, graph_mode=mode.NONE, vmap_method=None)

    @classmethod
    def from_env(cls, env, **kw):
        """Build from the unwrapped Go1Tiles env (its MuJoCo model holds the terrain heightfield)."""
        import mujoco
        m = env._mj_model
        g = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD][0]
        h = m.geom_dataid[g]
        nr, nc, a = m.hfield_nrow[h], m.hfield_ncol[h], m.hfield_adr[h]
        return cls(m.hfield_data[a:a + nr * nc].reshape(nr, nc), m.hfield_size[h], m.geom_pos[g], **kw)

    def context(self, n: int):
        """(warp Data, render context, depth buffer offset) for a batch of n cameras, created once per n."""
        if n not in self._ctx:
            mjw, mujoco = self._mjw, self._mujoco
            d = mjw.put_data(self.mjm, mujoco.MjData(self.mjm), nworld=n)
            rc = mjw.create_render_context(self.mjm, nworld=n, cam_res=(self.W, self.H), render_rgb=False,
                                           render_depth=True, enabled_geom_groups=[0])
            self._ctx[n] = (d, rc, int(rc.depth_adr.numpy()[0]))
        return self._ctx[n]

    def __call__(self, pos, quat):
        """pos [N, 3], quat [N, 4] (w, x, y, z) of the base -> depth [N, H, W] in metres (no gradient)."""
        n = pos.shape[0]
        self.context(n)
        qpos = jax.lax.stop_gradient(jnp.concatenate([pos, quat], -1).astype(jnp.float32))
        (out,) = self._call(qpos, output_dims={"depth": (n, self.H, self.W)})
        return out
