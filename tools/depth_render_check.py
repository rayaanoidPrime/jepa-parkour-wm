"""Check MuJoCo Warp's batch depth renderer on the Go1Tiles heightfield (PLAN_DEPLOY P1), tested 2026-12-16.

Runs in a SEPARATE venv (mujoco 4.1.0, mujoco-warp 4.1.0, warp-lang 1.20.1, jax 0.12.1; NVIDIA only), because our
simulator pins mujoco 3.3.7. First export the heightfield from the working venv:

    python -c "<see docs/PLAN_DEPLOY.md P1>"   # writes /marimo/tiles_hfield.npz (data, size, pos, nrow, ncol)

Then: python tools/depth_render_check.py [W H]. Prints the per-pixel error against CPU mujoco.mj_ray and the batch render time.
Result on an RTX PRO 6000: z-depth (along the camera axis) matches mj_ray to <0.3 mm; 2048 worlds of 87x58 in ~3.1 ms.
The near plane is relative to the model extent (118.9 m for the tile grid): set vis.map.znear explicitly or every hit
closer than ~1.2 m is dropped.
"""

import time, sys
import numpy as np
import mujoco
import warp as wp
import mujoco_warp as mjw

z = np.load("/marimo/tiles_hfield.npz")
nr, nc = int(z["nrow"]), int(z["ncol"])
size, pos = z["size"], z["pos"]
W, H, FOVY = int(sys.argv[1]) if len(sys.argv) > 1 else 87, int(sys.argv[2]) if len(sys.argv) > 2 else 58, 58.0

spec = mujoco.MjSpec()
hf = spec.add_hfield(name="hf", nrow=nr, ncol=nc, size=list(size))
hf.userdata = z["data"].reshape(-1).astype(np.float32).tolist()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="hf", pos=list(pos), group=0)
b = spec.worldbody.add_body(name="robot", pos=[0, 0, 1])
b.add_freejoint()
b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.1, 0.05], group=3)
# head camera, 0.27 m ahead of the base, looking forward and 30 deg down (MuJoCo cameras look along -z)
pitch = np.deg2rad(30)
# camera frame: x right, y up, -z forward. Rotate so -z = (cos p, 0, -sin p) in the body frame.
fwd = np.array([np.cos(pitch), 0, -np.sin(pitch)]); right = np.array([0, -1, 0]); up = np.cross(right, fwd)
R = np.stack([right, up, -fwd], 1)
q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
b.add_camera(name="depth", pos=[0.27, 0, 0.05], quat=list(q), fovy=FOVY, resolution=[W, H])
mjm = spec.compile()
adr = mjm.hfield_adr[0]
mjm.hfield_data[adr:adr + nr * nc] = z["data"].reshape(-1)
print("extent", mjm.stat.extent, "znear(rel)", mjm.vis.map.znear, "zfar(rel)", mjm.vis.map.zfar)
mjm.vis.map.znear = 0.02 / mjm.stat.extent
mjm.vis.map.zfar = 50.0 / mjm.stat.extent
print(f"model ok: hfield {nr}x{nc}, size {size}, camera {W}x{H} fovy {FOVY}")

def terrain_z(x, y):
    # hfield: x spans [pos-sx, pos+sx] over ncol, y over nrow; elevation = pos_z + data * size_z
    c = np.clip(((x - (pos[0] - size[0])) / (2 * size[0]) * (nc - 1)).round().astype(int), 0, nc - 1)
    r = np.clip(((y - (pos[1] - size[1])) / (2 * size[1]) * (nr - 1)).round().astype(int), 0, nr - 1)
    return pos[2] + z["data"][r, c] * size[2]

def poses(n, rng):
    x = rng.uniform(pos[0] - size[0] + 2, pos[0] + size[0] - 2, n)
    y = rng.uniform(pos[1] - size[1] + 2, pos[1] + size[1] - 2, n)
    yaw = rng.uniform(-np.pi, np.pi, n)
    qpos = np.zeros((n, 7))
    qpos[:, 0], qpos[:, 1], qpos[:, 2] = x, y, terrain_z(x, y) + 0.32
    qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    return qpos

rng = np.random.default_rng(0)


NW = 4
qp = poses(NW, rng)
m = mjw.put_model(mjm)
mjd = mujoco.MjData(mjm)
d = mjw.put_data(mjm, mjd, nworld=NW)
d.qpos.assign(qp.astype(np.float32))
mjw.kinematics(m, d); mjw.camlight(m, d)
f = 0.5 * H / np.tan(np.deg2rad(FOVY) / 2)
geomgroup = np.array([1, 0, 0, 0, 0, 0], np.uint8)
rc = mjw.create_render_context(mjm, nworld=NW, cam_res=(W, H), render_rgb=False, render_depth=True, enabled_geom_groups=[0])
mjw.refit_bvh(m, d, rc); mjw.render(m, d, rc)
a0 = int(rc.depth_adr.numpy()[0])
dep = rc.depth_data.numpy()[:, a0:a0 + W * H].reshape(NW, H, W)
allr, allz, allp = [], [], []
for w in range(NW):
    mjd.qpos[:] = qp[w]; mujoco.mj_kinematics(mjm, mjd); mujoco.mj_camlight(mjm, mjd)
    cp, cR = mjd.cam_xpos[0].copy(), mjd.cam_xmat[0].reshape(3, 3).copy()
    ref = np.full((H, W), -1.0); refz = np.full((H, W), -1.0)
    for v in range(H):
        for u in range(W):
            dc = np.array([(u + 0.5 - W / 2) / f, -(v + 0.5 - H / 2) / f, -1.0])
            dw = cR @ (dc / np.linalg.norm(dc))
            gid = np.zeros(1, np.int32)
            r = mujoco.mj_ray(mjm, mjd, cp, dw, geomgroup, 1, -1, gid)
            ref[v, u] = r; refz[v, u] = r / np.linalg.norm(dc) if r > 0 else -1
    mk = (ref > 0) & (ref < 10) & (dep[w] > 0)
    allr.append(np.abs(dep[w][mk] - ref[mk])); allz.append(np.abs(dep[w][mk] - refz[mk])); allp.append(np.abs(dep[w][mk] - refz[mk]) / refz[mk])
    print(f"w{w}: warp miss {float((dep[w] <= 0).mean()):.3f}, ref miss {float((ref < 0).mean()):.3f}, compared {int(mk.sum())} px")
allr, allz, allp = map(np.concatenate, (allr, allz, allp))
print(f"|warp - ray distance|: median {np.median(allr):.4f} p95 {np.percentile(allr,95):.4f}")
print(f"|warp - z-depth|     : median {np.median(allz):.4f} p95 {np.percentile(allz,95):.4f} max {allz.max():.4f}; relative p95 {np.percentile(allp,95):.4f}")

# ---- throughput
for NW in [256, 1024, 2048]:
    try:
        qp = poses(NW, rng)
        d = mjw.put_data(mjm, mujoco.MjData(mjm), nworld=NW)
        d.qpos.assign(qp.astype(np.float32))
        rc = mjw.create_render_context(mjm, nworld=NW, cam_res=(W, H), render_rgb=False, render_depth=True, enabled_geom_groups=[0])
        dep = wp.zeros((NW, H, W), dtype=float)
        def step():
            mjw.kinematics(m, d); mjw.camlight(m, d); mjw.refit_bvh(m, d, rc); mjw.render(m, d, rc); mjw.get_depth(rc, 0, 1.0, dep)
        step(); wp.synchronize()
        t = time.time(); K = 20
        for _ in range(K):
            step()
        wp.synchronize(); dt = (time.time() - t) / K
        print(f"nworld {NW}: {dt*1e3:.2f} ms per batch render ({NW/dt:,.0f} images/s, {NW*W*H/dt/1e9:.2f} Gpix/s)")
    except Exception as e:
        print(f"nworld {NW}: FAILED {type(e).__name__}: {e}")

print("DONE")
