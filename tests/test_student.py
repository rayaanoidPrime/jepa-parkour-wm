"""Deployable student (jpw.student) pieces that run without a simulator: network shapes, the sensor state machine
(history, terrain latency, odometry reset) and the pose helper of jpw.depth."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jpw import go1_state
from jpw.depth import depth_noise, quat_from_yaw_gravity
from jpw.student import PROP, PROP_DIM, Sensors, StudentCfg, StudentNet

N, HM = 4, (12, 8)


def fake_state(t, n=N):
    """An env state whose observation encodes the step index t (state[...] = t) and whose heightmap reads t."""
    state = jnp.full((n, 48), float(t))
    priv = jnp.zeros((n, go1_state.GOAL_OBS_DIM - 48 - 5))
    extra = jnp.tile(jnp.array([1.0, 0.0, 0.0, 1.0, 0.5]), (n, 1))
    aux = jnp.zeros((n, 19)).at[:, 3].set(1.0)
    return SimpleNamespace(obs={"state": state, "privileged_state": priv, "extra": extra,
                                "heightmap": jnp.full((n, *HM), float(t))},
                           info={"aux": aux, "goal": jnp.tile(jnp.array([2.0, 0.0, 0.0]), (n, 1))})


@pytest.mark.parametrize("terrain", ["hmap", "none"])
def test_sensors_history_latency_and_reset(terrain):
    cfg = StudentCfg(terrain=terrain, hist=3, latency=2, hmap_cell_std=0.0, hmap_offset_std=0.0, hmap_drop_p=0.0,
                     odo_xy_std=0.1)
    s = Sensors(cfg, None, 0.02)
    ps = s.init(N, HM)
    first = jnp.ones(N, bool)
    key = jax.random.PRNGKey(0)
    for t in range(5):
        key, k = jax.random.split(key)
        ps, (hist, goal, terr) = s.observe(ps, fake_state(t), first, k)
        first = jnp.zeros(N, bool)
    assert hist.shape == (N, 3, PROP_DIM)
    np.testing.assert_allclose(hist[0, :, 0], [2, 3, 4])               # last 3 proprio vectors, oldest first
    if terrain == "hmap":
        np.testing.assert_allclose(terr[0, 0, 0], 2.0)                  # terrain 2 steps old
    assert goal.shape == (N, 5) and float(jnp.abs(ps["odo"]).sum()) > 0  # odometry has drifted
    ps, (hist, goal, terr) = s.observe(ps, fake_state(9), jnp.array([True, False, False, False]), key)
    np.testing.assert_allclose(hist[0, :, 0], [9, 9, 9])                # a new episode refills the history
    np.testing.assert_allclose(hist[1, :, 0], [3, 4, 9])
    assert float(jnp.abs(ps["odo"][0]).sum()) == 0.0                     # and resets the odometry
    if terrain == "hmap":
        np.testing.assert_allclose(terr[0, 0, 0], 9.0)
        np.testing.assert_allclose(terr[1, 0, 0], 2.0 + 1.0)


@pytest.mark.parametrize("terrain,shape", [("depth", (58, 87)), ("hmap", HM), ("none", (1, 1))])
def test_student_net_shapes(terrain, shape):
    cfg = StudentCfg(terrain=terrain, hidden=64, depth=2)
    net = StudentNet(cfg, 12)
    args = (jnp.zeros((5, cfg.hist, PROP_DIM)), jnp.zeros((5, 5)), jnp.ones((5, *shape)))
    p = net.init(jax.random.PRNGKey(0), *args)
    a = net.apply(p, *args)
    assert a.shape == (5, 12) and bool(jnp.all(jnp.abs(a) < 1))


def test_prop_slice_excludes_linvel_and_command():
    assert PROP == slice(3, 45) and PROP_DIM == 42


def test_quat_from_yaw_gravity_roundtrip():
    yaw = jnp.array([0.3, -2.0])
    g = jnp.array([[-0.2, 0.1, -0.97], [0.0, 0.0, -1.0]])
    q = quat_from_yaw_gravity(yaw, g)
    np.testing.assert_allclose(go1_state.yaw_from_quat(q), yaw, atol=1e-5)
    w, x, y, z = [q[:, i] for i in range(4)]
    R = jnp.stack([jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                   jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                   jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    gb = jnp.einsum("nji,j->ni", R, jnp.array([0.0, 0.0, -1.0]))       # world gravity in the body frame
    np.testing.assert_allclose(gb, g / jnp.linalg.norm(g, axis=-1, keepdims=True), atol=1e-5)


def test_depth_noise_clips_and_drops():
    d = jnp.full((2, 10, 10), 1.0).at[:, :, 5:].set(2.5)
    out = depth_noise(d, jax.random.PRNGKey(0), 3.0, hole_p=0.1)
    assert out.shape == d.shape and float(out.max()) <= 3.0
    assert 0 < float((out == 0).mean()) < 0.5


def test_recurrent_student_net_and_reset():
    from jpw.student import act, init_hidden, init_params
    cfg = StudentCfg(terrain="hmap", hidden=64, depth=2, rnn=32)
    net = StudentNet(cfg, 12)
    p = init_params(net, cfg, jax.random.PRNGKey(0), HM)
    inp = (jax.random.normal(jax.random.PRNGKey(1), (3, cfg.hist, PROP_DIM)), jnp.ones((3, 5)), jnp.ones((3, *HM)))
    h0 = init_hidden(cfg, 3)
    h1, a1 = act(net, cfg, p, h0, jnp.ones(3, bool), inp)
    assert h1.shape == (3, 32) and a1.shape == (3, 12) and bool(jnp.all(jnp.abs(a1) < 1))
    h2, a2 = act(net, cfg, p, h1, jnp.zeros(3, bool), inp)       # memory: same input, different hidden -> new action
    assert float(jnp.abs(a2 - a1).max()) > 1e-6
    h3, a3 = act(net, cfg, p, h2, jnp.ones(3, bool), inp)         # a new episode resets the memory
    np.testing.assert_allclose(a3, a1, atol=1e-6)
    np.testing.assert_allclose(h3, h1, atol=1e-6)


def test_feedforward_act_matches_apply():
    from jpw.student import act, init_hidden, init_params
    cfg = StudentCfg(terrain="none", hidden=64, depth=2)
    net = StudentNet(cfg, 12)
    p = init_params(net, cfg, jax.random.PRNGKey(0), (1, 1))
    inp = (jnp.ones((2, cfg.hist, PROP_DIM)), jnp.ones((2, 5)), jnp.zeros((2, 1, 1)))
    _, a = act(net, cfg, p, init_hidden(cfg, 2), jnp.zeros(2, bool), inp)
    np.testing.assert_allclose(a, net.apply(p, *inp))
