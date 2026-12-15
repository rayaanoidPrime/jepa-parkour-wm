"""The grounded goal-task agent on synthetic Go1-shaped data (no MuJoCo): update runs, is finite, the actor
gets gradient through pose integration + heightmap lookups, and the terrain features really enter the model."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jpw import go1_state as gs
from jpw import goal_task as gt
from jpw import replay
from jpw.agent import Agent
from jpw.config import Config, build_config
from jpw.spec import Spec

N, T = 8, 24


def _spec():
    return Spec(obs_dim=gs.GOAL_OBS_DIM, act_dim=12, hmap_shape=(12, 8), contact_dim=4, aux_dim=19)


def _cfg(extra=()):
    return build_config(None, ["wm.latent_dim=16", "wm.hidden=32", "wm.depth=2", "ac.hidden=32", "ac.depth=2",
                               "wm.batch=8", "ac.batch=8", "wm.pred_horizon=3", "ac.horizon=5", "wm.cnn_channels=4",
                               "ac.fixed_std=0.1", "ac.ent_coef=0.0",
                               "train.wm_updates=2", "train.ac_updates=2", "train.lr_decay_iters=50",
                               "ac.grad_clip_value=0.1", "ac.beta2=0.95", "ac.ema=0.99", *extra])


def _agent(cfg=None):
    spec = _spec()
    agent = Agent(cfg or _cfg(), spec)
    ground = lambda x, y: 0.1 * jnp.sin(x)  # a bumpy test terrain
    agent.task = gt.GoalReward(np.zeros(12), -np.ones(12), np.ones(12), ground, pit_z=-5.0)

    def hm_fn(pos, yaw):  # heightmap of the bumpy terrain at the pose, same layout as the real one
        gx, gy = np.meshgrid(np.linspace(-0.2, 1.2, 12), np.linspace(-0.5, 0.5, 8), indexing="ij")
        c, s = jnp.cos(yaw)[..., None, None], jnp.sin(yaw)[..., None, None]
        wx = pos[..., 0, None, None] + c * gx - s * gy
        return ground(wx, 0.0) - pos[..., 2, None, None] + 0.27

    agent.hm_fn = hm_fn
    if agent.cfg.wm.foot_feat:
        n, res = agent.cfg.wm.foot_feat, agent.cfg.wm.foot_res
        o = (np.arange(n) - (n - 1) / 2) * res
        gx, gy = np.meshgrid(o, o, indexing="ij")

        def foot_fn(feet_xy, feet_z, yaw):
            c, s = jnp.cos(yaw)[..., None, None, None], jnp.sin(yaw)[..., None, None, None]
            wx = feet_xy[..., 0, None, None] + c * gx - s * gy
            return jnp.clip(ground(wx, 0.0) - feet_z[..., None, None], -0.5, 0.5)

        agent.foot_fn = foot_fn
    return agent, spec


def _buffer(spec, seed=0):
    rng = np.random.default_rng(seed)
    rb = replay.init(T, N, spec)
    obs = rng.normal(size=(T, N, spec.obs_dim)).astype(np.float32) * 0.3
    obs[..., 102:105] = np.array([0.0, 0.0, -1.0]) + 0.05 * rng.normal(size=(T, N, 3))  # gravity ~ upright
    yaw = rng.uniform(-0.2, 0.2, (T, N))
    obs[..., gs.GOAL] = np.stack([rng.uniform(2, 3, (T, N)), rng.uniform(-0.3, 0.3, (T, N)), np.sin(yaw) * 0,
                                  np.ones((T, N)), rng.uniform(0.2, 1.0, (T, N))], -1)
    aux = np.zeros((T, N, 19), np.float32)
    aux[..., :3] = np.stack([rng.uniform(0, 2, (T, N)), rng.uniform(-0.5, 0.5, (T, N)), np.full((T, N), 0.35)], -1)
    aux[..., 3], aux[..., 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    aux[..., 9:19:3] = rng.uniform(0, 0.05, (T, N, 4))
    chunk = {"obs": obs, "act": rng.uniform(-1, 1, (T, N, 12)), "rew": np.zeros((T, N)), "done": np.zeros((T, N)),
             "trunc": np.zeros((T, N)), "hmap": rng.normal(size=(T, N, 12, 8)) * 0.05,
             "contact": rng.uniform(size=(T, N, 4)) > 0.5, "aux": aux}
    return replay.add_chunk(rb, {k: jnp.asarray(v, jnp.float32) for k, v in chunk.items()})


def _moved(a, b):
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def test_update_is_finite_and_trains_the_actor():
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    ts2, m = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(1))
    for k in ("wm/loss", "wm/phys", "ac/actor_loss", "ac/imag_return", "ac/actor_grad_norm", "wm/contact",
              "wm/contact_acc", "wm/contact_event_acc", "ac/imag_contact"):
        assert k in m and np.isfinite(float(m[k])), k
    assert float(m["ac/actor_grad_norm"]) > 0
    assert _moved(ts.actor, ts2.actor) > 0


def test_actor_input_has_goal_and_terrain_features():
    agent, spec = _agent()
    assert agent.ext_dim == gt.GOAL_FEAT_DIM + 96
    ts = agent.init(jax.random.PRNGKey(0))
    obs = jnp.zeros((3, spec.obs_dim)).at[:, gs.GOAL].set(jnp.array([2.0, 0.0, 0.0, 1.0, 0.5]))
    hm0, hm1 = jnp.zeros((3, 12, 8)), jnp.ones((3, 12, 8)) * 0.3
    a0 = agent.act(ts, obs, None, hm0, deterministic=True)
    a1 = agent.act(ts, obs, None, hm1, deterministic=True)
    a2 = agent.act(ts, obs.at[:, gs.GOAL].set(jnp.array([0.0, 2.0, 0.5, 0.9, 0.1])), None, hm0, deterministic=True)
    assert a0.shape == (3, 12)
    assert float(jnp.abs(a0 - a1).max()) > 0 and float(jnp.abs(a0 - a2).max()) > 0  # both inputs matter


def test_decoded_only_reads_the_decoded_state_not_the_exact_one():
    """ac.decoded_only: the real-env policy input is decode(encode(obs)) -- it equals the imagination input at step 0,
    ignores the aux-only (privileged) foot positions, and the flag can be switched on after the agent is built (eval)."""
    agent, spec = _agent(_cfg(["ac.state_input=true"]))
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    obs, hm, aux = (b.data[k][0, :4].astype(jnp.float32) for k in ("obs", "hmap", "aux"))
    exact = agent.real_pol_base(ts.wm, obs, hm, aux)
    agent.cfg.ac.decoded_only = True
    dec = agent.real_pol_base(ts.wm, obs, hm, aux)
    want = agent.pol_input(ts.wm, agent.encode(ts.wm, obs, hm), obs[..., 81:93], obs[..., gs.CONTACT])
    assert dec.shape == exact.shape
    np.testing.assert_allclose(np.asarray(dec), np.asarray(want), rtol=1e-5, atol=1e-6)
    assert float(jnp.abs(dec - exact).max()) > 0
    dec2 = agent.real_pol_base(ts.wm, obs, hm, aux.at[..., 7:19].add(0.3))  # feet positions live only in aux
    np.testing.assert_allclose(np.asarray(dec2), np.asarray(dec), rtol=1e-6, atol=1e-6)
    assert agent.act(ts, obs, None, hm, deterministic=True, aux=aux).shape == (4, 12)
    ts2, m = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_loss"]))
    with pytest.raises(ValueError):
        Agent(_cfg(["ac.decoded_only=true"]), spec)  # needs state_input


def test_feet_z_can_be_dropped_from_the_decoder_loss_and_the_policy_input():
    from jpw.agent import FEET_Z

    agent, spec = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true", "wm.feet_z_weight=0", "ac.mask_feet_z=true"]))
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    obs, hm, aux = (b.data[k][0, :4].astype(jnp.float32) for k in ("obs", "hmap", "aux"))
    base = agent.real_pol_base(ts.wm, obs, hm, aux)
    assert float(jnp.abs(base[..., FEET_Z]).max()) == 0.0 and float(jnp.abs(base).max()) > 0
    batch = replay.sample(b, jax.random.PRNGKey(2), 8, agent.cfg.wm.pred_horizon + 1)
    moved = {**batch, "aux": batch["aux"].at[..., 9:19:3].add(0.5)}       # shift only the feet's world z
    l0, _ = agent.wm_loss(ts.wm, ts.wm_target, batch, jax.random.PRNGKey(3))
    l1, _ = agent.wm_loss(ts.wm, ts.wm_target, moved, jax.random.PRNGKey(3))
    # feet z also enters feet_rel (relative to the base), so only the absolute part may be ignored: compare against a weighted run
    agent_w, _ = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true"]))
    l0w, _ = agent_w.wm_loss(ts.wm, ts.wm_target, batch, jax.random.PRNGKey(3))
    l1w, _ = agent_w.wm_loss(ts.wm, ts.wm_target, moved, jax.random.PRNGKey(3))
    assert abs(float(l1) - float(l0)) < abs(float(l1w) - float(l0w))
    ts2, m = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_loss"]))


def test_dynamics_step_depends_on_the_terrain_features():
    from jpw.models import WorldModel

    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    z, a = jnp.ones((2, 16)), jnp.zeros((2, 12))
    step = lambda params, tf: agent.wm.apply(params, z, a, tf, method=WorldModel.step)
    # the output layer is not zero-initialised, so the terrain input matters already at init; check after training too
    assert float(jnp.abs(step(ts.wm, jnp.zeros((2, 96))) - step(ts.wm, jnp.ones((2, 96)) * 0.5)).max()) > 0
    ts2, _ = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(2))
    assert float(jnp.abs(step(ts2.wm, jnp.zeros((2, 96))) - step(ts2.wm, jnp.ones((2, 96)) * 0.5)).max()) > 0


def test_pose_gradient_reaches_the_actor_through_the_heightmap():
    """The return must depend on the action through (action -> velocity -> pose -> terrain lookup)."""
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    b = replay.sample(_buffer(spec), jax.random.PRNGKey(3), 8, 1)
    obs0, aux0, hm0 = b["obs"][:, 0], b["aux"][:, 0], b["hmap"][:, 0]
    z0 = agent.encode(ts.wm, obs0, hm0)

    def f(actor_params):
        _, _, rs, _, _, _, _, _ = agent._rollout(ts, actor_params, z0, obs0, aux0, jax.random.split(jax.random.PRNGKey(4), 5))
        return rs.sum()

    g = jax.grad(f)(ts.actor)
    gn = float(jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(g))))
    assert np.isfinite(gn) and gn > 0


def test_agent_rejects_envs_that_are_not_go1_tiles():
    with pytest.raises(ValueError, match="Go1Tiles observation"):
        Agent(_cfg(), Spec(obs_dim=171, act_dim=12, hmap_shape=(12, 8), contact_dim=4, aux_dim=19))
    with pytest.raises(ValueError, match="contact"):
        Agent(_cfg(), Spec(obs_dim=gs.GOAL_OBS_DIM, act_dim=12, hmap_shape=(12, 8), contact_dim=0, aux_dim=19))


def test_tile_bounds_enter_the_soft_termination():
    rw = gt.GoalReward(np.zeros(12), -np.ones(12), np.ones(12), lambda x, y: jnp.zeros_like(x), tile_size=8.0)
    g = jnp.asarray([[0.0, 0.0, -1.0]])
    tile = jnp.asarray([[4.0, 4.0]])
    inside = rw.soft_termination(jnp.asarray([[5.0, 4.0, 0.3]]), g, tile_xy=tile)
    outside = rw.soft_termination(jnp.asarray([[8.5, 4.0, 0.3]]), g, tile_xy=tile)
    assert float(inside[0]) < 0.01 and float(outside[0]) > 0.99


def test_fixed_action_std():
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    _, std = agent.actor.apply(ts.actor, jnp.zeros((3, 16 + agent.ext_dim)))
    np.testing.assert_allclose(np.asarray(std), 0.1)


def test_stabilisers_ema_decay_clip_run_and_the_ema_lags():
    """EMA actor, cosine LR decay, element-wise clip and beta2 run in the update; the EMA is not a copy."""
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    assert _moved(ts.actor, ts.actor_ema) == 0
    update = jax.jit(agent.update)
    rb = _buffer(spec)
    for i in range(3):
        ts, m = update(ts, rb, jax.random.PRNGKey(10 + i))
    assert np.isfinite(float(m["ac/actor_loss"]))
    diff = _moved(ts.actor, ts.actor_ema)
    assert diff > 0 and np.isfinite(diff)
    obs, hm = jnp.zeros((2, spec.obs_dim)), jnp.zeros((2, 12, 8))
    a_raw = agent.act(ts, obs, None, hm, deterministic=True)
    a_ema = agent.act(ts, obs, None, hm, deterministic=True, ema=True)
    assert a_raw.shape == a_ema.shape == (2, 12)


def test_checkpoint_configs_from_earlier_versions_still_load():
    """Config / Spec dicts with keys that no longer exist (removed options) are accepted and the rest is kept."""
    d = _cfg().to_dict()
    d["ac"]["asymmetric"], d["wm"]["student_coef"], d["env"]["goal_task"] = False, 1.0, True
    d["train"]["init_data"] = ""
    cfg = Config.from_dict(d)
    assert cfg == _cfg()
    s = _spec().to_dict()
    s["prop_dim"] = 48
    assert Spec.from_dict(s) == _spec()


def test_nan_guard_skips_an_update_on_poisoned_data():
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    rb = _buffer(spec)
    rb = rb.replace(data={**rb.data, "obs": jnp.full_like(rb.data["obs"], jnp.nan)})                  # every sampled row is non-finite
    ts2, m = jax.jit(agent.update)(ts, rb, jax.random.PRNGKey(1))
    assert float(m["train/skipped"]) == 1.0
    for a, b in zip(jax.tree_util.tree_leaves(ts), jax.tree_util.tree_leaves(ts2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))       # train state untouched, still finite
    assert all(np.isfinite(float(v)) for v in m.values())
    _, m_ok = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(1))
    assert float(m_ok["train/skipped"]) == 0.0


def test_clip_cot_clips_outliers_relative_to_the_median():
    from jpw.agent import clip_cot

    w = jnp.ones((6, 3)).at[0].set(1000.0)           # one sample receives a huge cotangent
    g = jax.grad(lambda x: jnp.sum(clip_cot(x, 3.0) * w))(jnp.zeros((6, 3)))
    n = np.linalg.norm(np.asarray(g), axis=-1)
    np.testing.assert_allclose(n[0], 3.0 * np.sqrt(3.0), rtol=1e-5)  # clipped to 3 x the median norm
    np.testing.assert_allclose(n[1:], np.sqrt(3.0), rtol=1e-5)       # the rest is untouched
    np.testing.assert_allclose(np.asarray(clip_cot(w, 3.0)), np.asarray(w))  # forward is the identity


def test_actor_trains_with_cot_clip():
    agent, spec = _agent(_cfg(("ac.cot_clip=3.0",)))
    ts = agent.init(jax.random.PRNGKey(0))
    ts2, m = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_grad_norm"])) and float(m["ac/actor_grad_norm"]) > 0
    assert float(m["train/skipped"]) == 0.0


def test_actor_trains_with_imagination_noise_override():
    agent, spec = _agent(_cfg(("ac.imag_std=0.2",)))
    ts = agent.init(jax.random.PRNGKey(0))
    ts2, m = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_grad_norm"])) and float(m["train/skipped"]) == 0.0


def test_foot_terrain_features_and_touchdown_cut_train():
    """wm.foot_feat adds foot patches to the dynamics input; ac.cut_eta detaches imagined states at bad touchdowns."""
    cfg = _cfg(["wm.foot_feat=5", "ac.cut_eta=0.05", "ac.cut_eps=0.001"])
    agent, spec = _agent(cfg)
    assert agent.wm.tf_dim == 96 + 100
    ts = agent.init(jax.random.PRNGKey(0))
    ts2, m = jax.jit(agent.update)(ts, _buffer(spec), jax.random.PRNGKey(1))
    assert np.isfinite(float(m["wm/loss"])) and np.isfinite(float(m["ac/actor_loss"]))
    assert float(m["ac/actor_grad_norm"]) > 0
    assert 0.0 <= float(m["ac/cut_frac"]) <= 1.0
    assert _moved(ts.actor, ts2.actor) > 0
    with pytest.raises(ValueError, match="foot_feat"):
        Agent(_cfg(["ac.cut_eta=0.3"]), _spec())


def test_tile_term_passes_the_recovered_tile_centre_to_the_imagined_reward():
    """ac.tile_term recovers the tile centre from the start pose (tiles sit on an 8 m grid) and hands it to the reward,
    so the env's tile-exit termination applies in imagination; without it the reward gets no tile centre."""
    seen = {}
    for flag in (False, True):
        agent, spec = _agent(_cfg([f"ac.tile_term={'true' if flag else 'false'}"]))
        task = gt.GoalReward(np.zeros(12), -np.ones(12), np.ones(12), lambda x, y: 0.1 * jnp.sin(x), pit_z=-5.0,
                             tile_size=8.0)
        orig = task.reward

        def spy(*a, _orig=orig, _flag=flag, **kw):
            seen[_flag] = kw.get("tile_xy")
            return _orig(*a, **kw)

        task.reward = spy
        agent.task = task
        ts = agent.init(jax.random.PRNGKey(0))
        b = replay.sample(_buffer(spec), jax.random.PRNGKey(3), 8, 1)
        obs0, aux0, hm0 = b["obs"][:, 0], b["aux"][:, 0], b["hmap"][:, 0]
        aux0 = aux0.at[:, 0].set(15.99).at[:, 1].set(-3.9)       # in tile [8, 16) x [-8, 0): centre (12, -4)
        z0 = agent.encode(ts.wm, obs0, hm0)
        _, _, rs, *_ = agent._rollout(ts, ts.actor, z0, obs0, aux0, jax.random.split(jax.random.PRNGKey(4), 5))
        assert np.all(np.isfinite(np.asarray(rs)))
    assert seen[False] is None
    np.testing.assert_allclose(np.asarray(seen[True]), np.tile([12.0, -4.0], (8, 1)))


def test_gradient_agreement_diagnostic_runs():
    from jpw.diagnose import grad_agreement
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    d = _buffer(spec).data
    out = grad_agreement(agent, ts, d["obs"], d["aux"], d["hmap"].astype(jnp.float32), B=8, pairs=((0, 8), (2, 10)))
    assert all(np.isfinite(v) for v in out.values())
    assert -1.0 <= out["cos_batches"] <= 1.0 and -1.0 <= out["cos_same_batch"] <= 1.0 and out["gnorm"] > 0


def test_fine_heightmap_is_policy_only_and_read_at_the_true_or_imagined_pose():
    """ac.fine_hm: a 19 x 9 patch at 5 cm appended to the actor / critic extras; real steps read it at aux's pose; the
    world model's dynamics input is unchanged; acting without aux is refused."""
    from jpw import terrain_grid as tg

    agent, spec = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true", "ac.fine_hm=true"]))
    seen = []

    def fine_fn(pos, yaw):  # a terrain that depends on x, at the FINE_X / FINE_Y points
        gx, gy = np.meshgrid(tg.FINE_X, tg.FINE_Y, indexing="ij")
        seen.append(pos.shape)
        return 0.1 * jnp.sin(pos[..., 0, None, None] + 3 * jnp.cos(yaw)[..., None, None] * gx) + 0 * gy
    agent.fine_fn = fine_fn
    base_agent, _ = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true"]))
    assert agent.ext_dim - base_agent.ext_dim == 19 * 9
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    obs, hm, aux = (b.data[k][0, :4].astype(jnp.float32) for k in ("obs", "hmap", "aux"))
    e0 = agent.ext_features(obs, hm, aux)
    e1 = agent.ext_features(obs, hm, aux.at[..., 0].add(0.7))   # move the base: only the fine part changes
    n = base_agent.ext_dim
    np.testing.assert_allclose(np.asarray(e0[..., :n]), np.asarray(e1[..., :n]))
    assert float(jnp.abs(e0[..., n:] - e1[..., n:]).max()) > 0
    assert agent.act(ts, obs, None, hm, deterministic=True, aux=aux).shape == (4, 12)
    with pytest.raises(ValueError):
        agent.act(ts, obs, None, hm, deterministic=True)
    ts2, m = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_loss"]))
    assert seen  # imagination / real TD went through the fine lookup


def test_terrain_field_patch_matches_the_default_heightmap():
    from jpw import terrain_grid as tg

    g = tg.TerrainGrid(seed=0)
    f = tg.TerrainField(g)
    pos, yaw = jnp.asarray([[12.0, 13.0, 0.3]]), jnp.asarray([0.4])
    np.testing.assert_allclose(np.asarray(f.heightmap_pose_fn()(pos, yaw)),
                               np.asarray(f.heightmap_pose_fn(tg.HM_X, tg.HM_Y)(pos, yaw)))
    assert f.heightmap_pose_fn(tg.FINE_X, tg.FINE_Y)(pos, yaw).shape == (1, 19, 9)


def test_muon_and_weight_decay_optimisers_update_and_adam_default_is_unchanged():
    import optax
    from jpw.agent import make_opt

    agent, spec = _agent(_cfg(["train.optim=muon", "train.weight_decay=0.01"]))
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    ts2, m = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/actor_loss"]))
    moved = jax.tree_util.tree_map(lambda a_, b_: float(jnp.abs(a_ - b_).max()), ts.wm, ts2.wm)
    assert max(jax.tree_util.tree_leaves(moved)) > 0
    # Muon's 2-D update has Adam-like RMS (~0.2 x lr) after the Moonlight rescale
    t = _cfg(["train.optim=muon"]).train
    tx = make_opt(t, 1.0)
    p = {"w": jnp.ones((64, 32)), "b": jnp.ones((32,))}
    g = {"w": jax.random.normal(jax.random.PRNGKey(2), (64, 32)), "b": jnp.ones((32,))}
    u, _ = tx.update(g, tx.init(p), p)
    rms = float(jnp.sqrt(jnp.mean(u["w"] ** 2)))
    assert 0.05 < rms < 0.5, rms
    # default stays plain optax.adam (same state structure as before)
    t0 = _cfg().train
    assert jax.tree_util.tree_structure(make_opt(t0, 1e-3).init(p)) == jax.tree_util.tree_structure(optax.adam(1e-3).init(p))


def test_world_model_shrink_and_perturb_mixes_with_a_fresh_init():
    agent, spec = _agent()
    ts = agent.init(jax.random.PRNGKey(0))
    ts1 = agent.shrink_perturb_wm(ts, jax.random.PRNGKey(5), 1.0)
    for a_, b_ in zip(jax.tree_util.tree_leaves(ts.wm), jax.tree_util.tree_leaves(ts1.wm)):
        np.testing.assert_allclose(np.asarray(a_), np.asarray(b_), rtol=1e-6, atol=1e-7)
    ts0 = agent.shrink_perturb_wm(ts, jax.random.PRNGKey(5), 0.0)
    fresh = agent._wm_init(jax.random.PRNGKey(5))
    for a_, b_ in zip(jax.tree_util.tree_leaves(fresh), jax.tree_util.tree_leaves(ts0.wm)):
        np.testing.assert_allclose(np.asarray(a_), np.asarray(b_), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(jax.tree_util.tree_leaves(ts0.wm_target)[0]),
                               np.asarray(jax.tree_util.tree_leaves(ts.wm_target)[0]))


def test_newton_schulz_orthogonalises():
    from jpw.agent import _newton_schulz

    g = jax.random.normal(jax.random.PRNGKey(0), (64, 16))
    o = _newton_schulz(g)
    sv = jnp.linalg.svd(o, compute_uv=False)
    assert float(sv.min()) > 0.5 and float(sv.max()) < 1.3   # Muon's quintic lands singular values in ~[0.7, 1.2]


def test_intent_head_trains_into_the_encoder_and_collapse_stats_are_logged():
    agent, spec = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true", "wm.intent_coef=0.1", "wm.intent_block=2"]))
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    batch = replay.sample(b, jax.random.PRNGKey(2), 8, agent.cfg.wm.pred_horizon + 1)
    l, m = agent.wm_loss(ts.wm, ts.wm_target, batch, jax.random.PRNGKey(3))
    assert np.isfinite(float(m["wm/intent_nll"])) and "wm/intent_r2" in m
    assert 0.0 < float(m["wm/var_share"]) <= 1.0 + 1e-5 and float(m["wm/erank"]) > 1.0
    # the intent loss reaches the encoder: its gradient differs from a run without the head
    g = jax.grad(lambda p: agent.wm_loss(p, ts.wm_target, batch, jax.random.PRNGKey(3))[0])(ts.wm)
    agent0, _ = _agent(_cfg(["ac.state_input=true", "ac.decoded_only=true"]))
    p0 = {"params": {k: v for k, v in ts.wm["params"].items() if k != "intent_head"}}
    g0 = jax.grad(lambda p: agent0.wm_loss(p, ts.wm_target, batch, jax.random.PRNGKey(3))[0])(p0)
    enc, enc0 = g["params"]["encoder"], g0["params"]["encoder"]
    diff = max(float(jnp.abs(x - y).max()) for x, y in zip(jax.tree_util.tree_leaves(enc), jax.tree_util.tree_leaves(enc0)))
    assert diff > 0
    ts2, m2 = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m2["wm/intent_nll"]))


def test_anchor_trust_region_pulls_toward_the_slow_actor():
    base = ["ac.state_input=true", "ac.decoded_only=true", "ac.pods=true", "ac.pods_eta=0.05", "ac.pods_steps=2"]
    agent, spec = _agent(_cfg(base + ["ac.anchor_coef=1.0", "ac.anchor_ema=0.9"]))
    ts = agent.init(jax.random.PRNGKey(0))
    b = _buffer(spec)
    ts2, m = jax.jit(agent.update)(ts, b, jax.random.PRNGKey(1))
    assert np.isfinite(float(m["ac/anchor_dist"]))
    # the anchor moved toward the actor, but less than the actor moved
    dist = lambda x, y: sum(float(jnp.sum((a - c) ** 2)) for a, c in zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y)))
    assert 0 < dist(ts2.actor_anchor, ts.actor_anchor) < dist(ts2.actor, ts.actor)
    with pytest.raises(ValueError):
        Agent(_cfg(["ac.anchor_coef=1.0"]), spec)   # needs pods
    # with anchor off, the anchor is untouched
    agent0, _ = _agent(_cfg(base))
    ts0 = agent0.init(jax.random.PRNGKey(0))
    ts1, _ = jax.jit(agent0.update)(ts0, b, jax.random.PRNGKey(1))
    assert dist(ts1.actor_anchor, ts0.actor_anchor) == 0
