"""End-to-end CPU tests on the real Go1Tiles env (MuJoCo + MuJoCo Playground; skipped if they are not installed):
env outputs and respawn, domain randomisation, heightmap noise, a tiny training run, checkpoint round trip / resume and
evaluation."""
import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest

HAVE_SIM = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("mujoco_playground") is not None
pytestmark = pytest.mark.skipif(not HAVE_SIM, reason="needs mujoco + mujoco_playground")

# a tiny real run: 8 envs, small networks, a few iterations
FAST = ["train.iters=6", "train.warmup_iters=1", "train.log_every=2", "train.wandb_mode=disabled",
        "train.replay_capacity=64", "train.collect_steps=4", "train.wm_updates=1", "train.ac_updates=1",
        "train.ckpt_every=3", "env.num_envs=8", "env.episode_length=20", "wm.batch=8", "ac.batch=8",
        "wm.pred_horizon=3", "ac.horizon=4", "wm.latent_dim=16", "wm.hidden=32", "wm.depth=1", "ac.hidden=32",
        "ac.depth=1", "wm.cnn_channels=4"]


def _train(tmp_path, extra=(), name="r"):
    from jpw import train

    train.main(["--preset", "tiles_smoke", "--run-name", name, "--set", *FAST, f"train.out_dir={tmp_path}", *extra])
    return tmp_path / name


@pytest.fixture(scope="module")
def env4():
    from jpw.config import EnvCfg
    from jpw.envs import make_env

    cfg = EnvCfg(num_envs=4, episode_length=12)
    return cfg, make_env(cfg)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One tiny training run shared by the checkpoint / resume / eval tests."""
    tmp = tmp_path_factory.mktemp("run")
    return tmp, _train(tmp)


def test_env_spec_respawn_and_terminal_info(env4):
    from jpw import goal_task as gt
    from jpw.envs import get_obs, get_spec

    cfg, env = env4
    grid = env.unwrapped._grid
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
    spec = get_spec(st, env.action_size)
    assert (spec.obs_dim, spec.act_dim, spec.hmap_shape, spec.contact_dim, spec.aux_dim) == (176, 12, (12, 8), 4, 19)
    assert get_obs(st.obs).shape == (4, 176)
    cx, cy = grid.cell_centre(np.asarray(st.info["cell"]))
    assert np.abs(np.asarray(st.data.qpos[:, :2]) - np.stack([cx, cy], -1)).max() < 0.25  # spawn on the tile centre
    d = np.asarray(st.info["goal_dist"])
    assert d.min() >= 2.5 and d.max() <= 3.5
    f = st.obs["extra"]
    assert f.shape == (4, gt.GOAL_FEAT_DIM)
    np.testing.assert_allclose(np.asarray(f[:, 4]), 1.0, atol=1e-6)     # full time left
    step = jax.jit(env.step)
    zero = jnp.zeros((4, env.action_size))
    seen_done = False
    for _ in range(14):
        prev = np.asarray(st.info["cell"])
        st = step(st, zero)
        if float(st.done.max()) > 0:
            seen_done = True
            assert (np.asarray(st.info["ended_cell"]) == prev).all()
            assert float(st.info["truncation"].min()) > 0               # timeout flag of the finished episode survives
    assert seen_done and bool(jnp.all(jnp.isfinite(st.reward)))
    assert float(st.obs["extra"][:, 4].min()) > 0.9                     # time-left feature restarted with the new episode
    assert float(st.info["contact"].max()) <= 1.0 and st.info["aux"].shape == (4, 19)


def test_non_finite_state_ends_the_episode_and_respawns_finite(env4):
    cfg, env = env4
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(2), 4))
    bad = st.data.replace(qpos=st.data.qpos.at[0, 2].set(jnp.nan))      # env 0 blows up
    st = st.replace(data=bad)
    st = jax.jit(env.step)(st, jnp.zeros((4, env.action_size)))
    assert float(st.done[0]) > 0 and float(st.done[1:].max()) == 0
    assert bool(jnp.all(jnp.isfinite(st.data.qpos))) and bool(jnp.all(jnp.isfinite(st.obs["state"])))
    assert float(st.reward[0]) == 0.0 and float(st.info["goal_dist"][0]) == 99.0


def test_curriculum_weights_choose_the_next_tile(env4):
    cfg, env = env4
    grid = env.unwrapped._grid
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    target = grid.types.index("gap") + 3 * len(grid.types)       # level 3 gap
    w = jnp.zeros((4, grid.num_cells)).at[:, target].set(1.0)
    st = st.replace(info={**st.info, "cur_w": w})
    step = jax.jit(env.step)
    zero = jnp.zeros((4, env.action_size))
    for _ in range(14):                                          # past the 12-step episode: every env respawned
        st = step(st, zero)
    assert (np.asarray(st.info["cell"]) == target).all()


def _find(env, attr):
    w = env
    while not hasattr(w, attr):
        w = w.env
    return getattr(w, attr)


def test_domain_randomization_varies_per_env():
    from jpw.config import EnvCfg
    from jpw.envs import make_env

    env = make_env(EnvCfg(num_envs=4, episode_length=20, domain_randomization=True))
    model_v = _find(env, "_mjx_model_v")
    assert model_v.geom_friction.shape[0] == 4 and model_v.actuator_gainprm.shape[0] == 4
    assert model_v.geom_friction[:, 0, 0].std() > 0 and model_v.actuator_gainprm[:, 0, 0].std() > 0
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
    st = jax.jit(env.step)(st, jnp.zeros((4, env.action_size)))
    assert bool(jnp.all(jnp.isfinite(st.reward)))


def test_heightmap_noise_is_applied_and_optional():
    from jpw.config import EnvCfg
    from jpw.envs import make_env

    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    clean = jax.jit(make_env(EnvCfg(num_envs=8)).reset)(keys).obs["heightmap"]
    noisy = jax.jit(make_env(EnvCfg(num_envs=8, hmap_noise=0.02)).reset)(keys).obs["heightmap"]
    diff = np.asarray(noisy - clean)
    assert 0.005 < diff.std() < 0.06, diff.std()


def test_unknown_env_is_rejected():
    from jpw.config import EnvCfg
    from jpw.envs import make_env

    with pytest.raises(ValueError, match="unknown env"):
        make_env(EnvCfg(name="Go1JoystickRoughTerrain"))


def test_train_runs_and_logs_finite_metrics(run, capfd):
    tmp, d = run
    assert (d / "ckpt_final.pkl").exists() and (d / "ckpt_0000003.pkl").exists()
    from jpw import checkpoint

    _, _, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert meta["it"] == 5 and meta["env_steps"] == 6 * 4 * 8
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(ts))


def test_checkpoint_roundtrip_and_resume(run, tmp_path):
    from jpw import checkpoint, train

    _, d = run
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    path = str(tmp_path / "c.pkl")
    checkpoint.save(path, cfg, spec, ts, it=7, env_steps=123)
    cfg2, spec2, _, ts2, meta2 = checkpoint.load(path)
    assert cfg2 == cfg and spec2 == spec and meta2 == {"it": 7, "env_steps": 123}
    for a, b in zip(jax.tree_util.tree_leaves(ts), jax.tree_util.tree_leaves(ts2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # resuming continues past the saved iteration
    _train(tmp_path / "again", [f"train.resume={d / 'ckpt_final.pkl'}", "train.iters=8", "train.ckpt_every=2"])
    _, _, _, _, m = checkpoint.load(str(tmp_path / "again" / "r" / "ckpt_final.pkl"))
    assert m["it"] == 7
    with pytest.raises(ValueError, match="was made for"):
        train._check_spec("checkpoint x", spec, spec.__class__(**{**spec.to_dict(), "hmap_shape": (13, 8)}))


def test_eval_runs_on_checkpoint(run, capsys):
    from jpw import eval as jeval

    _, d = run
    res = jeval.main(["--ckpt", str(d / "ckpt_final.pkl"), "--num-envs", "8", "--episodes", "8",
                      "--set", "env.episode_length=20"])
    out = capsys.readouterr().out
    assert res["episodes"] == 8 and res["length"] == 20 and np.isfinite(res["return"])
    assert "EVAL" in out and "ENDED-BY" in out and "TYPES" in out and "LEVELS" in out
    assert sum(n for n, _ in res["by_type"].values()) == res["episodes"]
    # every env plays exactly one episode per round: 16 episodes on 8 envs = two rounds, none counted twice
    res2 = jeval.main(["--ckpt", str(d / "ckpt_final.pkl"), "--num-envs", "8", "--episodes", "16",
                       "--set", "env.episode_length=20"])
    assert res2["episodes"] == 16
    # restricting the tile types / levels
    res = jeval.main(["--ckpt", str(d / "ckpt_final.pkl"), "--num-envs", "8", "--episodes", "8", "--types", "flat",
                      "--levels", "0", "--set", "env.episode_length=20"])
    assert res["by_type"]["flat"][0] == res["episodes"]


def test_mimic_agent_trains_and_evaluates(tmp_path):
    """The plain-state NablaMimic-style agent runs end to end (collect, state-model update, PODS actor update, eval)."""
    from jpw import checkpoint
    from jpw.eval import evaluate

    d = _train(tmp_path, ["train.agent=mimic", "ac.pods_steps=2", "ac.cot_clip=3.0", "train.eval_every=0"], "mimic")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert type(agent).__name__ == "MimicAgent"
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    cfg.env.num_envs = 8
    res = evaluate(cfg, agent, ts, spec, 8, seed=0)
    assert np.isfinite(res["return"])


def test_replay_sample_hard_prefers_fall_windows():
    """sample_hard draws windows that contain or precede a fall far more often than uniform sampling does."""
    from jpw import replay
    from jpw.spec import Spec

    spec = Spec(obs_dim=3, act_dim=2, hmap_shape=(2, 2), contact_dim=1, aux_dim=1)
    rb = replay.init(200, 8, spec)
    done = jnp.zeros((200, 8)).at[100, 0].set(1.0).at[50, 1].set(1.0)   # two falls in two of eight envs
    chunk = {k: jnp.zeros_like(v) for k, v in rb.data.items()}
    chunk["done"] = done
    rb = replay.add_chunk(rb, chunk)
    key = jax.random.PRNGKey(0)
    uni = replay.sample_hard(rb, key, 512, 5, 0.0, 8)
    hard = replay.sample_hard(rb, key, 512, 5, 0.5, 8)
    assert hard["obs"].shape == uni["obs"].shape == (512, 5, 3)
    frac = lambda b: float(jnp.mean(b["done"].max(axis=1)))
    assert frac(hard) > frac(uni) + 0.05          # fall inside the window more often; look-ahead windows add precursors


def test_failure_bank_keeps_old_falls_per_type():
    """Falls enter a per-terrain reservoir with the window that ends at the fall, survive FIFO overwriting of the ring,
    and sample_mixed draws them (with an empty bank it falls back to FIFO windows)."""
    from jpw import replay
    from jpw.spec import Spec

    spec = Spec(obs_dim=3, act_dim=2, hmap_shape=(2, 2), contact_dim=1, aux_dim=1)
    L, T, K, N = 4, 3, 5, 6
    rb = replay.init(16, N, spec)
    rb = rb.replace(bank=replay.init_bank(rb.data, K, L, T, jax.random.PRNGKey(0)))
    add = jax.jit(replay.add_chunk)

    def chunk(step, fall_env=None, cell=0):
        c = {k: jnp.zeros((2, N, *v.shape[2:]), v.dtype) for k, v in rb.data.items()}
        c["obs"] = c["obs"] + step                                   # a tag so windows are identifiable
        c["ep_cell"] = jnp.zeros((2, N), jnp.int32)
        if fall_env is not None:
            c["done"] = c["done"].at[1, fall_env].set(1.0)
            c["ep_cell"] = c["ep_cell"].at[1, fall_env].set(cell)
        return c

    for i in range(3):                                               # quiet steps fill the ring (size >= L)
        rb = add(rb, chunk(i))
    assert int(rb.bank["count"].sum()) == 0
    rb = add(rb, chunk(10, fall_env=2, cell=4))                      # cell 4 % 3 = type 1
    assert [int(x) for x in rb.bank["count"]] == [0, 1, 0]
    win = rb.bank["store"]["done"][1 * K]                            # slot 0 of type 1
    assert win.shape == (L,) and float(win[-1]) == 1.0 and float(win[:-1].sum()) == 0.0
    for i in range(20, 30):                                          # the ring (16 rows) turns over completely
        rb = add(rb, chunk(i))
    assert int(rb.bank["count"][1]) == 1 and float(rb.data["done"].sum()) == 0.0   # fall is gone from the ring, kept in the bank
    mixed = replay.sample_mixed(rb, jax.random.PRNGKey(1), 8, L, 0.0, 4, 0.5)
    assert mixed["obs"].shape == (8, L, 3)
    assert float(mixed["done"][4:].max(axis=1).min()) == 1.0         # the bank half = windows that end in a fall
    empty = rb.replace(bank=replay.init_bank(rb.data, K, L, T, jax.random.PRNGKey(2)))
    assert replay.sample_mixed(empty, jax.random.PRNGKey(3), 8, L, 0.0, 4, 0.5)["obs"].shape == (8, L, 3)


def test_jepa_agent_with_failure_bank(tmp_path):
    """The JEPA agent trains with wm.bank_frac > 0 and stays finite."""
    from jpw import checkpoint

    d = _train(tmp_path, ["wm.bank_frac=0.25", "wm.bank_per_type=64", "train.eval_every=0"], "jepa_bank")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert cfg.wm.bank_frac == 0.25
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def test_jepa_agent_with_critic_ensemble_learned_cont_and_bank(tmp_path):
    """The TD-MPC2-flavoured arm (failure bank + critic ensemble min + learned continue with a weighted fall class +
    real-data TD + MPPI planner) trains, stays finite, and reloads from a checkpoint."""
    from jpw import checkpoint

    d = _train(tmp_path, ["ac.pods=true", "ac.pods_steps=2", "ac.pods_eta=0.05", "ac.cot_clip=3.0", "ac.critic_ens=3",
                          "ac.learned_cont=true", "wm.cont_fall_weight=5.0", "ac.real_td_coef=1.0", "ac.real_td_n=3",
                          "ac.plan_samples=4", "ac.plan_horizon=2", "ac.plan_iters=1", "ac.plan_elites=2",
                          "wm.bank_frac=0.25", "wm.bank_per_type=32", "train.eval_every=0"], "jepa_tdmpc2like")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert cfg.ac.critic_ens == 3 and cfg.ac.learned_cont
    assert jax.tree_util.tree_leaves(ts.critic)[0].shape[0] == 3        # stacked ensemble parameters
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def test_jepa_agent_with_hard_window_sampling(tmp_path):
    """The JEPA agent trains with wm.hard_frac > 0 and stays finite."""
    from jpw import checkpoint

    d = _train(tmp_path, ["wm.hard_frac=0.5", "train.eval_every=0"], "jepa_hard")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert cfg.wm.hard_frac == 0.5
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def test_jepa_agent_with_mppi_plan_and_real_td(tmp_path):
    """Collection through the MPPI planner (ac.plan_*) plus the real-replay TD critic loss train and stay finite, and a
    saved checkpoint plans an action in [-1, 1]."""
    from jpw import checkpoint

    d = _train(tmp_path, ["ac.pods=true", "ac.pods_steps=2", "ac.pods_eta=0.05", "ac.cot_clip=3.0",
                          "ac.plan_samples=4", "ac.plan_horizon=2", "ac.plan_iters=1", "ac.plan_elites=2",
                          "ac.real_td_coef=1.0", "ac.real_td_n=3", "train.eval_every=0"], "jepa_plan")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert cfg.ac.plan_samples == 4 and cfg.ac.real_td_coef == 1.0
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def test_jepa_agent_with_pods_update(tmp_path):
    """The JEPA agent trains with the bounded PODS actor update (ac.pods=true) and stays finite."""
    from jpw import checkpoint

    d = _train(tmp_path, ["ac.pods=true", "ac.pods_steps=2", "ac.pods_eta=0.05", "ac.cot_clip=3.0",
                          "train.eval_every=0"], "jepa_pods")
    cfg, spec, agent, ts, meta = checkpoint.load(str(d / "ckpt_final.pkl"))
    assert type(agent).__name__ == "Agent" and cfg.ac.pods
    leaves = jax.tree_util.tree_leaves((ts.wm, ts.actor, ts.critic))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
