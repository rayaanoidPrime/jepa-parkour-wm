"""Data-parallel training on 4 simulated CPU devices (separate process: the device count has to be set before JAX
starts). Needs MuJoCo + MuJoCo Playground."""
import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None or importlib.util.find_spec("mujoco_playground") is None,
    reason="needs mujoco + mujoco_playground")

FAST = ("train.iters=6 train.warmup_iters=1 train.log_every=3 train.wandb_mode=disabled train.replay_capacity=64 "
        "train.collect_steps=4 train.wm_updates=1 train.ac_updates=1 env.num_envs=8 env.episode_length=20 wm.batch=8 "
        "ac.batch=8 wm.pred_horizon=3 ac.horizon=4 wm.latent_dim=16 wm.hidden=32 wm.depth=1 ac.hidden=32 ac.depth=1 "
        "wm.cnn_channels=4").split()


def _run(code, tmp_path):
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=1500)


def test_multi_device_training_stays_in_sync(tmp_path):
    code = f"""
        import jax
        assert jax.device_count() == 4
        from jpw import train, parallel
        ts = train.main(["--preset", "tiles_smoke", "--run-name", "r", "--set", *{FAST!r},
                         "train.num_devices=4", "train.ckpt_every=3", "train.out_dir={tmp_path.as_posix()}"])
        print("DIFF", parallel.replica_diff(ts))
    """
    p = _run(code, tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "data parallel over 4 devices" in p.stdout
    diff = float([line for line in p.stdout.splitlines() if line.startswith("DIFF")][0].split()[1])
    assert diff == 0.0, f"replicas diverged by {diff}"
    assert (tmp_path / "r" / "ckpt_final.pkl").exists()


def test_indivisible_batch_is_rejected(tmp_path):
    code = f"""
        from jpw import train
        train.main(["--preset", "tiles_smoke", "--set", *{FAST!r}, "train.num_devices=4", "wm.batch=10",
                    "train.out_dir={tmp_path.as_posix()}"])
    """
    p = _run(code, tmp_path)
    assert p.returncode != 0 and "must be divisible" in p.stderr
