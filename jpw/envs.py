"""The Go1Tiles environment as the rest of the code sees it.

The env follows the Brax / Playground convention: `reset(keys[N, 2]) -> state`, `step(state, actions[N, A]) -> state`,
with `state.obs`, `state.reward[N]`, `state.done[N]` and `state.info["truncation"][N]`; finished envs are reset to a
fresh tile / spawn / goal (see `jpw.tgi_env.FreshAutoReset`).

`PlaygroundAdapter` adds what the models consume on top of the wrapped env:
  obs["extra"]            [N, 5]     goal features (goal in the heading frame, time left), from the true pose
  obs["heightmap"]        [N, 12, 8] heightmap ahead of the base, plus Gaussian noise (EnvCfg.hmap_noise)
  state.info["contact"]   [N, 4]     per-foot contact flags after the step
  state.info["aux"]       [N, 19]    physical state at the current time: base pos 3 + quat 4 + feet world pos 12
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jpw.config import EnvCfg
from jpw.spec import Spec

TILES_ENV = "Go1Tiles"


def get_obs(obs) -> jax.Array:
    """Playground dict observation -> the world-model input vector: state, privileged state, goal features."""
    return jnp.concatenate([obs["state"], obs["privileged_state"], obs["extra"]], axis=-1)


def get_hmap(obs) -> jax.Array:
    """Heightmap [N, H, W] from a dict observation."""
    return obs["heightmap"]


def get_contact(state) -> jax.Array:
    """Per-foot contact flags [N, 4] (float32) from state.info."""
    return state.info["contact"].astype(jnp.float32)


def get_aux(state) -> jax.Array:
    """Aux physical state [N, 19] (float32) from state.info."""
    return state.info["aux"].astype(jnp.float32)


def get_spec(state, act_dim: int) -> Spec:
    """Describe what the env produces, from one reset state."""
    return Spec(
        obs_dim=get_obs(state.obs).shape[-1], act_dim=act_dim, hmap_shape=tuple(get_hmap(state.obs).shape[-2:]),
        contact_dim=int(get_contact(state).shape[-1]), aux_dim=int(get_aux(state).shape[-1]),
    )


def make_env(cfg: EnvCfg):
    if cfg.name != TILES_ENV:
        raise ValueError(f"unknown env {cfg.name!r}; only {TILES_ENV!r} is implemented")
    from jpw import tgi_env

    env, _ = tgi_env.build_env(cfg.terrain_seed, cfg.goal_rate_weight, cfg.pit_scale, cfg.stones_share)
    rand_fn = None
    if cfg.domain_randomization:
        from jpw.randomize import make_randomization_fn

        rand_fn = make_randomization_fn(cfg.num_envs, seed=cfg.terrain_seed)
    wrapped = tgi_env.make_wrapped(env, cfg.episode_length, rand_fn)
    return PlaygroundAdapter(wrapped, env._field.heightmap_fn(), cfg.hmap_noise)


class PlaygroundAdapter:
    """Adds goal features, heightmap (+ noise and a per-sample height bias of the same std), contact flags and the
    aux physical state to a wrapped Go1Tiles env. The extras are stripped before calling the wrapped env so its
    auto-reset sees the structure it created."""

    def __init__(self, env, hmap_fn, hmap_noise: float = 0.0):
        self.env, self.hmap_fn, self.hmap_noise = env, hmap_fn, hmap_noise
        self.action_size = env.action_size
        base = env.unwrapped
        self._feet_site = base._feet_site_id
        self._dt = float(base.dt)

    def __getattr__(self, name):  # forward anything else (dt, unwrapped, ...)
        return getattr(self.env, name)

    def _add(self, state):
        from jpw import goal_task as gt

        info = dict(state.info)
        info["contact"] = info["last_contact"].astype(jnp.float32)
        d = state.data
        feet = d.site_xpos[:, self._feet_site, :].reshape(d.qpos.shape[0], -1)
        info["aux"] = jnp.concatenate([d.qpos[:, :7], feet], axis=-1)
        steps = jnp.where(state.done > 0, 0, info.get("steps", jnp.zeros(d.qpos.shape[0])))
        feat = gt.goal_features(d.qpos[:, :3], gt.yaw_from_quat(d.qpos[:, 3:7]), info["goal"][:, :2],
                                info["goal"][:, 2], gt.EPISODE_S - steps * self._dt)
        hm = self.hmap_fn(d.qpos)
        if self.hmap_noise > 0:
            def noise(key):  # key: this env's rng (advanced by the env every step)
                k1, k2 = jax.random.split(jax.random.fold_in(key, 7))
                return self.hmap_noise * (jax.random.normal(k1, hm.shape[-2:]) + jax.random.normal(k2, ()))
            hm = hm + jax.vmap(noise)(state.info["rng"])
        return state.replace(info=info, obs={**state.obs, "extra": feat, "heightmap": hm})

    def _strip(self, state):
        info = {k: v for k, v in state.info.items() if k not in ("contact", "aux")}
        obs = {k: v for k, v in state.obs.items() if k not in ("heightmap", "extra")}
        return state.replace(info=info, obs=obs)

    def reset(self, rng):
        return self._add(self.env.reset(rng))

    def step(self, state, action):
        return self._add(self.env.step(self._strip(state), action))
