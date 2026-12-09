"""On-device, time-major replay buffer of shape [capacity, num_envs, ...].

Rows are written in time order, so any window of consecutive rows (starting no earlier than
the oldest row) is a contiguous trajectory per env. Row t holds (obs_t, a_t, r_t, done_t,
trunc_t, hmap_t, contact_t, aux_t); obs_{t+1} is in row t+1, and is the first obs of a new episode when
done_t = 1. r_t, done_t and contact_t describe the state *after* applying a_t.

  hmap     [T, N, H, W]  heightmap seen with obs_t, stored in bfloat16
  contact  [T, N, C]     contact flags after step t
  aux      [T, N, X]     physical state at time t that the observation does not contain (base position +
                         quaternion, feet world positions); decoder targets / terrain lookups
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from jpw.spec import Spec


@struct.dataclass
class Replay:
    data: dict          # field name -> [T, N, ...] (obs, act, rew, done, trunc, hmap, contact, aux)
    ptr: jax.Array      # int32 scalar: next row to write
    size: jax.Array     # int32 scalar: rows filled


def _shapes(spec: Spec) -> dict:
    return {"obs": (spec.obs_dim,), "act": (spec.act_dim,), "rew": (), "done": (), "trunc": (),
            "hmap": spec.hmap_shape, "contact": (spec.contact_dim,), "aux": (spec.aux_dim,)}


FIELDS = ("obs", "act", "rew", "done", "trunc", "hmap", "contact", "aux")


def init(capacity: int, num_envs: int, spec: Spec) -> Replay:
    data = {k: jnp.zeros((capacity, num_envs, *shape), jnp.bfloat16 if k == "hmap" else jnp.float32)
            for k, shape in _shapes(spec).items()}
    return Replay(data, jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32))


def add_chunk(rb: Replay, chunk: dict) -> Replay:
    """Append a chunk of S time steps (arrays shaped [S, N, ...], keys = FIELDS)."""
    cap, s = rb.data["obs"].shape[0], chunk["obs"].shape[0]
    idx = (rb.ptr + jnp.arange(s)) % cap
    data = {k: v.at[idx].set(chunk[k].astype(v.dtype)) for k, v in rb.data.items()}
    return Replay(data, (rb.ptr + s) % cap, jnp.minimum(rb.size + s, cap))


def sample(rb: Replay, key: jax.Array, batch: int, length: int) -> dict:
    """Sample `batch` windows of `length` consecutive steps. Returns arrays shaped [B, L, ...]."""
    cap, n_envs = rb.data["obs"].shape[:2]
    k_env, k_off = jax.random.split(key)
    env = jax.random.randint(k_env, (batch,), 0, n_envs)
    oldest = jnp.where(rb.size == cap, rb.ptr, 0)
    off = jax.random.randint(k_off, (batch,), 0, jnp.maximum(rb.size - length + 1, 1))
    t = (oldest + off[:, None] + jnp.arange(length)[None]) % cap  # [B, L]
    return {k: v[t, env[:, None]].astype(jnp.float32) for k, v in rb.data.items()}


def sample_hard(rb: Replay, key: jax.Array, batch: int, length: int, hard_frac: float, lookahead: int) -> dict:
    """Like `sample`, but `hard_frac` of the batch is drawn from windows that contain, or lead up to (within `lookahead`
    steps after the window start+length), a fall (done and not trunc). Fills with uniform windows if there are too few."""
    n_hard = int(round(batch * hard_frac))
    if n_hard <= 0:
        return sample(rb, key, batch, length)
    cap, n_envs = rb.data["obs"].shape[:2]
    k_uni, k_env, k_off, k_pick = jax.random.split(key, 4)
    uni = sample(rb, k_uni, batch - n_hard, length)
    m = 16 * n_hard                                             # uniform candidates, then pick the hard ones
    env = jax.random.randint(k_env, (m,), 0, n_envs)
    oldest = jnp.where(rb.size == cap, rb.ptr, 0)
    off = jax.random.randint(k_off, (m,), 0, jnp.maximum(rb.size - length + 1, 1))
    span = length + lookahead
    rows = off[:, None] + jnp.arange(span)[None]                # offsets from the oldest row
    t_all = (oldest + rows) % cap
    fell = rb.data["done"][t_all, env[:, None]] * (1.0 - rb.data["trunc"][t_all, env[:, None]])
    fell = jnp.where(rows < rb.size, fell, 0.0)                 # look-ahead past the newest row does not count
    p = (fell.max(axis=1) > 0).astype(jnp.float32) + 1e-6      # near-uniform fallback when nothing is hard
    pick = jax.random.choice(k_pick, m, (n_hard,), p=p / p.sum())
    t = t_all[pick, :length]
    hard = {k: v[t, env[pick][:, None]].astype(jnp.float32) for k, v in rb.data.items()}
    return {k: jnp.concatenate([uni[k], hard[k]], axis=0) for k in uni}
