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

FIELDS = ("obs", "act", "rew", "done", "trunc", "hmap", "contact", "aux")


@struct.dataclass
class Replay:
    obs: jax.Array      # [T, N, obs_dim]
    act: jax.Array      # [T, N, act_dim]
    rew: jax.Array      # [T, N]
    done: jax.Array     # [T, N]
    trunc: jax.Array    # [T, N]
    hmap: jax.Array     # [T, N, H, W]
    contact: jax.Array  # [T, N, C]
    aux: jax.Array      # [T, N, X]
    ptr: jax.Array      # int32 scalar: next row to write
    size: jax.Array     # int32 scalar: rows filled


def init(capacity: int, num_envs: int, spec: Spec) -> Replay:
    f = jnp.float32
    return Replay(
        obs=jnp.zeros((capacity, num_envs, spec.obs_dim), f),
        act=jnp.zeros((capacity, num_envs, spec.act_dim), f),
        rew=jnp.zeros((capacity, num_envs), f),
        done=jnp.zeros((capacity, num_envs), f),
        trunc=jnp.zeros((capacity, num_envs), f),
        hmap=jnp.zeros((capacity, num_envs, *spec.hmap_shape), jnp.bfloat16),
        contact=jnp.zeros((capacity, num_envs, spec.contact_dim), f),
        aux=jnp.zeros((capacity, num_envs, spec.aux_dim), f),
        ptr=jnp.zeros((), jnp.int32),
        size=jnp.zeros((), jnp.int32),
    )


def add(rb: Replay, obs, act, rew, done, trunc, hmap, contact, aux) -> Replay:
    """Append a chunk of S time steps (arrays shaped [S, N, ...])."""
    cap = rb.obs.shape[0]
    s = obs.shape[0]
    idx = (rb.ptr + jnp.arange(s)) % cap
    return rb.replace(
        obs=rb.obs.at[idx].set(obs),
        act=rb.act.at[idx].set(act),
        rew=rb.rew.at[idx].set(rew),
        done=rb.done.at[idx].set(done),
        trunc=rb.trunc.at[idx].set(trunc),
        hmap=rb.hmap.at[idx].set(hmap.astype(rb.hmap.dtype)),
        contact=rb.contact.at[idx].set(contact.astype(rb.contact.dtype)),
        aux=rb.aux.at[idx].set(aux.astype(rb.aux.dtype)),
        ptr=(rb.ptr + s) % cap,
        size=jnp.minimum(rb.size + s, cap),
    )


def add_chunk(rb: Replay, chunk: dict) -> Replay:
    return add(rb, **{k: chunk[k] for k in FIELDS})


def sample(rb: Replay, key: jax.Array, batch: int, length: int) -> dict:
    """Sample `batch` windows of `length` consecutive steps. Returns arrays shaped [B, L, ...]."""
    cap, n_envs = rb.obs.shape[0], rb.obs.shape[1]
    k_env, k_off = jax.random.split(key)
    env = jax.random.randint(k_env, (batch,), 0, n_envs)
    oldest = jnp.where(rb.size == cap, rb.ptr, 0)
    off = jax.random.randint(k_off, (batch,), 0, jnp.maximum(rb.size - length + 1, 1))
    t = (oldest + off[:, None] + jnp.arange(length)[None]) % cap  # [B, L]
    e = env[:, None]
    return {
        "obs": rb.obs[t, e],
        "act": rb.act[t, e],
        "rew": rb.rew[t, e],
        "done": rb.done[t, e],
        "trunc": rb.trunc[t, e],
        "hmap": rb.hmap[t, e].astype(jnp.float32),
        "contact": rb.contact[t, e],
        "aux": rb.aux[t, e],
    }
