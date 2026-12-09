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

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from jpw.spec import Spec


@struct.dataclass
class Replay:
    data: dict          # field name -> [T, N, ...] (obs, act, rew, done, trunc, hmap, contact, aux)
    ptr: jax.Array      # int32 scalar: next row to write
    size: jax.Array     # int32 scalar: rows filled
    bank: Any = None    # optional persistent failure bank (see `init_bank`); never evicted by the ring's FIFO


def _shapes(spec: Spec) -> dict:
    return {"obs": (spec.obs_dim,), "act": (spec.act_dim,), "rew": (), "done": (), "trunc": (),
            "hmap": spec.hmap_shape, "contact": (spec.contact_dim,), "aux": (spec.aux_dim,)}


FIELDS = ("obs", "act", "rew", "done", "trunc", "hmap", "contact", "aux")


def init(capacity: int, num_envs: int, spec: Spec) -> Replay:
    data = {k: jnp.zeros((capacity, num_envs, *shape), jnp.bfloat16 if k == "hmap" else jnp.float32)
            for k, shape in _shapes(spec).items()}
    return Replay(data, jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32))


def init_bank(replay_data: dict, per_type: int, length: int, n_types: int, key: jax.Array) -> dict:
    """Persistent failure bank: `per_type` windows of `length` consecutive steps ending in a fall (done and not trunc), one
    reservoir per terrain type (cell % n_types), filled by reservoir sampling so old falls are never evicted by newer ones."""
    store = {k: jnp.zeros((n_types * per_type, length, *v.shape[2:]), v.dtype) for k, v in replay_data.items()}
    return {"store": store, "count": jnp.zeros((n_types,), jnp.int32), "key": key}


def _bank_insert(rb_data: dict, bank: dict, chunk: dict, idx: jax.Array, size_after: jax.Array, per_type: int) -> dict:
    """Reservoir-insert the windows that end at every fall in `chunk` (rows `idx` of the ring, already written)."""
    cap = rb_data["obs"].shape[0]
    n_types, length = bank["count"].shape[0], next(iter(bank["store"].values())).shape[1]
    s, n = chunk["done"].shape
    fall = ((chunk["done"] > 0) & (chunk["trunc"] <= 0) & (size_after >= length)).reshape(-1)      # [S*N]
    typ = (chunk["ep_cell"] % n_types).reshape(-1).astype(jnp.int32)
    step = jnp.repeat(jnp.arange(s), n)
    env = jnp.tile(jnp.arange(n), s)
    rows = (idx[step][:, None] - (length - 1) + jnp.arange(length)[None]) % cap                      # [C, L]
    onehot = fall[:, None] & (typ[:, None] == jnp.arange(n_types)[None])                              # [C, T]
    rank = jnp.sum(jnp.cumsum(onehot.astype(jnp.int32), 0) * onehot, 1)                               # 1-based within type
    seen = bank["count"][typ] + rank                                                                  # falls seen incl. this one
    k_new, k_slot, k_acc = jax.random.split(bank["key"], 3)
    rand_slot = jax.random.randint(k_slot, seen.shape, 0, per_type)
    keep = jax.random.uniform(k_acc, seen.shape) < per_type / jnp.maximum(seen, 1)
    fill = seen <= per_type
    slot = jnp.where(fill, seen - 1, rand_slot)
    accept = fall & (fill | keep)
    flat = jnp.where(accept, typ * per_type + slot, n_types * per_type)                               # out of range = dropped
    store = {k: v.at[flat].set(rb_data[k][rows, env[:, None]].astype(v.dtype), mode="drop")
             for k, v in bank["store"].items()}
    return {"store": store, "count": bank["count"] + onehot.sum(0).astype(jnp.int32), "key": k_new}


def add_chunk(rb: Replay, chunk: dict) -> Replay:
    """Append a chunk of S time steps (arrays shaped [S, N, ...], keys = FIELDS; with a failure bank also `ep_cell`)."""
    cap, s = rb.data["obs"].shape[0], chunk["obs"].shape[0]
    idx = (rb.ptr + jnp.arange(s)) % cap
    data = {k: v.at[idx].set(chunk[k].astype(v.dtype)) for k, v in rb.data.items()}
    size = jnp.minimum(rb.size + s, cap)
    bank = rb.bank
    if bank is not None:
        per_type = next(iter(bank["store"].values())).shape[0] // bank["count"].shape[0]
        bank = _bank_insert(data, bank, chunk, idx, size, per_type)
    return Replay(data, (rb.ptr + s) % cap, size, bank)


def sample_bank(rb: Replay, key: jax.Array, batch: int) -> tuple[dict, jax.Array]:
    """`batch` windows from the failure bank, terrain types drawn uniformly among those that hold any fall. Returns
    ([batch, L, ...] arrays, has_data bool scalar)."""
    bank = rb.bank
    n_types = bank["count"].shape[0]
    per_type = next(iter(bank["store"].values())).shape[0] // n_types
    k_t, k_s = jax.random.split(key)
    have = bank["count"] > 0
    typ = jax.random.categorical(k_t, jnp.where(have, 0.0, -1e9), shape=(batch,))
    filled = jnp.minimum(bank["count"][typ], per_type)
    slot = jnp.floor(jax.random.uniform(k_s, (batch,)) * jnp.maximum(filled, 1)).astype(jnp.int32)
    flat = typ * per_type + jnp.minimum(slot, jnp.maximum(filled, 1) - 1)
    return {k: v[flat].astype(jnp.float32) for k, v in bank["store"].items()}, jnp.any(have)


def sample_mixed(rb: Replay, key: jax.Array, batch: int, length: int, hard_frac: float, lookahead: int,
                 bank_frac: float) -> dict:
    """`sample_hard` for the FIFO part plus `bank_frac` of the batch from the persistent failure bank (windows must have
    the bank's length). With an empty bank those rows are uniform FIFO windows."""
    n_bank = int(round(batch * bank_frac)) if rb.bank is not None else 0
    k_fifo, k_bank, k_fb = jax.random.split(key, 3)
    fifo = sample_hard(rb, k_fifo, batch - n_bank, length, hard_frac, lookahead)
    if n_bank <= 0:
        return fifo
    bwin, ok = sample_bank(rb, k_bank, n_bank)
    fb = sample(rb, k_fb, n_bank, length)
    bwin = {k: jnp.where(ok, bwin[k], fb[k]) for k in fb}
    return {k: jnp.concatenate([fifo[k], bwin[k]], axis=0) for k in fifo}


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
