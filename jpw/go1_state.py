"""Physical state of Go1 for the decoder head, and the helpers that read it from observations.

The JEPA world model keeps its latent dynamics. A decoder head maps a latent to the *exact* physical
quantities the goal reward and termination need (`jpw.goal_task`). The decoder targets come from what the
replay already stores (the noise-free sensors in the privileged observation) plus the `aux` vector
(base pose, feet world positions).

Observation layout (obs_dim 171 = state 48 + privileged 123, then 5 goal features):
  state      [0:48]    linvel(3) gyro(3) gravity(3) joint_pos-default(12) joint_vel(12) last_act(12) cmd(3), noisy
  privileged [48:171]  state(48) gyro(3) accel(3) gravity(3) linvel(3) angvel(3) joint_pos-default(12)
                       joint_vel(12) actuator_force(12) contact(4) feet_vel(12) feet_air_time(4) ...
All of these are noise-free in the privileged part, which is what we decode.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

OBS_DIM = 171          # state 48 + privileged 123
GOAL_OBS_DIM = OBS_DIM + 5  # + goal features (jpw.goal_task) appended by the adapter
# --- slices of the observation vector
GOAL = slice(OBS_DIM, GOAL_OBS_DIM)  # goal features, appended after the Playground observation
LAST_ACT = slice(33, 45)
_GYRO, _GRAV, _LINVEL, _ANGVEL = slice(96, 99), slice(102, 105), slice(105, 108), slice(108, 111)
_JPOS, _JVEL, _FORCE, _FEETVEL = slice(111, 123), slice(123, 135), slice(135, 147), slice(151, 163)
CONTACT = slice(147, 151)
AUX_FEET = slice(7, 19)  # aux = base pos(3) quat(4) feet world pos (4 x 3)

# name, dim, output scale (typical magnitude: keeps the head's output O(1)), nominal error (loss weight
# 1/nominal^2, in the spirit of SuperMimic's Bryson's-rule weights)
GROUPS = (
    ("linvel", 3, 0.5, 0.1),
    ("gyro", 3, 1.0, 0.3),
    ("angvel", 3, 1.0, 0.3),
    ("gravity", 3, 0.3, 0.05),
    ("jpos", 12, 0.3, 0.03),
    ("jvel", 12, 3.0, 1.0),
    ("force", 12, 5.0, 2.0),
    ("feet_vel", 12, 1.0, 0.5),
    ("feet_z", 4, 0.05, 0.01),
    ("feet_rel", 12, 0.3, 0.03),   # feet positions relative to the base, in the heading frame
)
NAMES = tuple(g[0] for g in GROUPS)
DIMS = tuple(g[1] for g in GROUPS)
PHYS_DIM = int(sum(DIMS))
SD = np.concatenate([np.full(d, s, np.float32) for _, d, s, _ in GROUPS])      # head output scale
NOM = np.concatenate([np.full(d, n, np.float32) for _, d, _, n in GROUPS])     # loss scale
OFFS = np.concatenate([[0], np.cumsum(DIMS)])


def check_layout(obs_dim: int, aux_dim: int) -> None:
    if obs_dim != GOAL_OBS_DIM or aux_dim != 19:
        raise ValueError(f"the agent needs the Go1Tiles observation (obs_dim {GOAL_OBS_DIM}: state, privileged state "
                         f"and goal features; aux 19); got obs_dim={obs_dim}, aux_dim={aux_dim}")


def phys_targets(obs, aux):
    """[..., obs_dim], [..., 19] -> exact physical state [..., PHYS_DIM] (raw units)."""
    feet = aux[..., AUX_FEET].reshape(*aux.shape[:-1], 4, 3)
    yaw = yaw_from_quat(aux[..., 3:7])
    c, s = jnp.cos(yaw)[..., None], jnp.sin(yaw)[..., None]
    dx, dy = feet[..., 0] - aux[..., 0, None], feet[..., 1] - aux[..., 1, None]
    rel = jnp.stack([c * dx + s * dy, -s * dx + c * dy, feet[..., 2] - aux[..., 2, None]], -1)
    return jnp.concatenate([obs[..., _LINVEL], obs[..., _GYRO], obs[..., _ANGVEL], obs[..., _GRAV],
                            obs[..., _JPOS], obs[..., _JVEL], obs[..., _FORCE], obs[..., _FEETVEL], feet[..., 2],
                            rel.reshape(*rel.shape[:-2], 12)], -1)


def yaw_from_quat(q):
    """q = (w, x, y, z): heading angle of the body x-axis on the horizontal plane."""
    return jnp.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def obs_vector(obs):
    """Playground dict observation -> the replay layout (state ++ privileged_state), no goal features."""
    return jnp.concatenate([obs["state"], obs["privileged_state"]], -1)


def aux_from_data(data, feet_site_id):
    """Base pose (pos 3 + quat 4) and feet world positions (12) of one env's mjx Data: the `aux` vector."""
    return jnp.concatenate([data.qpos[:7], data.site_xpos[feet_site_id, :].reshape(-1)], -1)


def reward_inputs(phys):
    """The decoded / exact physical state in the form goal_task.GoalReward expects."""
    s = split(phys)
    return {"g": s["gravity"], "jpos": s["jpos"], "linvel": s["linvel"], "gyro": s["gyro"],
            "feet_vel": s["feet_vel"]}


def split(phys):
    """[..., PHYS_DIM] -> dict of named groups."""
    return {n: phys[..., OFFS[i]:OFFS[i + 1]] for i, n in enumerate(NAMES)}
