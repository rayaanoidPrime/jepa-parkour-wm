"""Shapes that describe what an env produces; shared by the replay buffer, models and checkpoints."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class Spec:
    obs_dim: int                          # world-model input: proprio, privileged state, goal features
    act_dim: int
    hmap_shape: tuple[int, int]           # (H, W) heightmap
    contact_dim: int                      # number of contact flags (the 4 feet)
    aux_dim: int                          # extra physical state kept in replay (base pose 7 + feet pos 12)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Spec":
        known = {f.name for f in fields(cls)}  # checkpoints from earlier versions carry extra keys
        d = {k: v for k, v in d.items() if k in known}
        d["hmap_shape"] = tuple(d["hmap_shape"])
        return cls(**d)
