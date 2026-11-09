"""Proposer base types."""
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..prior import Prior


@dataclass
class Hit:
    """affine: 4x4 in-vivo um -> ex um. score: proposer-internal, never compared across proposers.
    params always has mirror, rot_deg, scale, f, centre_ex_um (ex (y, x) um of the FOV centre), edge (list[str])."""
    affine: np.ndarray
    score: float
    proposer: str
    rank: int = 0
    params: dict = field(default_factory=dict)


class Proposer(Protocol):
    name: str

    def propose(self, prior: Prior, top_k: int) -> list[Hit]: ...


def edge_flags(values: dict[str, float], grids: dict[str, np.ndarray], prior: Prior) -> list[str]:
    """Axis names whose value equals its grid's first or last value (widen that Prior range).
    "rot_deg" is skipped when prior.full_circle."""
    return [k for k, v in values.items()
            if not (k == "rot_deg" and prior.full_circle) and np.isclose(v, [grids[k][0], grids[k][-1]]).any()]
