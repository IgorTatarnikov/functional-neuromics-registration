"""Proposer base types."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..prior import Prior


@dataclass(repr=False)
class Hit:
    """affine: 4x4 in-vivo um -> ex um. score: proposer-internal, never
    compared across proposers.
    params always has mirror, rot_deg, scale, f, centre_ex_um (ex (y, x) um of
    the FOV centre), edge (list[str]).
    centre_ex_um is the proposer's coarse peak centre (CellFFT: pooled peak);
    consumers needing the pose centre derive
    it from affine (apply(affine, [iv_grid.centre_um]))."""

    affine: np.ndarray
    score: float
    proposer: str
    rank: int = 0
    params: dict = field(default_factory=dict)

    def summary(self) -> str:
        """'cellfft #0 score 12.3 mirror False rot 192.0 scale 1.030 f 0.420
        edge f'."""
        p = self.params
        s = f"{self.proposer} #{self.rank} score {self.score:.4g}"
        for k, lab, fmt in (
            ("mirror", "mirror", ""),
            ("rot_deg", "rot", ".1f"),
            ("scale", "scale", ".3f"),
            ("f", "f", ".3f"),
        ):
            if p.get(k) is not None:
                s += f" {lab} {p[k]:{fmt}}"
        return s + (f" edge {','.join(p['edge'])}" if p.get("edge") else "")

    def __repr__(self):
        return f"Hit({self.summary()})"


class Proposer(Protocol):
    name: str

    def propose(self, prior: Prior, top_k: int) -> list[Hit]: ...


def edge_flags(
    values: dict[str, float], grids: dict[str, np.ndarray], prior: Prior
) -> list[str]:
    """Axis names whose value equals its grid's first or last value (widen that
    Prior range).
    "rot_deg" is skipped when prior.full_circle; a single-value grid is
    user-pinned and never flagged."""
    return [
        k
        for k, v in values.items()
        if not (k == "rot_deg" and prior.full_circle)
        and len(grids[k]) > 1
        and np.isclose(v, [grids[k][0], grids[k][-1]]).any()
    ]
