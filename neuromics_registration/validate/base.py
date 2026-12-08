"""Validator base types."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from ..prior import Prior
from ..propose.base import Hit


@dataclass
class NullResult:
    """One null: seed_affine (hit shifted laterally), refined_affine / score
    (same refine chain as the hit),
    end_lat_um / end_z_um: refined-null FOV centre distance from the refined
    hit's (um), tissue_fraction: share of the
    refined null's in-vivo lattice inside ex tissue, valid: not reconverged and
    tissue_fraction >= min_tissue."""

    group: Literal["near", "far"]
    seed_affine: np.ndarray
    refined_affine: np.ndarray
    score: float
    end_lat_um: float
    end_z_um: float
    tissue_fraction: float
    valid: bool


@dataclass(repr=False)
class Verdict:
    hit: Hit
    refined_affine: np.ndarray
    refined_score: float
    status: Literal["pass", "fail", "undetermined"]
    nulls: list[NullResult]
    notes: list[str] = field(default_factory=list)

    @property
    def margin(self) -> float:
        """refined_score / best valid null score; nan without a valid null. A
        best null <= 0: inf if the hit beats it,
        else nan (no meaningful ratio)."""
        s = [n.score for n in self.nulls if n.valid]
        if not s:
            return float("nan")
        if max(s) > 0:
            return self.refined_score / max(s)
        return float("inf") if self.refined_score > max(s) else float("nan")

    def summary(self) -> str:
        """'cellfft #0 pass z 28.5 margin 2.30x (54 valid nulls) truth may be
        close'."""
        n = sum(x.valid for x in self.nulls)
        s = (
            f"{self.hit.proposer} #{self.hit.rank} {self.status} z "
            f"{self.refined_score:.3g} margin {self.margin:.2f}x "
            f"({n} valid null{'s' * (n != 1)})"
        )
        return s + "".join(f"; {x}" for x in self.notes)

    def __repr__(self):
        return f"Verdict({self.summary()})"


class Validator(Protocol):
    name: str

    def verify(self, hits: list[Hit], prior: Prior) -> list[Verdict]: ...
