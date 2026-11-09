"""Validator base types."""
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from ..prior import Prior
from ..propose.base import Hit


@dataclass
class NullResult:
    """One null: seed_affine (hit shifted laterally), refined_affine / score (same refine chain as the hit),
    end_lat_um / end_z_um: refined-null FOV centre distance from the refined hit's (um), tissue_fraction: share of the
    refined null's in-vivo lattice inside ex tissue, valid: not reconverged and tissue_fraction >= min_tissue."""
    group: Literal["near", "far"]
    seed_affine: np.ndarray
    refined_affine: np.ndarray
    score: float
    end_lat_um: float
    end_z_um: float
    tissue_fraction: float
    valid: bool


@dataclass
class Verdict:
    hit: Hit
    refined_affine: np.ndarray
    refined_score: float
    status: Literal["pass", "fail", "undetermined"]
    nulls: list[NullResult]
    notes: list[str] = field(default_factory=list)


class Validator(Protocol):
    name: str

    def verify(self, hits: list[Hit], prior: Prior) -> list[Verdict]: ...
