"""DescentVerifier: refine each hit by coordinate descent on the direct density
score (validate/descent.py, port of 133
refine2), refine near and far null seeds the same way, pass = the refined hit
beats every valid null (null logic: port of
br_search.verify).

Deviations from br_search.verify:

- Refine = coarse-to-fine coordinate descent on the density score (br_search:
  local grid scan of the mutual-NN match z, then ICP).
- Far nulls (200-600 um) in addition to the 30 near nulls (30-150 um); same rng
  stream, near seeds drawn first, so the
  near seeds equal br_search's for the same seed.
- Each null records its end distance to the refined hit and its tissue
  fraction; reconverged nulls (within
  reconverge_um of the refined hit) and off-tissue nulls (< min_tissue) are not
  competitors.
- Three statuses ("pass" / "fail" / "undetermined" when fewer than min_valid
  nulls are valid, or fewer than min_valid_far
  far nulls are valid) instead of raw numbers."""

import logging
import time
from typing import Literal

import numpy as np

from ..io import Grid, Volume
from ..prior import Prior
from ..propose.base import Hit
from .base import NullResult, Verdict
from .descent import DensityScore, descend
from .nulls import end_distance, null_seeds, tissue_fraction

log = logging.getLogger(__name__)

LEVELS = (
    ((10.0, 20.0, 20.0), (30.0, 60.0, 60.0)),
    ((6.0, 8.0, 8.0), (15.0, 30.0, 30.0)),
    ((5.0, 4.0, 4.0), (15.0, 30.0, 30.0)),
)


class DescentVerifier:
    """iv_cells: (N,3) in-vivo um (z = depth below slice 0, y, x) on iv_grid;
    ex_cells: (M,3) ex um; ex_tissue: bool
    tissue Volume in the ex frame. levels: ((sigma_um, sigma_density_um), ...)
    (z, y, x) um K / D kernels, coarse to fine; one
    descent per level, each from the last (the final level is 133's kernel; the
    coarse ones widen the capture from ~10 to ~30 um
    on solved data). descent_kw: keywords for descent.descend (windows, shift,
    limits). n_near / n_far nulls shifted
    near_um / far_um (lo, hi) um laterally from the hit's unrefined affine.
    reconverge_um: (lateral, z) um end-distance
    under which (both) a null counts as reconverged. min_tissue: min tissue
    fraction of a valid null. min_valid: fewer
    valid nulls -> "undetermined". min_valid_far: fewer valid far nulls ->
    "undetermined" (a small ex volume where the far
    nulls fall off tissue must not pass on near nulls alone; n_far=0 skips this
    check). min_margin: a pass also needs
    refined score >= min_margin x the best valid null (Verdict.margin; 1.0 =
    beat every valid null; on the solved datasets
    true passes had 2.3-13.3x and a noise hit passed at 1.08x). seed: rng seed,
    reset per hit."""

    name = "descent"

    def __init__(
        self,
        iv_cells,
        iv_grid: Grid,
        ex_cells,
        ex_tissue: Volume,
        *,
        levels=LEVELS,
        descent_kw=None,
        n_near=30,
        near_um=(30, 150),
        n_far=30,
        far_um=(200, 600),
        reconverge_um=(20.0, 10.0),
        min_tissue=0.5,
        min_valid=10,
        min_valid_far=10,
        min_margin=1.0,
        seed=0,
    ):
        self.iv_grid = iv_grid
        self.ex_tissue = ex_tissue
        self.ex_cells = np.asarray(ex_cells, float)[:, :3]
        self.scores = [
            DensityScore(
                iv_cells, iv_grid.extent_um, sigma_um=k, sigma_density_um=d
            )
            for k, d in levels
        ]
        self.descent_kw = descent_kw or {}
        self.pivot = iv_grid.extent_um / 2
        self.n_near = n_near
        self.near_um = near_um
        self.n_far = n_far
        self.far_um = far_um
        self.reconverge_um = reconverge_um
        self.min_tissue = min_tissue
        self.min_valid = min_valid
        self.min_valid_far = min_valid_far
        self.min_margin = min_margin
        self.seed = seed

    def _refine(self, A):
        """Descent at each level in turn; returns (final-level z, affine)."""
        for sc in self.scores:
            z, A = descend(A, sc, self.ex_cells, self.pivot, **self.descent_kw)
        return z, A

    def verify(self, hits: list[Hit], prior: Prior) -> list[Verdict]:
        """One Verdict per hit, in input order. prior is unused (uniform
        Validator interface)."""
        out = []
        for i, h in enumerate(hits):
            t0 = time.perf_counter()
            out.append(self._verify_one(h))
            log.info(
                "verified %d/%d in %.0f s: %s",
                i + 1,
                len(hits),
                time.perf_counter() - t0,
                out[-1].summary(),
            )
        return out

    def _verify_one(self, hit: Hit) -> Verdict:
        rng = np.random.default_rng(self.seed)
        c = self.iv_grid.centre_um
        zs, A2 = self._refine(hit.affine)
        seeds: list[tuple[Literal["near", "far"], np.ndarray]] = [
            ("near", A)
            for A in null_seeds(hit.affine, rng, self.n_near, self.near_um)
        ]
        seeds += [
            ("far", A)
            for A in null_seeds(hit.affine, rng, self.n_far, self.far_um)
        ]
        nulls = []
        for g, A0 in seeds:
            z, A = self._refine(A0)
            lat, dz = end_distance(A, A2, c)
            tf = tissue_fraction(A, self.iv_grid, self.ex_tissue)
            back = lat <= self.reconverge_um[0] and dz <= self.reconverge_um[1]
            nulls.append(
                NullResult(
                    g,
                    A0,
                    A,
                    z,
                    lat,
                    dz,
                    tf,
                    not back and tf >= self.min_tissue,
                )
            )
        valid = [x for x in nulls if x.valid]
        notes = []
        n_far_valid = sum(x.group == "far" for x in valid)
        status: Literal["pass", "fail", "undetermined"]
        if len(valid) < self.min_valid:
            status = "undetermined"
            notes.append(
                f"{len(valid)} valid nulls < min_valid {self.min_valid}"
            )
        elif self.n_far and n_far_valid < self.min_valid_far:
            status = "undetermined"
            notes.append(
                f"{n_far_valid}/{self.n_far} valid far nulls < min_valid_far "
                f"{self.min_valid_far}"
            )
        else:
            best = max(x.score for x in valid)
            status = (
                "pass" if zs > max(best, best * self.min_margin) else "fail"
            )
            if zs > best and status == "fail":
                notes.append(
                    f"beats every valid null but margin {zs / best:.2f}x < "
                    f"min_margin {self.min_margin:g}"
                )
        near = [x.score for x in valid if x.group == "near"]
        far = [x.score for x in valid if x.group == "far"]
        if near and far and max(near) > 2 * max(far):
            notes.append("truth may be close")
        return Verdict(hit, A2, zs, status, nulls, notes)
