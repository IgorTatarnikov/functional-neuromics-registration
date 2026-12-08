"""Null seeds, reconvergence distance and tissue overlap for the verifier."""

import numpy as np

from ..io import Grid, Volume
from ..transform import apply


def null_seeds(A, rng, n, r_range_um) -> list[np.ndarray]:
    """n copies of A shifted laterally (ex y, x) by r in r_range_um (lo, hi) um
    in a random direction (br_search.shifted:
    per seed theta = rng.uniform(0, 2 pi) then r = rng.uniform(lo, hi))."""
    out = []
    for _ in range(n):
        th = rng.uniform(0, 2 * np.pi)
        As = np.array(A, float)
        As[1:3, 3] += rng.uniform(*r_range_um) * np.array(
            [np.cos(th), np.sin(th)]
        )
        out.append(As)
    return out


def end_distance(A_null, A_hit, centre_iv_um) -> tuple[float, float]:
    """(lateral, ``|z|``) ex um between the in-vivo point centre_iv_um mapped
    by A_null and by A_hit."""
    d = apply(A_null, [centre_iv_um])[0] - apply(A_hit, [centre_iv_um])[0]
    return float(np.hypot(d[1], d[2])), float(abs(d[0]))


def tissue_fraction(A, iv_grid: Grid, ex_tissue: Volume, n=5) -> float:
    """Share of an n^3 lattice spanning [0, extent] um of iv_grid, mapped by A,
    whose nearest ex_tissue voxel
    (index rint(um / voxel_um)) is True; points outside the array count as not
    tissue."""
    ax = [np.linspace(0, e, n) for e in iv_grid.extent_um]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    idx = np.rint(apply(A, P) / np.asarray(ex_tissue.voxel_um, float)).astype(
        int
    )
    inside = np.all((idx >= 0) & (idx < ex_tissue.data.shape), axis=1)
    hit = np.zeros(len(P), bool)
    hit[inside] = ex_tissue.data[tuple(idx[inside].T)]
    return float(hit.mean())
