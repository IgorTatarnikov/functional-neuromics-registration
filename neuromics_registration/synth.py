"""Synthetic in-vivo / ex-vivo pairs with a known truth. Coordinates are um (z,
y, x); in-vivo um are
those of the oriented grid (slice 0 nearest the pia). Ceiling: a pure affine
pose (+ optional linear axis drift) +
per-cell jitter; no anisotropy, no tissue shape (ex tissue is the whole
box)."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .io import Grid, Volume, from_array
from .transform import apply, pose_to_affine


@dataclass
class SynthPair:
    iv_cells: np.ndarray  # (N,3) um; true cells first, then spurious
    ex_cells: np.ndarray  # (M,3) um
    truth: np.ndarray  # 4x4 in-vivo um -> ex um
    truth_params: dict
    iv_grid: Grid
    ex_grid: Grid
    ex_tissue: Volume  # all-True, 10 um voxels
    iv: Volume | None
    ex: Volume | None


def _render(cells, grid, sigma_um, noise, rng):
    a = np.zeros(grid.shape, np.float32)
    idx = np.rint(cells / np.asarray(grid.voxel_um)).astype(int)
    ok = np.all((idx >= 0) & (idx < grid.shape), axis=1)
    np.add.at(a, tuple(idx[ok].T), 1.0)
    sv = np.asarray(sigma_um) / np.asarray(grid.voxel_um)
    a = (
        ndi.gaussian_filter(a, sv) * ((2 * np.pi) ** 1.5 * sv.prod())
        # each blob has unit peak; +1 baseline below (real data has background,
        # flat-fielding needs it)
    )
    return from_array(
        1.0 + a + noise * rng.standard_normal(a.shape).astype(np.float32),
        grid.voxel_um,
    )


def make_pair(
    *,
    seed=0,
    ex_extent_um=(300, 600, 600),
    iv_shape=(100, 300, 300),
    iv_voxel_um=(2.0, 1.0, 1.0),
    density_per_mm3=60000,
    keep=0.3,
    spurious_ratio=1.0,
    mirror=False,
    rot_deg=30.0,
    scale=0.8,
    f=0.9,
    tilt=(0.02, -0.01),
    drift=(0.0, 0.0),
    ex_pia_side="z_max",
    centre_ex_yx=None,
    depth_top_um=40.0,
    jitter_um=(4.0, 2.0, 2.0),
    render=False,
    ex_voxel_um=(2.0, 2.0, 2.0),
    noise=0.05,
) -> SynthPair:
    """Units: um everywhere; rot_deg degrees; tilt = ex dz per ex lateral um;
    drift = ex (y, x) um per in-vivo um of depth,
    about the in-vivo centre depth; ex_pia_side "z_min"|"z_max".
    In-vivo slice 0 sits depth_top_um below the ex pia face (z=0 for z_min,
    z=ex_extent_um[0] for z_max).
    True in-vivo cells = a `keep` fraction of the ex cells inside the in-vivo
    FOV, jittered (those jittered out of
    the FOV are dropped); spurious cells (spurious_ratio x n_true, or x
    round(0.3 x n_inside) when keep=0) are uniform in the FOV."""
    rng = np.random.default_rng(seed)
    ext = np.asarray(ex_extent_um, float)
    n = rng.poisson(density_per_mm3 * ext.prod() * 1e-9)
    ex_cells = rng.uniform(0, 1, (n, 3)) * ext
    iv_grid = Grid(tuple(iv_shape), tuple(iv_voxel_um))
    iv_ext = iv_grid.extent_um
    sign = 1 if ex_pia_side == "z_min" else -1
    cyx = (
        ext[1:] / 2
        if centre_ex_yx is None
        else np.asarray(centre_ex_yx, float)
    )
    pia = 0.0 if sign == 1 else ext[0]
    cex = np.array([pia + sign * depth_top_um, *cyx])
    p = dict(
        mirror=mirror,
        rot_deg=rot_deg,
        scale=scale,
        f=f,
        depth_sign=sign,
        tilt=tilt,
        centre_iv_um=iv_grid.centre_um,
        centre_ex_um=cex,
    )
    A = pose_to_affine(**p)
    A[1:3, 0] += drift
    A[1:3, 3] -= np.asarray(drift, float) * iv_grid.centre_um[0]
    p["drift"] = tuple(drift)
    back = apply(np.linalg.inv(A), ex_cells)
    inside = np.all((back >= 0) & (back <= iv_ext), axis=1)
    sel = inside & (rng.uniform(size=n) < keep)
    true = apply(np.linalg.inv(A), ex_cells[sel]) + rng.normal(
        size=(sel.sum(), 3)
    ) * np.asarray(jitter_um)
    true = true[np.all((true >= 0) & (true <= iv_ext), axis=1)]
    n_spur = round(
        spurious_ratio * (len(true) if keep > 0 else 0.3 * inside.sum())
    )  # keep=0: noise pair sized like keep=0.3
    spur = rng.uniform(0, 1, (int(n_spur), 3)) * iv_ext
    iv_cells = np.vstack([true, spur])
    sz, sy, sx = (int(round(e / v)) for e, v in zip(ext, ex_voxel_um))
    vz, vy, vx = ex_voxel_um
    ex_grid = Grid((sz, sy, sx), (vz, vy, vx))
    tis = from_array(
        np.ones(tuple(int(np.ceil(e / 10)) for e in ext), bool),
        (10.0,) * 3,
        "ex_tissue",
    )
    iv = ex = None
    if render:
        ex = _render(ex_cells, ex_grid, (3, 2, 2), noise, rng)
        iv = _render(iv_cells, iv_grid, (4, 2, 2), noise, rng)
    return SynthPair(iv_cells, ex_cells, A, p, iv_grid, ex_grid, tis, iv, ex)
