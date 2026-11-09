"""Local refine of a pose: grid scan of the match score (br_search / pvb_fit local_scan) then cell ICP (br_search.icp).

Deviations from br_search:
- refine returns the affine that produced the max score (scan affine when the scan scores >= post-ICP); br_search
  returned the ICP affine with max(scan, ICP) score.
- ICP fits with transform.fit_affine(base=current A): < 30 um z spread of the matched in-vivo cells fits the lateral rows
  only (br_search: landmarks_core.fit_affine without base, i.e. base = identity in that branch).
- ICP builds the weighted ex KD-tree once per call instead of per mutual_nn."""
import numpy as np
from scipy.spatial import cKDTree

from ..transform import apply, fit_affine, rotate_about
from .score import W, mutual_nn


def local_scan(A, iv_cells, scorer, centre_iv_um, *, dxy=np.arange(-20, 21, 5.0), drot=np.arange(-3, 3.1, 1.5),
               dz=np.arange(-10, 11, 5.0)) -> tuple[float, np.ndarray]:
    """Max scorer z over rotations drot (deg, about the ex (y, x) of the mapped in-vivo point centre_iv_um), then ex
    translations dz (um) x dxy (um, y) x dxy (um, x) added to A. Returns (best z, its affine); (-inf, A) if empty."""
    cen = apply(A, [centre_iv_um])[0, 1:]; best = (-np.inf, A)
    for r in drot:
        B = rotate_about(A, r, cen)
        for z in dz:
            for y in dxy:
                for x in dxy:
                    Bt = B.copy(); Bt[:3, 3] += (z, y, x); v = scorer(Bt, iv_cells)[0]
                    if v > best[0]: best = (v, Bt)
    return best


def icp(A, iv_cells, ex_cells, *, radii=(10, 7, 5), n_iter=8, min_pairs=20, w=W) -> np.ndarray:
    """Cell ICP: n_iter affine refits to mutual-NN pairs (metric weights w) per radius in radii (weighted um, shrinking);
    stops and returns the current A when fewer than min_pairs pairs match."""
    E = np.asarray(ex_cells, float); tree = cKDTree(E * np.asarray(w, float))
    for r in radii:
        for _ in range(n_iter):
            ok, j, _ = mutual_nn(apply(A, iv_cells), E, r, w, tree_e=tree)
            if ok.sum() < min_pairs: return A
            A, _ = fit_affine(iv_cells[ok], E[j[ok]], base=A)
    return A


def refine(A, iv_cells, scorer, centre_iv_um, *, use_icp=True) -> tuple[float, np.ndarray]:
    """local_scan, then (use_icp) icp from the scan affine. Returns (max(scan z, post-ICP z), the matching affine)."""
    zs, A2 = local_scan(A, iv_cells, scorer, centre_iv_um)
    if use_icp:
        A3 = icp(A2, iv_cells, scorer.ex_cells, w=scorer.w); z3 = scorer(A3, iv_cells)[0]
        if z3 > zs: return z3, A3
    return zs, A2
