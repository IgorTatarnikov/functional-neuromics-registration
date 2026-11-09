"""Density-corrected cell-match score (port of br_search.Scorer and 30_fine_alignment.mutual_nn).

Deviation from the scripts: the weighted ex KD-tree is built once per MatchScorer and passed to mutual_nn (the scripts
rebuild it on every call); the ex-density ball counts use query_ball_point(return_length=True). Same numbers."""
import numpy as np
from scipy.spatial import cKDTree

from ..transform import apply

W = (0.5, 1.0, 1.0)  # NN metric weights (z, y, x): down-weight z (poor in-vivo axial resolution)


def mutual_nn(P, E, r, w=W, tree_e=None):
    """Mutual nearest neighbours between P (N,3) and E (M,3) um in the metric scaled by w, forward radius r (weighted um).
    tree_e: prebuilt cKDTree(E * w). Returns (ok (N,) bool, j (N,) index into E (len(E) where none), d (N,) distance)."""
    w = np.asarray(w, float)
    tree_e = cKDTree(E * w) if tree_e is None else tree_e
    d, j = tree_e.query(P * w, distance_upper_bound=r)
    ok = np.isfinite(d)
    idx = np.nonzero(ok)[0]
    back = cKDTree(P * w).query(E[j[ok]] * w)[1]
    ok[idx[back != idx]] = False
    return ok, j, d


class MatchScorer:
    """z = (matched - sum p) / sqrt(sum p (1 - p)): matched = mutual NN within match_um (weighted um) of the mapped
    in-vivo cells; p_i = 1 - exp(-n_i / V_density * V_match), n_i = ex cells within density_um (weighted um) of cell i,
    V_density / V_match = um volumes of the weighted balls, 4/3 pi r^3 / prod(w) (defaults: 15 x 15 x 30 and 5 x 5 x 10 um
    semi-axes, as br_search). ex_cells: (M,3) ex um (z, y, x)."""

    def __init__(self, ex_cells, *, match_um=5.0, density_um=15.0, w=W):
        self.ex_cells = np.asarray(ex_cells, float); self.match_um = match_um; self.density_um = density_um
        self.w = np.asarray(w, float); self.tree = cKDTree(self.ex_cells * self.w)
        self.vol_match = 4 / 3 * np.pi * match_um ** 3 / self.w.prod()
        self.vol_density = 4 / 3 * np.pi * density_um ** 3 / self.w.prod()

    def __call__(self, A, iv_cells) -> tuple[float, float, float]:
        """(z, matched fraction, mean chance p) for the in-vivo cells (N,3 um) mapped by the 4x4 affine A."""
        P = apply(A, iv_cells)
        ok = mutual_nn(P, self.ex_cells, self.match_um, self.w, tree_e=self.tree)[0]
        n = self.tree.query_ball_point(P * self.w, self.density_um, return_length=True)
        p = 1 - np.exp(-n / self.vol_density * self.vol_match)
        return float((ok.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum() + 1e-9)), float(ok.mean()), float(p.mean())
