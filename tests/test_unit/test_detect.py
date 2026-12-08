import numpy as np
from scipy.spatial import cKDTree

from neuromics_registration.detect import cells
from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply


def test_synth_truth_maps_true_cells():
    s = make_pair(seed=1, keep=0.3)
    n_true = len(s.iv_cells) // 2
    d, _ = cKDTree(s.ex_cells).query(
        apply(s.truth, s.iv_cells[:n_true])
    )  # make_pair puts true cells first
    assert np.median(d) < 6.0
    assert len(make_pair(seed=1, keep=0.0).iv_cells) > 0  # noise pair
    assert np.all((s.iv_cells >= 0) & (s.iv_cells <= s.iv_grid.extent_um))


def test_detect_cells_recall():
    s = make_pair(seed=2, render=True, ex_extent_um=(200, 300, 300))
    pts, snr = cells(s.ex, soma_um=8.0, thr_mad=5.0)
    vox = np.asarray(s.ex_grid.voxel_um)
    lo, hi = (
        np.array([1, 6, 6]) * vox,
        s.ex_grid.extent_um - vox - np.array([1, 6, 6]) * vox,
    )  # default exclude_border
    c = s.ex_cells[np.all((s.ex_cells >= lo) & (s.ex_cells <= hi), axis=1)]
    d, _ = cKDTree(pts).query(c)
    assert (d < 4.0).mean() > 0.8
