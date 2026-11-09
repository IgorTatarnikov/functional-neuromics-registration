import numpy as np
from scipy.spatial import cKDTree

from neuromics_registration.detect import cells
from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply


def test_synth_truth_maps_true_cells():
    s = make_pair(seed=1, keep=0.3)
    n_true = len(s.iv_cells) // 2
    d, _ = cKDTree(s.ex_cells).query(apply(s.truth, s.iv_cells[:n_true]))  # make_pair puts true cells first
    assert np.median(d) < 6.0
    assert np.all((s.iv_cells >= 0) & (s.iv_cells <= s.iv_grid.extent_um))


def test_detect_cells_recall():
    s = make_pair(seed=2, render=True, ex_extent_um=(200, 300, 300))
    pts, snr = cells(s.ex, soma_um=8.0, thr_mad=5.0)
    d, _ = cKDTree(pts).query(s.ex_cells)
    assert (d < 4.0).mean() > 0.8
