import dataclasses

import numpy as np
import pytest

from neuromics_registration.prior import Prior
from neuromics_registration.propose.cellfft import CellFFT
from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply


def _near(h, s, lat=15.0, rot=3.0):
    p = s.truth_params
    c = apply(h.affine, [s.iv_grid.centre_um])[0]
    t = apply(s.truth, [s.iv_grid.centre_um])[0]
    return (
        h.params["mirror"] == p["mirror"]
        and np.hypot(*(c[1:] - t[1:])) < lat
        and abs(c[0] - t[0]) < lat
        and abs((h.params["rot_deg"] - p["rot_deg"] + 180) % 360 - 180) < rot
    )


def _narrow(s, side, **kw):
    p = s.truth_params
    return Prior(
        ex_pia_side=side,
        iv_pia_side="first_slice",
        mirror=p["mirror"],
        rotation_deg=(p["rot_deg"] - 8, p["rot_deg"] + 8),
        lateral_scale=kw.get("scale", (0.74, 0.86)),
        axial_factor=(0.75, 1.05),
    )


@pytest.mark.parametrize("side", ["z_max", "z_min"])
def test_cellfft_finds_truth(gpu, side):
    s = make_pair(seed=3, ex_pia_side=side, keep=0.3)
    hits = CellFFT(s.iv_cells, s.iv_grid, s.ex_cells, s.ex_grid).propose(
        _narrow(s, side), top_k=5
    )
    assert any(_near(h, s) for h in hits)
    assert [h.rank for h in hits] == list(range(len(hits)))


def test_cellfft_flags_grid_edge(gpu):
    s = make_pair(seed=3, scale=0.8)
    hits = CellFFT(
        s.iv_cells, s.iv_grid, s.ex_cells, s.ex_grid, scale_ratio=1.05
    ).propose(
        _narrow(s, "z_max", scale=(0.70, 0.76)), top_k=5
    )  # truth 0.8 outside: best sits on the edge
    best = next(h for h in hits if _near(h, s))
    assert "scale" in best.params["edge"]


def test_cellfft_depth_window(gpu):
    s = make_pair(
        seed=3, ex_pia_side="z_max", keep=0.3
    )  # pia at ex z 300, slice 0 40 um below it
    win = (20.0, 60.0)
    prior = dataclasses.replace(_narrow(s, "z_max"), depth_window_um=win)
    hits = CellFFT(
        s.iv_cells, s.iv_grid, s.ex_cells, s.ex_grid, ex_pia_z_um=300.0
    ).propose(prior, top_k=3)
    assert 300 - win[1] <= hits[0].params["z_slice0_ex"] <= 300 - win[0]
    assert _near(hits[0], s)
