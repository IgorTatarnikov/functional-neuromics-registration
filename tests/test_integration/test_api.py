"""API conveniences from derivatives/neuromics_solved/API_PROPOSALS.md (no
GPU)."""

import sys
import types

import numpy as np
import pytest
from matplotlib.image import imread

import neuromics_registration as nr
from neuromics_registration.io import Grid
from neuromics_registration.propose.base import Hit
from neuromics_registration.transform import apply, pose_distance, reframe
from neuromics_registration.validate.base import NullResult, Verdict

PRIOR = nr.Prior(ex_pia_side="z_max", iv_pia_side="first_slice")
GRID = Grid((10, 40, 40), (2.0, 1.0, 1.0))


def _T(dz=0.0, dy=0.0, dx=0.0):
    A = np.eye(4)
    A[:3, 3] = dz, dy, dx
    return A


def _null(score, valid=True):
    return NullResult(
        "far", np.eye(4), np.eye(4), score, 300.0, 0.0, 0.9, valid
    )


def _verdict(A=None, score=9.0, status="pass", rank=0, nulls=None):
    h = Hit(
        affine=np.eye(4) if A is None else A,
        score=1.0,
        proposer="cellfft",
        rank=rank,
        params=dict(
            mirror=False,
            rot_deg=30.0,
            scale=0.8,
            f=0.9,
            centre_ex_um=[0, 0],
            edge=["f"],
        ),
    )
    return Verdict(
        h,
        h.affine,
        score,
        status,
        [_null(3.0), _null(1.0), _null(50.0, False)]
        if nulls is None
        else nulls,
    )


def test_margin_is_refined_over_best_valid_null():
    assert _verdict().margin == pytest.approx(3.0)
    assert np.isnan(_verdict(nulls=[]).margin)
    assert (
        _verdict(score=2.0, nulls=[_null(-1.0)]).margin == np.inf
    )  # beats a non-positive best null
    assert np.isnan(
        _verdict(score=-3.0, nulls=[_null(-1.0)]).margin
    )  # below it: no meaningful ratio


def test_summaries_are_one_line():
    v = _verdict()
    s = v.summary()
    assert "pass" in s and "margin 3.00x" in s and "2 valid nulls" in s
    assert "rot 30" in v.hit.summary() and "edge f" in v.hit.summary()
    assert (
        "array(" not in repr(v)
        and "\n" not in repr(v)
        and "array(" not in repr(v.hit)
    )


def test_apply_accepts_nested_lists():
    assert np.allclose(apply(_T(1, 2, 3).tolist(), [[0, 0, 0]]), [[1, 2, 3]])


def test_pose_distance():
    assert pose_distance(np.eye(4), _T(0, 3, 4), GRID) == pytest.approx(
        (5.0, 5.0)
    )


def test_reframe_voxel_and_crops():
    rng = np.random.default_rng(0)
    A = np.eye(4)
    A[:3] = rng.normal(size=(3, 4))
    idx = rng.integers(0, 50, size=(5, 3)).astype(float)
    old, new = np.array([2.0, 1.0, 1.0]), np.array([2.0, 0.75, 0.75])
    assert np.allclose(
        apply(reframe(A, iv_voxel=(old, new)), idx * new), apply(A, idx * old)
    )
    o = np.array([40.0, 0.0, 0.0])  # in-vivo crop starting 40 um deep
    assert np.allclose(
        apply(reframe(A, iv_origin_um=o), idx), apply(A, idx + o)
    )
    assert np.allclose(
        apply(reframe(A, ex_origin_um=o), idx), apply(A, idx) - o
    )


def test_pose_groups_splits_distant_passes():
    a, b, c = (
        _verdict(score=9.0),
        _verdict(_T(0, 5, 0), score=5.0, rank=1),
        _verdict(_T(0, 500, 0), score=4.0, rank=2),
    )
    groups = nr.qc.pose_groups([c, a, b], GRID, tol_um=30.0)
    assert [[v.hit.rank for v in g] for g in groups] == [[0, 1], [2]]


def test_report_overlays_passes_only_and_dpi(tmp_path):
    s = nr.synth.make_pair(seed=7, render=True, ex_extent_um=(200, 400, 400))
    ok, bad = (
        _verdict(s.truth, rank=0),
        _verdict(s.truth, score=1.0, status="fail", rank=1),
    )
    far = _verdict(s.truth + _T(0, 500, 0) - np.eye(4), score=5.0, rank=2)
    p = nr.qc.report(
        [bad, ok, far],
        s.iv,
        s.ex,
        tmp_path,
        prior=PRIOR,
        hits_by_proposer={"cellfft": [ok.hit]},
        dpi=40,
    )
    assert (tmp_path / "01_overlay_cellfft_0.png").exists() and not (
        tmp_path / "01_overlay_cellfft_1.png"
    ).exists()
    assert (
        imread(tmp_path / "01_overlay_cellfft_0.png").shape[1] < 15 * 40 * 1.2
    )
    assert "different places" in p.read_text() and "margin" in p.read_text()


def test_orient_invivo_takes_prior():
    v = nr.io.from_array(
        np.arange(4)[:, None, None] * np.ones((4, 2, 2)), (1, 1, 1)
    )
    pr = nr.Prior(ex_pia_side="z_max", iv_pia_side="last_slice")
    assert nr.io.orient_invivo(v, pr).data[0, 0, 0] == 3


def test_exvivo_planes_computes_pia_from_prior():
    s = nr.synth.make_pair(seed=4, render=True, ex_extent_um=(200, 400, 400))
    pia = nr.detect.pia_surface(s.ex_tissue, "z_max")
    a = nr.detect.exvivo_planes(s.ex, s.ex_tissue, PRIOR, px_um=4.0)
    b = nr.detect.exvivo_planes(
        s.ex, s.ex_tissue, PRIOR, pia_z_um=pia, px_um=4.0
    )
    assert np.array_equal(a.images, b.images)


def test_read_nd2_channels_in_one_pass(monkeypatch):
    calls = []

    class F:
        sizes = {"C": 3, "Z": 4, "Y": 8, "X": 8}

        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def voxel_size(self):
            return (0.5, 0.5, 2.0)  # x, y, z

        def read_frame(self, z):
            calls.append(z)
            return np.stack(
                [np.full((8, 8), 10 * c + z, np.uint16) for c in range(3)]
            )

    monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=F))
    vols = nr.io.read_nd2("x.nd2", channels=(0, 2), bin_xy=2)
    assert sorted(vols) == [0, 2] and len(calls) == 4
    assert vols[2].voxel_um == (2.0, 1.0, 1.0) and vols[2].data.shape == (
        4,
        4,
        4,
    )
    assert np.array_equal(
        vols[2].data, nr.io.read_nd2("x.nd2", channel=2, bin_xy=2).data
    )
    with pytest.raises(ValueError):
        nr.io.read_nd2("x.nd2")
