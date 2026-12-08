import numpy as np
import pytest

from neuromics_registration.detect import exvivo_planes, invivo_bands
from neuromics_registration.prior import Prior
from neuromics_registration.propose.patchncc import PatchNCC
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


def test_patchncc_finds_mirrored_truth(gpu):
    s = make_pair(
        seed=4,
        render=True,
        mirror=True,
        rot_deg=200.0,
        keep=0.6,
        ex_extent_um=(260, 600, 600),
    )
    planes = exvivo_planes(
        s.ex,
        s.ex_tissue,
        Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        px_um=4.0,
    )
    prior = Prior(
        ex_pia_side="z_max",
        iv_pia_side="first_slice",
        mirror=None,
        rotation_deg=(190, 210),
        lateral_scale=(0.74, 0.86),
        axial_factor=(0.8, 1.0),
    )
    hits = PatchNCC(
        invivo_bands(s.iv, band_slices=30), planes, d0_um=(20, 70, 10)
    ).propose(prior, top_k=5)
    assert any(_near(h, s) for h in hits)
    assert hits[0].params["mirror"] is True


def test_fit_landmarks_two_patches_falls_back_to_base_plus_offset():
    from neuromics_registration.propose.patchncc import fit_landmarks
    from neuromics_registration.transform import pose_to_affine

    pose = dict(
        mirror=False,
        rot_deg=30.0,
        scale=0.8,
        depth_sign=-1,
        centre_iv_um=np.zeros(3),
    )
    truth = pose_to_affine(f=0.9, centre_ex_um=[200.0, 300.0, 300.0], **pose)
    base = pose_to_affine(f=0.8, centre_ex_um=[210.0, 290.0, 305.0], **pose)
    X = np.array(
        [
            [d, y, x]
            for y, x in ((50.0, 50.0), (150.0, 250.0))
            for d in (30.0, 90.0, 150.0)
        ]
    )  # 2 patches x 3 bands
    Y = apply(truth, X)
    A, keep = fit_landmarks(X, Y, np.ones(len(X), bool), base)
    want = base.copy()
    want[:3, 3] += (Y - apply(base, X)).mean(0)
    assert keep.all()
    np.testing.assert_allclose(A, want, atol=1e-9)


def test_score_pose_independent_of_engine_size(gpu):
    """A larger engine left over from an earlier call (bigger FFT) must not
    change score_pose."""
    s = make_pair(
        seed=4,
        render=True,
        mirror=True,
        rot_deg=200.0,
        keep=0.6,
        ex_extent_um=(260, 600, 600),
    )
    planes = exvivo_planes(
        s.ex,
        s.ex_tissue,
        Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        px_um=4.0,
    )
    prior = Prior(
        ex_pia_side="z_max",
        iv_pia_side="first_slice",
        mirror=True,
        lateral_scale=(0.8, 0.8),
        axial_factor=(0.8, 1.0),
    )
    bands = invivo_bands(s.iv, band_slices=30)
    a = PatchNCC(bands, planes, d0_um=(20, 70, 10))
    b = PatchNCC(bands, planes, d0_um=(20, 70, 10))
    b._engine(400)  # sized as for a much larger scale
    for rot in (0.0, 45.0, 135.0, 200.0, 290.0):
        sa, ca, za = a.score_pose(True, rot, 0.8, prior)
        sb, cb, zb = b.score_pose(True, rot, 0.8, prior)
        assert (
            sa == pytest.approx(sb, abs=1e-3)
            and np.allclose(ca, cb)
            and np.allclose(za, zb, atol=1e-3)
        )


def test_landmarks_recover_axis_drift(gpu):
    """Landmarks follow each band's drift-shifted match: the affine carries the
    drift and lands near the truth.
    Fails with one shared lateral landmark per patch (no drift axis)."""
    s = make_pair(
        seed=4,
        render=True,
        rot_deg=200.0,
        keep=0.6,
        iv_shape=(200, 300, 300),
        ex_extent_um=(450, 600, 600),
        drift=(0.05, -0.05),
    )
    planes = exvivo_planes(
        s.ex,
        s.ex_tissue,
        Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        px_um=4.0,
    )
    prior = Prior(
        ex_pia_side="z_max",
        iv_pia_side="first_slice",
        mirror=False,
        lateral_scale=(0.8, 0.8),
        axial_factor=(0.8, 1.0),
    )
    ncc = PatchNCC(invivo_bands(s.iv, band_slices=30), planes)
    _, cen, _ = ncc.score_pose(False, 200.0, 0.8, prior)
    A, lms = ncc.landmark_affine(False, 200.0, 0.8, cen, prior)
    L = np.stack(
        np.meshgrid(
            *[np.linspace(0, e, 4) for e in s.iv_grid.extent_um], indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)
    d = np.linalg.norm(apply(A, L) - apply(s.truth, L), axis=1)
    np.testing.assert_allclose(
        A[1:3, 0], s.truth[1:3, 0], atol=0.02
    )  # old landmarks: ~0
    assert {lm["drift"] for lm in lms} == {(0.05, -0.05)}
    assert np.median(d) < 11.0, (
        d
        # old landmarks 14.9; with drift 8.3; no-drift pair 6.2 (f / d0 grid
        # steps
        # 0.1 / 10 um)
    )


def test_depth_window_sets_the_d0_range(gpu):
    """Prior.depth_window_um beyond the d0_um default (a stack cropped below
    the pia) widens the grid; d0_um gives the step."""
    s = make_pair(seed=4, render=True, ex_extent_um=(260, 600, 600))
    planes = exvivo_planes(
        s.ex,
        s.ex_tissue,
        Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        px_um=4.0,
    )
    prior = Prior(
        ex_pia_side="z_max",
        iv_pia_side="first_slice",
        depth_window_um=(200.0, 400.0),
    )
    d0s = PatchNCC(invivo_bands(s.iv, band_slices=30), planes)._grids(prior)[0]
    assert np.allclose(d0s, np.arange(200, 401, 10))
