import numpy as np
import pytest

from neuromics_registration.transform import (
    affine_to_params,
    apply,
    fit_affine_robust,
    pose_to_affine,
    rotate_about,
)


def _pose(mirror=False):
    return pose_to_affine(
        mirror=mirror,
        rot_deg=37.0,
        scale=0.8,
        f=0.9,
        depth_sign=-1,
        centre_iv_um=(0, 150, 150),
        centre_ex_um=(500, 300, 400),
        tilt=(0.05, -0.03),
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_pose_roundtrip(mirror):
    A = _pose(mirror)
    p = affine_to_params(A, depth_sign=-1)
    assert p["mirror"] == mirror and abs(p["rot_deg"] - 37.0) < 1e-6
    assert abs(p["scale"] - 0.8) < 1e-9 and abs(p["f"] - 0.9) < 1e-9
    np.testing.assert_allclose(p["tilt"], (0.05, -0.03), atol=1e-9)
    np.testing.assert_allclose(apply(A, [[0, 150, 150]])[0], (500, 300, 400))


def test_robust_fit_rejects_outliers():
    rng = np.random.default_rng(0)
    A = _pose(True)
    src = rng.uniform(0, 300, (60, 3))
    dst = apply(A, src)
    dst[:18] += rng.uniform(
        200, 300, (18, 3)
    )  # gross outliers: the ported loop never re-admits a dropped inlier
    B, keep = fit_affine_robust(src, dst)
    assert not keep[:18].any() and keep[18:].all()
    np.testing.assert_allclose(B, A, atol=1e-6)


def test_rotate_about_fixes_centre():
    A = _pose()
    c = apply(A, [[0, 150, 150]])[0, 1:]
    B = rotate_about(A, 10.0, c)
    np.testing.assert_allclose(
        apply(B, [[0, 150, 150]])[0], apply(A, [[0, 150, 150]])[0], atol=1e-9
    )
    assert abs(affine_to_params(B, -1)["rot_deg"] - 47.0) < 1e-6
