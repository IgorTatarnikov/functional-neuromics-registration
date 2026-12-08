"""BandRefiner on a synthetic pair: in-vivo = ex texture resampled at a known
pose; a seed with the depth axis off
(f 0.6 vs 0.9, d0 +14 um) and 6 um lateral is pulled back to the truth."""

import numpy as np
import scipy.ndimage as ndi

import neuromics_registration as nr


def _pair(rng):
    ex_vox = (2.0, 1.5, 1.5)
    t = rng.standard_normal((90, 300, 300)).astype(np.float32)
    t = ndi.gaussian_filter(t, (2.0, 3.0, 3.0)) - 0.6 * ndi.gaussian_filter(
        t, (4.0, 6.0, 6.0)
    )
    ex = (200 + 2000 * t).clip(1).astype(np.float32)
    iv_vox = (2.0, 1.2, 1.2)
    A = nr.transform.pose_to_affine(
        mirror=False,
        rot_deg=20,
        scale=1.05,
        f=0.9,
        depth_sign=1,
        centre_iv_um=[0, 127.5 * 1.2, 127.5 * 1.2],
        centre_ex_um=[30.0, 225.0, 225.0],
    )
    Z, Y, X = np.mgrid[0:48, 0:256, 0:256]
    P = np.c_[
        Z.ravel() * iv_vox[0], Y.ravel() * iv_vox[1], X.ravel() * iv_vox[2]
    ]
    iv = ndi.map_coordinates(
        ex, (nr.transform.apply(A, P) / ex_vox).T, order=1
    ).reshape(Z.shape)
    return nr.io.from_array(iv, iv_vox), nr.io.from_array(ex, ex_vox), A


def test_bandrefine_recovers_depth_axis(gpu):
    iv, ex, A = _pair(np.random.default_rng(0))
    seed = nr.transform.pose_to_affine(
        mirror=False,
        rot_deg=20,
        scale=1.05,
        f=0.6,
        depth_sign=1,
        centre_iv_um=[0, 127.5 * 1.2, 127.5 * 1.2],
        centre_ex_um=[44.0, 229.0, 229.5],
    )
    assert nr.transform.pose_distance(seed, A, iv.grid)[0] > 10
    r = nr.validate.BandRefiner(
        iv,
        ex,
        iv_valid=nr.io.from_array(np.ones(iv.data.shape, bool), iv.voxel_um),
        dz_um=(24.0, 12.0),
        lat_um=15.0,
        dog_um=(1.5, 8.0),
    ).refine(seed)
    assert (
        r.ok
        and any(not x.get("rejected") for x in r.rounds)
        and r.score > r.score_seed
    )
    assert abs(r.affine[0, 0] - 0.9) < 0.05
    assert nr.transform.pose_distance(r.affine, A, iv.grid)[0] < 3.0


def test_bandrefine_guard_keeps_a_good_seed(gpu):
    """From the true pose the result never scores below the seed and stays
    put."""
    iv, ex, A = _pair(np.random.default_rng(0))
    r = nr.validate.BandRefiner(
        iv,
        ex,
        iv_valid=nr.io.from_array(np.ones(iv.data.shape, bool), iv.voxel_um),
        dz_um=(24.0, 12.0),
        lat_um=15.0,
        dog_um=(1.5, 8.0),
    ).refine(A)
    assert (
        r.score >= r.score_seed
        and nr.transform.pose_distance(r.affine, A, iv.grid)[0] < 2.0
    )
