"""Affine transforms. Convention: 4x4 maps in-vivo um (z = depth below slice 0,
y, x) -> ex um (z, y, x)."""

import numpy as np


def apply(A, P):
    """Apply 4x4 affine A to points P (N,3) in um (z, y, x); returns (N,3)
    um."""
    A, P = np.asarray(A, float), np.asarray(P, float).reshape(-1, 3)
    return P @ A[:3, :3].T + A[:3, 3]


def pose_distance(A, B, grid, n=4) -> tuple[float, float]:
    """(median, max) um between where A and B put an n^3 lattice spanning the
    in-vivo grid (in-vivo um -> ex um)."""
    L = np.stack(
        np.meshgrid(
            *[np.linspace(0, e, n) for e in grid.extent_um], indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)
    d = np.linalg.norm(apply(A, L) - apply(B, L), axis=1)
    return float(np.median(d)), float(d.max())


def reframe(
    A,
    *,
    iv_voxel=None,
    iv_origin_um=(0.0, 0.0, 0.0),
    ex_origin_um=(0.0, 0.0, 0.0),
):
    """A (in-vivo um -> ex um) re-expressed for other array frames, applied
    in-vivo voxel first.
    iv_voxel=(old, new): the in-vivo voxel declared when A was made and the one
    now declared (um = index x voxel).
    iv_origin_um: where the new in-vivo array's index 0 sits in the old one, um
    in the new voxel (an in-vivo crop from
    slice a: (a * vz, 0, 0)). ex_origin_um: the same for the ex array (an ex
    crop from plane b: (b * ex_vz, 0, 0))."""
    A = np.asarray(A, float)
    D = np.eye(4)
    if iv_voxel is not None:
        old, new = (np.asarray(v, float) for v in iv_voxel)
        D[:3, :3] = np.diag(old / new)
    T_iv, T_ex = np.eye(4), np.eye(4)
    T_iv[:3, 3] = iv_origin_um
    T_ex[:3, 3] = -np.asarray(ex_origin_um, float)
    return T_ex @ A @ D @ T_iv


def fit_affine(src, dst, base=None, min_z_spread=30.0):
    """Least-squares 3D affine src->dst (Nx3 each, um). Returns (4x4, per-pair
    residual um).
    < 4 pairs: `base` + mean translation offset.
    Landmarks spanning < min_z_spread um in z (src axis 0): the depth row is
    ill-conditioned, so fit only the
    lateral (y, x) rows and keep base's depth row + offset."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    base = np.eye(4) if base is None else np.array(base, float)
    if len(src) < 4:
        A = base.copy()
        if len(src):
            A[:3, 3] += (dst - apply(A, src)).mean(0)
    elif np.ptp(src[:, 0]) < min_z_spread:
        A = base.copy()
        X = np.hstack([src, np.ones((len(src), 1))])
        M, *_ = np.linalg.lstsq(
            X[:, 1:], dst[:, 1:], rcond=None
        )  # (y, x, 1) -> (y, x)
        A[1:3, 1:3], A[1:3, 0], A[1:3, 3] = M[:2].T, 0, M[2]
        A[0, 3] += (dst[:, 0] - apply(A, src)[:, 0]).mean()
    else:
        X = np.hstack([src, np.ones((len(src), 1))])
        M, *_ = np.linalg.lstsq(X, dst, rcond=None)
        A = np.eye(4)
        A[:3, :] = M.T
    return A, np.linalg.norm(apply(A, src) - dst, axis=1)


def fit_affine_robust(src, dst, keep=None, k_mad=4.0, n_iter=5):
    """fit_affine with iterative MAD rejection (residual < median + k_mad*MAD,
    um). Dropped pairs are never
    re-admitted. `keep` = initial bool mask (default all True). Returns (4x4,
    final keep mask)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    keep = (
        np.ones(len(src), bool)
        if keep is None
        else np.asarray(keep, bool).copy()
    )
    for _ in range(n_iter):
        A, _ = fit_affine(src[keep], dst[keep])
        r = np.linalg.norm(apply(A, src) - dst, axis=1)
        med = np.median(r[keep])
        mad = np.median(np.abs(r[keep] - med)) * 1.4826
        new = keep & (r < med + k_mad * mad)
        if (new == keep).all():
            break
        keep = new
    return A, keep


def pose_to_affine(
    *,
    mirror,
    rot_deg,
    scale,
    f,
    depth_sign,
    centre_iv_um,
    centre_ex_um,
    tilt=(0.0, 0.0),
):
    """Build the 4x4 in-vivo um -> ex um affine. q = p - centre_iv_um (um,
    z,y,x);
    L = scale * R(rot_deg) * (diag(1,-1) if mirror else I) on (y, x), R the
    standard 2D rotation
    [[c,-s],[s,c]] (deg); ex_yx = centre_ex_yx + L q_yx;
    ex_z = centre_ex_z + depth_sign*f*q_z + tilt . (L q_yx) (tilt = ex dz per
    ex lateral um, (y, x))."""
    th = np.deg2rad(rot_deg)
    L = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if mirror:
        L = L @ np.diag([1.0, -1.0])
    A = np.eye(4)
    A[1:3, 1:3] = L
    A[0, 0] = depth_sign * f
    A[0, 1:3] = np.asarray(tilt, float) @ L
    A[:3, 3] = np.asarray(centre_ex_um, float) - A[:3, :3] @ np.asarray(
        centre_iv_um, float
    )
    return A


def affine_to_params(A, depth_sign):
    """Invert pose_to_affine: dict(mirror, rot_deg [deg], scale [ex um per
    in-vivo um], f, tilt (y, x))."""
    L = np.asarray(A)[1:3, 1:3]
    d = np.linalg.det(L)
    mirror = bool(d < 0)
    R = L @ np.diag([1.0, -1.0]) if mirror else L
    return dict(
        mirror=mirror,
        rot_deg=float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))),
        scale=float(np.sqrt(abs(d))),
        f=float(depth_sign * A[0, 0]),
        tilt=tuple(np.linalg.solve(L.T, A[0, 1:3])),
    )


def rotate_about(A, deg, centre_ex_yx):
    """Rotate the lateral (y, x) rows of A by `deg` degrees (standard 2D
    rotation, ex space) about the
    ex (y, x) point `centre_ex_yx` (um). Port of br_search.local_scan."""
    th = np.deg2rad(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.asarray(centre_ex_yx, float)
    B = np.array(A, float)
    B[1:3, :3] = R @ A[1:3, :3]
    B[1:3, 3] = R @ (A[1:3, 3] - c) + c
    return B
