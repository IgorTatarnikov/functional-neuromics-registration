"""Coordinate-descent refine on the direct density score: port of
scripts/133_bz_stack3d.py direct_maps / direct_z /
direct_descent (refine2), on the GPU.

Score z = (C - E) / sqrt(E + 1): the ex cells, mapped into in-vivo um by the
inverse affine, sample C on K (in-vivo cells as
Gaussians, peak 1) and E on D (the same cells, wide Gaussians, same mass), so E
is the C expected from the local in-vivo density.

Deviations from 133:

- Pose = a perturbation of the seed affine, in in-vivo um about the in-vivo FOV
  middle (pivot): x -> T(t) P M(p) P^-1 (A^-1 e),
  p = (tilt y, tilt x, drift y, drift x, rot, lateral scale, axial factor f).
  133 swept (tilt, azimuth, rot, scale, d0, w, v) of
  its section frame, whose tilted depth axis gave both plane tilt and lateral
  drift with depth; here they are separate affine
  terms. Drift is needed: 697L's verified pose drifts ~40 um laterally over 700
  um of depth and PatchNCC hits carry none.
  133 had no f (section spacing was known); here f is swept too (slab depth
  scale is a search parameter).
- Tilts are in-vivo dz per in-vivo lateral um, drifts in-vivo lateral um per
  in-vivo depth um; windows halve on 133's rule.
- Each 1D sweep and the 3D translation sweep are scored as one batch on the GPU
  (same argmax as 133's loop).
- Scale and f are kept inside scale_lim / f_lim (relative to the seed); 133
  kept scale within +-0.1 of its seed."""

import numpy as np


class DensityScore:
    """K / D maps of the in-vivo cells (N,3 um, in-vivo frame) on a grid_um
    grid over iv_extent_um + pad_um on every side.
    sigma_um / sigma_density_um: (z, y, x) um Gaussian sd of K / D (133: 5 / 4
    um and 15 / 30 um, along depth / lateral)."""

    def __init__(
        self,
        iv_cells,
        iv_extent_um,
        *,
        grid_um=2.0,
        pad_um=60.0,
        sigma_um=(5.0, 4.0, 4.0),
        sigma_density_um=(15.0, 30.0, 30.0),
    ):
        import cupy as cp
        import cupyx.scipy.ndimage as cnd

        self.g, self.pad = float(grid_um), float(pad_um)
        shp = (
            np.ceil(
                (np.asarray(iv_extent_um, float) + 2 * pad_um) / grid_um
            ).astype(int)
            + 1
        )
        i = np.rint(
            (np.asarray(iv_cells, float)[:, :3] + pad_um) / grid_um
        ).astype(int)
        i = i[((i >= 0) & (i < shp)).all(1)]
        V = cp.zeros(tuple(shp), cp.float32)
        cp.add.at(V, tuple(cp.asarray(i.T)), 1.0)
        s, sd = (
            np.asarray(sigma_um) / grid_um,
            np.asarray(sigma_density_um) / grid_um,
        )
        m = (2 * np.pi) ** 1.5 * s.prod()  # K peak 1 per cell; D the same mass
        self.K = cnd.gaussian_filter(V, tuple(s)) * m
        self.D = cnd.gaussian_filter(V, tuple(sd)) * m
        self.hi = (
            shp - 1
        ) * grid_um - pad_um  # in-vivo um of the last grid point

    def __call__(self, Binv, ex_pts):
        """z for each ex -> in-vivo affine in Binv (k,4,4) given ex_pts (M,3)
        cupy ex um. Returns (k,) numpy."""
        import cupy as cp
        import cupyx.scipy.ndimage as cnd

        B = cp.asarray(Binv, cp.float32)
        X = (
            cp.einsum("kij,nj->kni", B[:, :3, :3], ex_pts)
            + B[:, None, :3, 3]
            + self.pad
        ) / self.g
        X = X.reshape(-1, 3).T
        k = len(B)
        C = (
            cnd.map_coordinates(self.K, X, order=1, cval=0.0)
            .reshape(k, -1)
            .sum(1)
        )
        E = (
            cnd.map_coordinates(self.D, X, order=1, cval=0.0)
            .reshape(k, -1)
            .sum(1)
        )
        return cp.asnumpy((C - E) / cp.sqrt(E + 1))


def _delta(p, t, pivot):
    """4x4 in-vivo um -> in-vivo um: about pivot, lateral scale p[5] x rotation
    p[4] deg, axial factor p[6], tilt (p[0], p[1])
    (dz per lateral um), drift (p[2], p[3]) (lateral um per dz um), then
    translate by t (z, y, x) um."""
    th = np.deg2rad(p[4])
    M = np.eye(4)
    M[1:3, 1:3] = p[5] * np.array(
        [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    )
    M[0, 0], M[0, 1:3], M[1:3, 0] = p[6], p[:2], p[2:4]
    C = np.eye(4)
    C[:3, 3] = pivot
    Ci = np.eye(4)
    Ci[:3, 3] = -np.asarray(pivot)
    T = np.eye(4)
    T[:3, 3] = t
    return T @ C @ M @ Ci


def descend(
    A,
    score: DensityScore,
    ex_pts,
    pivot,
    *,
    windows=(0.035, 0.035, 0.05, 0.05, 4.0, 0.05, 0.1),
    shift_um=6.0,
    shift_step_um=2.0,
    n_rounds=12,
    min_gain=0.01,
    min_rot_window=0.25,
    scale_lim=(0.9, 1.1),
    f_lim=(0.8, 1.2),
    margin_um=40.0,
):
    """Coordinate descent from the in-vivo um -> ex um affine A (133
    direct_descent). Each round: 3D translation sweep
    (+-shift_um in shift_step_um steps, in-vivo um), then 1D sweeps of 9 values
    over +-window of tilt y, tilt x (in-vivo dz per
    lateral um), drift y, drift x (lateral um per dz um), rot (deg), lateral
    scale and f (relative); all windows halve when a round gains < min_gain,
    stop when the rot
    window < min_rot_window or after n_rounds. Within a round only ex cells
    within margin_um of the K/D grid at the round's start
    are scored; the returned z uses every ex cell. Returns (z, refined 4x4
    in-vivo um -> ex um)."""
    import cupy as cp

    Binv0 = np.linalg.inv(A)
    E_all = cp.asarray(ex_pts, cp.float32)
    lo, hi = -score.pad - margin_um, score.hi + margin_um
    p, t, win = (
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        np.zeros(3),
        np.array(windows, float),
    )
    ROT, lims = 4, {5: scale_lim, 6: f_lim}
    r = np.arange(-shift_um, shift_um + 1e-9, shift_step_um)
    sh = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)

    def pose(q, s):
        return _delta(q, s, pivot) @ Binv0

    lo_c, hi_c = cp.asarray(lo, cp.float32), cp.asarray(hi, cp.float32)

    # ex cells within margin_um of the grid at the current pose; the rest
    # sample 0 (cval) unless moved in
    def near_grid():
        Bc = cp.asarray(pose(p, t), cp.float32)
        X = E_all @ Bc[:3, :3].T + Bc[:3, 3]
        return E_all[cp.all((X >= lo_c) & (X <= hi_c), axis=1)]

    for _ in range(n_rounds):
        E = near_grid()
        start = best = float(score(pose(p, t)[None], E)[0])
        z = score(np.stack([pose(p, t + o) for o in sh]), E)
        k = int(np.argmax(z))
        if z[k] > best:
            best, t = float(z[k]), t + sh[k]
        for j, w in enumerate(win):
            vals = p[j] + w / 4 * np.arange(-4, 5)
            if j in lims:
                vals = vals[(vals >= lims[j][0]) & (vals <= lims[j][1])]
            qs = [np.r_[p[:j], v, p[j + 1 :]] for v in vals]
            z = score(np.stack([pose(q, t) for q in qs]), E)
            k = int(np.argmax(z))
            if z[k] > best:
                best, p = float(z[k]), qs[k]
        if best - start < min_gain:
            win /= 2
        if win[ROT] < min_rot_window:
            break
    B = pose(p, t)
    return float(score(B[None], E_all)[0]), np.linalg.inv(B)
