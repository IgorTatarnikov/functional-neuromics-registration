"""PatchNCC proposer: patch-vote masked NCC, port of scripts/101_br_ncc.py
(patches, pose, hit) on the iaa2_search engine
(propose/_ncc.py), with per-hit landmarks -> robust affine from
scripts/pvb_fit.py (landmarks, fit_lm).

Score of a lateral pose (mirror, rot, scale): the square-padded in-vivo band
template is cut into overlapping patches; per
patch and band, the masked-NCC map against the ex planes, band b read at plane
depth d0 + f * d_b and shifted laterally by
drift * (d_b - mean d); mean over bands, max over (d0, f, drift) -> z-scored
over valid translations -> max-filter +-tol_um
-> rolled to FOV-centre coordinates -> mean over patches
(vote.zscore_maxfilter, vote.combine "mean"). One hit per pose
(the map argmax, 101.hit); hits are ranked on that score, deduped, and the
top_k survivors get a landmark affine.

Deviations from 101_br_ncc / iaa2_search / pvb_fit:

- Depth units per in-vivo um: band depth d_b is um below slice 0 of the
  oriented stack (101: slice index), so f and
  drift are ex um per in-vivo um (101's FS and DRIFT are per slice: divide by
  the z-step; e.g. 2 um steps: f 0.30-0.60, drift 0.05).
- Pose scale = ex um per in-vivo um; the warp scale is scale * bands.px_um /
  planes.px_um target px per template px
  (101: um per in-vivo px with IV_UM = 1).
- Square padding is generic: (G - side) // 2 zero px before, the rest after, G
  = max(Y, X) (101: 452 -> 512, 30 each side).
  Patch offsets are taken from the data centre in padded px (101: 255.5, the
  same for symmetric padding).
- Patch side = int(patch_frac * G); centres at patch_centres_frac * G unless
  patch_centres_px (101: PS 192, PCY, PCX).
  A patch starts at round(centre) - side // 2 and its centre is start + (side -
  1) / 2 (101: centre - 0.5).
- d0 grid = ``np.arange(*d0_um)``, or prior.depth_window_um (lo..hi) at d0_um's
  step when set; f grid = prior.axial_factors(f_step) (101: D0, FS env).
- The MaskedNCC FFT size follows the largest scale used (101: default SCALES
  max 1.24); NCC values are unchanged.
- Landmarks (pvb_fit.landmarks) use the same patches and (d0, f) grid as the
  score plus the score's drift grid (pvb_fit had
  no drift): band b is read at peak - its drift shift, so per-band landmarks
  carry the drift. Each (d0, f, drift) map is
  z-scored over translations where every shifted band is valid (pvb_fit: over
  Sm > -0.5, which after the shifts counts
  wrapped-in invalid borders as valid; their -1s inflate the sd and drift never
  wins). Without both, PatchNCC landmarks on a solved dataset
  chose f 0.30-0.35 (truth 0.42) and the affine was 28 um (median) off; with
  both, 7 um, inside the verifier's capture.
  Ex z = planes.pia_z_um at the landmark + depth_sign * plane depth (pvb_fit:
  depth below a flat stack top). A patch with no
  in-stack (d0, f) gives no landmark.
- Landmark fit (fit_landmarks) = transform.fit_affine_robust (pvb_fit.fit_lm,
  keep = patch z >= lm_zmin). pvb_fit used raw
  lstsq throughout; here, with < 4 kept landmarks or kept landmarks from < 3
  non-collinear patches (rank-deficient lateral
  rows) the affine is the grid-pose affine (median f and d0 of the patches) +
  the mean landmark offset, and with a kept
  depth spread < 30 um transform.fit_affine refits the lateral rows on that
  base.
- Ex lateral um = plane px * planes.px_um, as 101 (ignores the block-mean
  centre offset of (k - 1) / 2 ex voxels, < 1 um
  on the reference data). In-vivo lateral um = data px * bands.px_um on both
  axes (square
  in-vivo pixels).
- One peak per pose (101.hit's argmax; spec 4.3's "top 3 per pose with
  suppression" is CellFFT's), no per-combo ranking.
- Non-finite pose scores are dropped.
- Hit.params f / d0_um come from the fitted landmark affine (f = depth_sign *
  A[0, 0]; d0 = depth below the pia of the
  mapped slice-0 FOV centre), each snapped to the nearest grid value, and those
  drive the edge flags; the medians of the
  patches' landmark (d0, f) choices are kept as diagnostics f_median /
  d0_median (independent per-patch medians trade d0
  against f and misflag edges).
- Hit.params centre_ex_um is the vote-peak FOV centre (101.hit), kept for 101
  parity: the per-patch max-filter leaves a
  flat top whose first index argmax returns, so it sits up to -tol_um in y and
  x; the pose centre is apply(affine, centre).
"""

import logging
import time

import numpy as np

from ..detect import Bands, Planes, _zs
from ..prior import Prior
from ..transform import apply, fit_affine, fit_affine_robust, pose_to_affine
from ..vote import combine, dedupe, zscore_maxfilter
from ._ncc import MaskedNCC, pose_R, warped_side
from .base import Hit, edge_flags

log = logging.getLogger(__name__)


def ex_z_um(planes: Planes, yx_px, depth_um, depth_sign):
    """Ex z (um, ex array as stored) of a point at plane-grid px yx_px = (y, x)
    lying depth_um below the pia:
    planes.pia_z_um at the nearest plane pixel (clipped to the grid) +
    depth_sign * depth_um
    (depth_sign = Prior.depth_sign: -1 when the pia is at z max, +1 at z
    min)."""
    iy, ix = (
        int(np.clip(round(float(v)), 0, s - 1))
        for v, s in zip(yx_px, planes.pia_z_um.shape)
    )
    return float(planes.pia_z_um[iy, ix] + depth_sign * depth_um)


def fit_landmarks(X, Y, keep, base):
    """Landmark affine (pvb_fit.fit_lm): X in-vivo um, Y ex um (N, 3), keep =
    initial bool mask, base = grid-pose 4x4.
    transform.fit_affine_robust when >= 4 landmarks are kept; then, if the kept
    landmarks come from < 3 non-collinear
    in-vivo (y, x) positions (distinct patches; the lateral rows are
    rank-deficient), base + mean landmark offset; else,
    if their depth spread is < 30 um, transform.fit_affine with base (lateral
    rows only). Returns (4x4, final keep)."""
    keep = np.asarray(keep, bool).copy()
    A = base
    if keep.sum() >= 4:
        A, keep = fit_affine_robust(X, Y, keep=keep)
    P = np.unique(X[keep, 1:], axis=0)
    if len(P) < 3 or np.linalg.matrix_rank(P - P.mean(0)) < 2:
        A = np.array(base, float)
        if keep.any():
            A[:3, 3] += (Y[keep] - apply(base, X[keep])).mean(0)
    elif np.ptp(X[keep, 0]) < 30:
        A, _ = fit_affine(X[keep], Y[keep], base=base)
    return A, keep


def _snap(v, grid):
    """Nearest grid value (values beyond an end snap to that end)."""
    return float(grid[np.argmin(np.abs(np.asarray(grid) - v))])


class PatchNCC:
    """bands: in-vivo depth bands (detect.invivo_bands); planes: ex planes
    below the pia (detect.exvivo_planes).
    patch_frac: patch side / padded template side. patch_centres_frac: patch
    centres (y and x) as fractions of the template
    side; patch_centres_px: (y centres, x centres) in padded-template px,
    overrides it. Patches with mask mean < 0.5 are skipped.
    min_overlap: valid translation = template mask overlaps the ex mask by >
    this fraction of its area.
    d0_um: (start, stop, step) um, np.arange grid of the plane depth at in-vivo
    slice 0; with Prior.depth_window_um set,
    the grid is that window at this step instead (a stack starting deep below
    the pia).
    drift_um_per_um: max lateral drift, ex um per in-vivo um of depth;
    drift_step: its grid step (None = drift -> 3x3 grid).
    tol_um: +- um max-filter tolerance per patch. rot_step: deg. scale_ratio:
    geometric lateral-scale step.
    f_step: axial-factor step (ex um per in-vivo um). lm_radius_um: landmark
    search radius (ex um) around the predicted
    patch centre. lm_zmin: landmarks of patches with z below this are not
    fitted."""

    name = "patchncc"

    def __init__(
        self,
        bands: Bands,
        planes: Planes,
        *,
        patch_frac=0.375,
        patch_centres_frac=(0.25, 0.5, 0.75),
        patch_centres_px: tuple[tuple[float, ...], tuple[float, ...]]
        | None = None,
        min_overlap=0.7,
        d0_um=(0.0, 160.0, 10.0),
        drift_um_per_um=0.05,
        drift_step=None,
        tol_um=15.0,
        rot_step=3.0,
        scale_ratio=1.04,
        f_step=0.1,
        lm_radius_um=30.0,
        lm_zmin=3.0,
    ):
        import cupy as cp

        self.bands, self.planes = bands, planes
        self.min_overlap, self.d0_um, self.tol_um = (
            min_overlap,
            tuple(d0_um),
            tol_um,
        )
        self.rot_step, self.scale_ratio, self.f_step = (
            rot_step,
            scale_ratio,
            f_step,
        )
        self.lm_radius_um, self.lm_zmin = lm_radius_um, lm_zmin
        dr = drift_um_per_um
        dv = (
            np.round(np.arange(-dr, dr + 1e-9, drift_step or dr), 6)
            if dr
            else np.zeros(1)
        )
        self.drifts = [(float(dy), float(dx)) for dy in dv for dx in dv]
        self.bdep = np.asarray(bands.depth_um, float)
        _, Y, X = bands.images.shape
        G = max(Y, X)
        pad = (
            ((G - Y) // 2, G - Y - (G - Y) // 2),
            ((G - X) // 2, G - X - (G - X) // 2),
        )
        img = np.pad(bands.images, ((0, 0), *pad))
        m = np.pad(bands.mask, pad)
        self.pad = np.array([pad[0][0], pad[1][0]], float)
        self.fov_c = np.array([(Y - 1) / 2, (X - 1) / 2]) + self.pad
        self.side = side = int(patch_frac * G)
        cys, cxs = (
            patch_centres_px
            if patch_centres_px is not None
            else [[f * G for f in patch_centres_frac]] * 2
        )
        self.patches = []
        for cy in cys:
            for cx in cxs:
                y0, x0 = int(round(cy)) - side // 2, int(round(cx)) - side // 2
                if min(y0, x0) < 0 or max(y0, x0) + side > G:
                    raise ValueError(
                        f"patch at ({cy}, {cx}) px, side {side} leaves "
                        f"the {G} px template"
                    )
                sl = np.s_[y0 : y0 + side, x0 : x0 + side]
                mp = m[sl]
                if mp.mean() < 0.5:
                    continue
                self.patches.append(
                    dict(
                        c=np.array([y0, x0]) + (side - 1) / 2,
                        m=cp.asarray(mp, cp.float32),
                        b=[cp.asarray(_zs(b[sl], mp)) for b in img],
                    )
                )
        if not self.patches:
            raise ValueError("no patch has mask mean >= 0.5")
        self._eng = None
        self._grid_cache: tuple | None = None

    def _engine(self, need_px):
        if self._eng is None or self._eng.nmax < need_px:
            self._eng = MaskedNCC(self.planes, need_px, self.min_overlap)
        return self._eng

    def _scale_px(self, scale):
        return scale * self.bands.px_um / self.planes.px_um

    def _grids(self, prior: Prior):
        """(d0 grid, f grid, combos [(d0, f, plane index per band)], (band,
        plane) pairs), cached per prior."""
        if self._grid_cache is not None and self._grid_cache[0] == prior:
            return self._grid_cache[1]
        if prior.depth_window_um is None:
            d0s = np.arange(*self.d0_um)
        else:
            lo, hi = prior.depth_window_um
            d0s = np.arange(lo, hi + 1e-9, self.d0_um[2])
        fs = prior.axial_factors(self.f_step)
        tdep = self.planes.depth_um
        combos = [
            (
                float(d0),
                float(f),
                tuple(
                    int(np.argmin(np.abs(tdep - (d0 + f * d))))
                    for d in self.bdep
                ),
            )
            for d0 in d0s
            for f in fs
        ]
        pairs = sorted(
            {(b, k) for _, _, ks in combos for b, k in enumerate(ks)}
        )
        self._grid_cache = (prior, (d0s, fs, combos, pairs))
        return self._grid_cache[1]

    def _vote(self, mirror, rot_deg, scale, prior):
        """101.pose: (mean patch-vote map, per-patch maps, warped side n,
        engine)."""
        import cupy as cp

        _, _, combos, pairs = self._grids(prior)
        sp, px = self._scale_px(scale), self.planes.px_um
        eng = self._engine(warped_side(self.side, sp))
        Rpx = pose_R(rot_deg, sp, mirror)
        fp = int(round(self.tol_um / px)) * 2 + 1
        zs_ = []
        for p in self.patches:
            ncc, n = eng.maps(p["b"], p["m"], sp, rot_deg, mirror, pairs)
            M = None
            for dy, dx in self.drifts:
                sh = self._shifts(dy, dx)
                r = {
                    (b, k): cp.roll(v, sh[b], axis=(0, 1))
                    for (b, k), v in ncc.items()
                }
                for _, _, ks in combos:
                    Sm = sum(r[b, k] for b, k in enumerate(ks)) / len(ks)
                    M = Sm if M is None else cp.maximum(M, Sm)
                del r
            del ncc
            off = Rpx @ (p["c"] - self.fov_c)
            zs_.append(
                cp.roll(
                    zscore_maxfilter(M, M > -0.5, fp),
                    (-int(round(off[0])), -int(round(off[1]))),
                    axis=(0, 1),
                )
            )
            del M
        return combine(zs_, "mean"), zs_, n, eng

    def _shifts(self, dy, dx):
        """Per-band (y, x) target-px roll that undoes drift (dy, dx) ex um per
        in-vivo um about the mean band depth: band b
        matched at peak - roll. The drift grid is symmetric, so the score (max
        over drifts) does not depend on the sign."""
        px, mid = self.planes.px_um, self.bdep.mean()
        return [
            (
                int(round(-dy * (d - mid) / px)),
                int(round(-dx * (d - mid) / px)),
            )
            for d in self.bdep
        ]

    def score_pose(
        self, mirror, rot_deg, scale, prior: Prior
    ) -> tuple[float, np.ndarray, list[float]]:
        """101.hit at one lateral pose (scale = ex um per in-vivo um):
        (patch-vote score at the map peak,
        ex (y, x) um of the FOV centre there, per-patch z there). d0 / f grids
        come from prior and the constructor."""
        import cupy as cp

        A, zs_, n, eng = self._vote(mirror, rot_deg, scale, prior)
        i = int(cp.argmax(A))
        cy, cx = eng.unwrap(i, n)
        return (
            float(A.ravel()[i]),
            np.array([cy, cx]) * self.planes.px_um,
            [float(z.ravel()[i]) for z in zs_],
        )

    def landmark_affine(
        self, mirror, rot_deg, scale, centre_ex_yx_um, prior: Prior
    ) -> tuple[np.ndarray, list[dict]]:
        """pvb_fit.landmarks + fit_lm at a fixed lateral pose with the FOV
        centre at ex (y, x) um centre_ex_yx_um.
        Per patch: the best per-(d0, f, drift) z-scored NCC peak within
        lm_radius_um of the predicted patch centre (in-stack
        (d0, f) only; z-scored where every drift-shifted band is valid) -> one
        landmark per band at the peak minus that band's
        drift shift: in-vivo (band depth, patch centre y, x) um <-> ex (z, y,
        x) um.
        Returns (4x4 affine, landmarks [dict(patch, band, z, d0_um, f, drift
        (ex um per in-vivo um), iv_um, ex_um, keep)])."""
        import cupy as cp

        d0s, fs, combos, pairs = self._grids(prior)
        sign, px, tdep = (
            prior.depth_sign,
            self.planes.px_um,
            self.planes.depth_um,
        )
        sp = self._scale_px(scale)
        eng = self._engine(warped_side(self.side, sp))
        Rpx = pose_R(rot_deg, sp, mirror)
        cen = np.asarray(centre_ex_yx_um, float) / px
        inside = [
            c
            for c in combos
            if tdep.min() <= c[0] + c[1] * self.bdep[0]
            and c[0] + c[1] * self.bdep[-1] <= tdep.max()
        ]
        lms = []
        for pi, p in enumerate(self.patches):
            ncc, n = eng.maps(p["b"], p["m"], sp, rot_deg, mirror, pairs)
            exp = cen + Rpx @ (
                p["c"] - self.fov_c
            )  # predicted patch centre, target px
            cy, cx = eng.centre_grids(n)
            near = (cy - exp[0]) ** 2 + (cx - exp[1]) ** 2 <= (
                self.lm_radius_um / px
            ) ** 2
            del cy, cx
            ok0 = (
                next(iter(ncc.values())) > -0.5
                # validity depends on the masks only: the same for every (band,
                # plane)
            )
            best = None
            for dy, dx in self.drifts:
                sh = self._shifts(dy, dx)
                ok = ok0.copy()
                for s in sh:
                    ok &= cp.roll(ok0, s, axis=(0, 1))
                if not bool((ok & near).any()):
                    continue
                r = {
                    bk: cp.roll(v, sh[bk[0]], axis=(0, 1))
                    for bk, v in ncc.items()
                }
                for d0, f, ks in inside:
                    Sm = sum(r[b, k] for b, k in enumerate(ks)) / len(ks)
                    z = cp.where(
                        near & ok,
                        (Sm - Sm[ok].mean()) / (Sm[ok].std() + 1e-6),
                        -99,
                    )
                    i = int(cp.argmax(z))
                    if best is None or float(z.ravel()[i]) > best[0]:
                        best = (
                            float(z.ravel()[i]),
                            d0,
                            f,
                            ks,
                            i,
                            sh,
                            (dy, dx),
                        )
                del r
            del ncc
            if best is None:
                continue
            zv, d0, f, ks, i, sh, dr = best
            ly, lx = eng.unwrap(i, n)
            iv_yx = (p["c"] - self.pad) * self.bands.px_um
            for b, k in enumerate(ks):
                by, bx = (
                    ly - sh[b][0],
                    lx - sh[b][1],
                )  # roll moved band b by sh[b]: it matched at peak - sh[b]
                lms.append(
                    dict(
                        patch=pi,
                        band=b,
                        z=zv,
                        d0_um=d0,
                        f=f,
                        drift=dr,
                        iv_um=[float(self.bdep[b]), *iv_yx],
                        ex_um=[
                            ex_z_um(self.planes, (by, bx), tdep[k], sign),
                            by * px,
                            bx * px,
                        ],
                    )
                )
        d0m, fm = self._median_choice(lms, d0s, fs)
        A0 = pose_to_affine(
            mirror=mirror,
            rot_deg=rot_deg,
            scale=scale,
            f=fm,
            depth_sign=sign,
            centre_iv_um=self._centre_iv_um(),
            centre_ex_um=[
                ex_z_um(self.planes, cen, d0m, sign),
                *centre_ex_yx_um,
            ],
        )
        A, keep = fit_landmarks(
            np.array([lm["iv_um"] for lm in lms]).reshape(-1, 3),
            np.array([lm["ex_um"] for lm in lms]).reshape(-1, 3),
            np.array([lm["z"] >= self.lm_zmin for lm in lms], bool),
            A0,
        )
        for lm, k in zip(lms, keep):
            lm["keep"] = bool(k)
        return A, lms

    def _centre_iv_um(self):
        """In-vivo um (z = 0, y, x) of the slice-0 FOV centre (Grid.centre_um
        for square pixels)."""
        _, Y, X = self.bands.images.shape
        return np.array([0.0, (Y - 1) / 2, (X - 1) / 2]) * [
            1,
            self.bands.px_um,
            self.bands.px_um,
        ]

    @staticmethod
    def _median_choice(lms, d0s, fs):
        """Median (d0, f) over the patches' landmark choices; grid medians when
        there is no landmark."""
        ch = {lm["patch"]: (lm["d0_um"], lm["f"]) for lm in lms}
        if not ch:
            return float(np.median(d0s)), float(np.median(fs))
        d0m, fm = np.median(list(ch.values()), 0)
        return float(d0m), float(fm)

    def propose(self, prior: Prior, top_k: int) -> list[Hit]:
        """Score every (mirror, scale, rot) of the prior grids, one hit per
        pose; rank by score, dedupe, keep top_k and fit
        each one's landmark affine (rank 0 = best)."""
        d0s, fs, _, _ = self._grids(prior)
        grids = dict(
            rot_deg=prior.rotations(self.rot_step),
            scale=prior.lateral_scales(self.scale_ratio),
            f=fs,
            d0_um=d0s,
        )
        self._engine(
            warped_side(self.side, self._scale_px(grids["scale"].max()))
        )
        n = len(prior.mirrors()) * len(grids["scale"]) * len(grids["rot_deg"])
        log.info(
            "patchncc: %d poses (mirror x scale x rot) x %d (d0, f) combos",
            n,
            len(d0s) * len(fs),
        )
        t0 = time.perf_counter()
        cands = []
        i, every = (
            0,
            max(1, n // 20),
            # progress: ~20 log lines per search (pose count, elapsed, ETA,
            # best so
            # far)
        )
        for mirror in prior.mirrors():
            for scale in grids["scale"]:
                for rot in grids["rot_deg"]:
                    s, cen, pz = self.score_pose(mirror, rot, scale, prior)
                    if np.isfinite(s):
                        cands.append(
                            Hit(
                                None,
                                s,
                                self.name,
                                params=dict(
                                    mirror=bool(mirror),
                                    rot_deg=float(rot),
                                    scale=float(scale),
                                    centre_ex_um=cen,
                                    patch_z=pz,
                                ),
                            )
                        )
                    i += 1
                    if i % every == 0 or i == n:
                        dt = time.perf_counter() - t0
                        b = (
                            max(cands, key=lambda h: h.score)
                            if cands
                            else None
                        )
                        log.info(
                            "patchncc: %d/%d poses, %.0f s elapsed, ETA %.0f "
                            "s%s",
                            i,
                            n,
                            dt,
                            dt / i * (n - i),
                            f"; best so far {b.score:.3g} mirror "
                            f"{b.params['mirror']} rot "
                            f"{b.params['rot_deg']:.1f} "
                            f"scale {b.params['scale']:.3f} centre ex um "
                            f"{np.round(b.params['centre_ex_um'], 0)}"
                            if b
                            else "",
                        )
        kept = dedupe(cands)[:top_k]
        for rank, h in enumerate(kept):
            p = h.params
            h.affine, lms = self.landmark_affine(
                p["mirror"], p["rot_deg"], p["scale"], p["centre_ex_um"], prior
            )
            p["d0_median"], p["f_median"] = self._median_choice(lms, d0s, fs)
            p["f"] = _snap(prior.depth_sign * h.affine[0, 0], fs)
            c = apply(h.affine, [self._centre_iv_um()])[
                0
            ]  # slice-0 FOV centre, ex um
            p["d0_um"] = _snap(
                prior.depth_sign
                * (
                    c[0]
                    - ex_z_um(
                        self.planes,
                        c[1:] / self.planes.px_um,
                        0.0,
                        prior.depth_sign,
                    )
                ),
                d0s,
            )
            p.update(
                edge=edge_flags({k: p[k] for k in grids}, grids, prior),
                landmarks=lms,
            )
            h.rank = rank
        log.info(
            "patchncc: %d hits in %.0f s%s",
            len(kept),
            time.perf_counter() - t0,
            f"; best {kept[0].summary()}" if kept else "",
        )
        return kept
