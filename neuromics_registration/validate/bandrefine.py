"""Image-NCC band refinement of a pose: no cell detection, so it works whatever
the soma polarity (dark GCaMP holes,
bright somata, inverted nuclei) as long as in-vivo and ex correlate positively.

At the current pose, for every in-vivo depth band (band_slices) x lateral tile
(tiles x tiles): the band mean (log1p, DoG)
is matched against ex planes resampled at the pose and shifted dz um along ex z
(grid +-dz_um, step dz_step_um), each with
the best lateral shift within +-lat_um (FFT cross-correlation peak, then the
masked NCC at that shift). The best
(dz, dy, dx) of each cell gives a point pair: the in-vivo cell centre -> the
pose's ex point of the shifted centre, + dz.
An affine is fitted to the pairs (weighted by peak NCC; cells under min_ncc or
with dz on the grid edge dropped; then
residual outliers beyond median + 4 MAD dropped and refitted), and the next
round starts from it with the next (smaller) dz
range. Guard: a round is accepted only if the pose score (median over cells of
the best-lateral-shift NCC at dz = 0) does
not drop and the depth axis keeps its sign; otherwise the refinement stops at
the previous pose (rounds[-1]["rejected"]).
Without the guard a 20 um + 3 deg lateral seed on the thin IAA1147512 n20 stack
collapsed f to ~0 (derivatives/band_refine_gate).

Why (derivatives/oli_m0107/SUMMARY.md, 2026-12-03): PatchNCC's depth axis (f,
d0) is weakly determined and is pulled
off when the detected ex pia is wrong (OLI-M-0107: pia 71 um too deep -> f 0.62
vs 0.95; 697L seed f 0.333 vs 0.421).
The DescentVerifier repairs depth only when bright cells pair up; this refiner
does not need cells."""

import logging
from dataclasses import dataclass, field

import numpy as np

from ..io import Volume
from ..transform import apply

log = logging.getLogger("neuromics_registration")


@dataclass
class BandRefineResult:
    """affine: refined 4x4 (in-vivo um -> ex um). rounds: per round dict(dz_um,
    n_used, n_cells, f, score, residual_lat_um,
    residual_z_um, rejected). cells: the last accepted round's per-cell table
    (band, tile, ncc, dz, dy_um, dx_um, edge).
    ok: False when a round had too few usable cells. score_seed / score:
    BandRefiner.score of the seed / the result
    (the result never scores below the seed)."""

    affine: np.ndarray
    rounds: list = field(default_factory=list)
    cells: list = field(default_factory=list)
    ok: bool = True
    score_seed: float = float("nan")
    score: float = float("nan")

    @property
    def median_ncc(self) -> float:
        v = [c["ncc"] for c in self.cells if c["ncc"] > -1]
        return float(np.median(v)) if v else float("nan")


class BandRefiner:
    """iv: in-vivo Volume oriented (slice 0 nearest the pia,
    nr.io.orient_invivo); ex: the ex Volume matched (same
    polarity as iv). iv_valid: bool Volume (nr.preprocess.invivo_mask; None =
    computed). band_slices: in-vivo slices
    per band; tiles: lateral tiles per side; dz_um: per-round +- ex-z search
    (um), shrinking; lat_um: max lateral shift;
    dog_um: (small, large) DoG sigmas (um), applied on the in-vivo lateral
    grid; min_ncc: a cell's peak NCC must reach it;
    min_cells: fewer usable cells -> stop (ok False). GPU (cupy)."""

    def __init__(
        self,
        iv: Volume,
        ex: Volume,
        *,
        iv_valid: Volume | None = None,
        band_slices=8,
        tiles=2,
        dz_um=(80.0, 24.0, 12.0),
        dz_step_um=4.0,
        lat_um=40.0,
        dog_um=(1.0, 10.0),
        min_ncc=0.06,
        min_cells=12,
    ):
        import cupy as cp
        from cupyx.scipy import ndimage as cndi

        from ..preprocess import invivo_mask

        self.cp, self.cndi = cp, cndi
        self.iv_vox = np.asarray(iv.voxel_um, float)
        self.ex_vox = np.asarray(ex.voxel_um, float)
        nz, self.ny, self.nx = iv.data.shape
        valid = (
            iv_valid if iv_valid is not None else invivo_mask(iv)
        ).data.astype(bool)
        self.sig = (dog_um[0] / self.iv_vox[1], dog_um[1] / self.iv_vox[1])
        self.bands = [
            (a, min(a + band_slices, nz))
            for a in range(0, nz - band_slices // 2, band_slices)
        ]
        ivd = np.asarray(iv.data, np.float32)
        self.iv_b = [
            (
                self._dog(
                    cp.asarray(np.log1p(np.clip(ivd[a:b].mean(0), 0, None)))
                ),
                cp.asarray(valid[a:b].all(0)),
            )
            for a, b in self.bands
        ]
        self.ex = cp.log1p(
            cp.clip(cp.asarray(np.asarray(ex.data, np.float32)), 0, None)
        )
        ty, tx = (
            np.linspace(0, self.ny, tiles + 1).astype(int),
            np.linspace(0, self.nx, tiles + 1).astype(int),
        )
        self.tiles = [
            (slice(ty[i], ty[i + 1]), slice(tx[j], tx[j + 1]))
            for i in range(tiles)
            for j in range(tiles)
        ]
        self.dz_um, self.dz_step, self.min_ncc, self.min_cells = (
            tuple(dz_um),
            dz_step_um,
            min_ncc,
            min_cells,
        )
        self.lat = int(round(lat_um / self.iv_vox[1]))
        Y, X = np.mgrid[0 : self.ny, 0 : self.nx]
        self.yx_um = np.c_[
            Y.ravel() * self.iv_vox[1], X.ravel() * self.iv_vox[2]
        ]

    def _dog(self, a):
        g = self.cndi.gaussian_filter
        return g(a, self.sig[0]) - g(a, self.sig[1])

    def _ex_plane(self, A, z_um, dz):
        """Ex (log1p, DoG) at in-vivo depth z_um under A, shifted dz um along
        ex z; with its valid mask."""
        cp = self.cp
        P = np.c_[np.full(len(self.yx_um), z_um), self.yx_um]
        q = apply(A, P)
        q[:, 0] += dz
        e = self.cndi.map_coordinates(
            self.ex,
            cp.asarray((q / self.ex_vox).T, cp.float32),
            order=1,
            cval=cp.nan,
        )
        e = e.reshape(self.ny, self.nx)
        ok = cp.isfinite(e)
        if not bool(ok.any()):
            return e, ok
        return self._dog(cp.where(ok, e, cp.nanmedian(e))), ok

    def _best_shift(self, a, b, m):
        """(masked NCC at the best lateral shift within +-lat px, dy, dx): b
        moved by (dy, dx) onto a."""
        cp = self.cp
        a = cp.where(m, a - a[m].mean(), 0)
        b = cp.where(m, b - b[m].mean(), 0)
        x = cp.fft.fftshift(
            cp.real(cp.fft.ifft2(cp.fft.fft2(a) * cp.conj(cp.fft.fft2(b))))
        )
        cy, cx = x.shape[0] // 2, x.shape[1] // 2
        L = self.lat
        w = x[cy - L : cy + L + 1, cx - L : cx + L + 1]
        i = int(cp.argmax(w))
        dy, dx = i // w.shape[1] - L, i % w.shape[1] - L
        bs = cp.roll(b, (dy, dx), (0, 1))
        ms = m & cp.roll(m, (dy, dx), (0, 1))
        if float(ms.mean()) < 0.3:
            return -1.0, dy, dx
        aa, bb = a[ms] - a[ms].mean(), bs[ms] - bs[ms].mean()
        return (
            float(
                (aa * bb).sum() / cp.sqrt((aa * aa).sum() * (bb * bb).sum())
            ),
            dy,
            dx,
        )

    def score(self, A) -> float:
        """Pose score: median over band x tile cells of the best-lateral-shift
        NCC with no depth offset."""
        return float(np.median([c["ncc"] for c in self._round(A, 0.0)[0]]))

    def _round(self, A, dzr):
        dzs = (
            np.arange(-dzr, dzr + 1e-9, self.dz_step)
            if dzr > 0
            else np.array([0.0])
        )
        cells, src, dst, w = [], [], [], []
        for (a, b), (ib, bm) in zip(self.bands, self.iv_b):
            zc = (a + b - 1) / 2 * self.iv_vox[0]
            planes = [self._ex_plane(A, zc, dz) for dz in dzs]
            for ti, (sy, sx) in enumerate(self.tiles):
                sc = []
                for ed, ok in planes:
                    m = bm[sy, sx] & ok[sy, sx]
                    sc.append(
                        self._best_shift(ib[sy, sx], ed[sy, sx], m)
                        if float(m.mean()) > 0.4
                        else (-1.0, 0, 0)
                    )
                k = int(np.argmax([s[0] for s in sc]))
                v, dy, dx = sc[k]
                edge = len(dzs) > 1 and k in (0, len(dzs) - 1)
                yc, xc = (
                    (sy.start + sy.stop - 1) / 2,
                    (sx.start + sx.stop - 1) / 2,
                )
                cells.append(
                    dict(
                        band=(a, b),
                        tile=ti,
                        ncc=v,
                        dz=float(dzs[k]),
                        dy_um=float(dy * self.iv_vox[1]),
                        dx_um=float(dx * self.iv_vox[2]),
                        edge=bool(edge),
                    )
                )
                if v < self.min_ncc or edge:
                    continue
                # ex content at in-vivo (yc - dy, xc - dx) matched in-vivo (yc,
                # xc)
                q = apply(
                    A,
                    [
                        [
                            zc,
                            (yc - dy) * self.iv_vox[1],
                            (xc - dx) * self.iv_vox[2],
                        ]
                    ],
                )[0]
                q[0] += dzs[k]
                src.append([zc, yc * self.iv_vox[1], xc * self.iv_vox[2]])
                dst.append(q)
                w.append(v)
        return cells, np.array(src), np.array(dst), np.array(w)

    def refine(self, A) -> BandRefineResult:
        A = np.asarray(A, float)
        A = A if A.shape == (4, 4) else np.vstack([A, [0, 0, 0, 1]])
        res = BandRefineResult(A.copy())
        best = self.score(A)
        res.score_seed = best
        for dzr in self.dz_um:
            cells, src, dst, w = self._round(res.affine, dzr)
            if len(src) < self.min_cells or np.ptp(src[:, 0]) < 30:
                res.ok = False
                res.rounds.append(
                    dict(
                        dz_um=dzr,
                        n_used=len(src),
                        n_cells=len(cells),
                        note="too few usable cells",
                    )
                )
                log.info(
                    "band refine: round +-%g um: %d/%d usable cells, stopping",
                    dzr,
                    len(src),
                    len(cells),
                )
                break
            X = np.c_[src, np.ones(len(src))]
            keep = np.ones(len(src), bool)
            for _ in range(
                3
                # weighted LS, then drop residual outliers (median + 4 MAD) and
                # refit
            ):
                sw = np.sqrt(w[keep])[:, None]
                M = np.linalg.lstsq(X[keep] * sw, dst[keep] * sw, rcond=None)[
                    0
                ].T
                e = np.linalg.norm(dst - X @ M.T, axis=1)
                med = np.median(e[keep])
                mad = np.median(np.abs(e[keep] - med))
                k2 = e <= med + 4 * max(mad, 0.5)
                if (k2 == keep).all() or k2.sum() < self.min_cells:
                    break
                keep = k2
            r = (dst - X @ M.T)[keep]
            B = np.vstack([M, [0, 0, 0, 1]])
            sc = self.score(B)
            info = dict(
                dz_um=dzr,
                n_used=int(keep.sum()),
                n_cells=len(cells),
                f=float(B[0, 0]),
                score=sc,
                residual_lat_um=float(np.median(np.hypot(r[:, 1], r[:, 2]))),
                residual_z_um=float(np.median(np.abs(r[:, 0]))),
            )
            if sc < best or np.sign(B[0, 0]) != np.sign(res.affine[0, 0]):
                info["rejected"] = True
                res.rounds.append(info)
                log.info(
                    "band refine: round +-%g um rejected (score %.3f < %.3f "
                    "or depth axis flipped, f %.3f)",
                    dzr,
                    sc,
                    best,
                    B[0, 0],
                )
                break
            res.affine, best, res.cells = B, sc, cells
            res.rounds.append(info)
            log.info(
                "band refine: round +-%g um: %d/%d cells, f %.3f, score "
                "%.3f, residual %.1f / %.1f um",
                dzr,
                info["n_used"],
                len(cells),
                B[0, 0],
                sc,
                info["residual_lat_um"],
                info["residual_z_um"],
            )
        res.score = best
        return res
