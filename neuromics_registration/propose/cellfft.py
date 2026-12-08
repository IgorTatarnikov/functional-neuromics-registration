"""CellFFT proposer: 3D cell-constellation FFT search, port of
scripts/br_search.py (ex_volumes, pieces, search).

Each in-vivo cell piece (n_bands depth bands x tiles lateral tiles) is splatted
at a pose and cross-correlated with the
blurred ex cells over all translations::

    z(t) = (C - E) / sqrt((E + 0.25 rho n_piece) sum g^2),

C = small-blur match mass, E = tissue-normalised density (chance mass), rho =
median density, g = the C blur kernel.
Piece maps are max-pooled and summed; the top peaks per pose are deduped and
each surviving hit gets a full affine from
per-piece landmarks (best offset near the peak at the piece centroid) fitted by
least squares (tilt + shear).

br_search options not ported (add when needed): ANISO (in-vivo y/x pixel aspect
grid), IVTILT (in-vivo pia slope),
LPRIOR (FOV centre restricted to dense ex cell areas), EXFLAT (ex pia
flattening), IVROI / PGRID (in-vivo crop / piece grid).

Deviations from br_search:

- ZPRIOR is pia-relative: Prior.depth_window_um (lo, hi) = ex depth below the
  pia of slice 0 at the FOV centre, so ex z
  lies in sort(ex_pia_z_um + depth_sign * [lo, hi]); needs ex_pia_z_um. Hits
  whose z_slice0_ex is within one pooled
  z-block (pool[0] * voxel_um) of a window bound get "depth" in params["edge"].
- top_k replaces the fixed cap of 30 (also in PER mode, where br_search kept
  every hit); landmarks are fitted only for
  the hits that survive dedupe / per_combo / top_k (same output).
- Pad from the prior grids (max f, max scale) plus a tilt term 2 * max|tilt| *
  lateral extent (br_search: no tilt term).
- Ex volume shape per axis int(extent_um / voxel_um) + 1 (br_search: (nz - 1) *
  dz in z and a square y/x).
- Landmarks -> transform.fit_affine with the grid-pose affine as base: < 4
  pieces = base + mean offset, < 30 um z
  spread = lateral rows only (br_search: raw lstsq).
- Non-finite peaks (fully masked map) are dropped instead of stored as -inf
  hits.
- The per-combo key includes tilt: (mirror, scale, f, tilt).
- score_pose takes prior= (depth sign and pad = map origin); default = the
  prior of the last propose()."""

import logging
import time

import numpy as np

from ..io import Grid
from ..prior import Prior
from ..transform import fit_affine, pose_to_affine
from ..vote import (
    combine,
    combo_key,
    dedupe,
    pool_max,
    rank_per_combo,
    top_peaks,
)
from .base import Hit, edge_flags

log = logging.getLogger(__name__)


class CellFFT:
    """iv_cells: (N, 3) in-vivo um (z = depth below slice 0, y, x) on iv_grid;
    ex_cells: (M, 3) ex um (z, y, x) on ex_grid.
    voxel_um: search voxel (um). sigma_match_um / sigma_density_um: C / E blur
    sigmas (z, y, x) um. occ: tissue
    occupancy threshold (fraction of the median density). n_bands x tiles (ny,
    nx): pieces; pieces with < min_cells
    cells are dropped. pool: max-pool block (voxels). lm_window: +- voxels
    around the peak for per-piece landmarks.
    rot_step: deg; scale_ratio: geometric lateral-scale step; f_step:
    axial-factor step. peaks_per_pose: peaks kept per
    pose. per_combo > 0: keep the top per_combo hits per (mirror, scale, f,
    tilt), deduped within each combination
    (br_search PER). ex_pia_z_um: ex z (um) of the pia, needed only with
    Prior.depth_window_um."""

    name = "cellfft"

    def __init__(
        self,
        iv_cells,
        iv_grid: Grid,
        ex_cells,
        ex_grid: Grid,
        *,
        voxel_um=6.0,
        sigma_match_um=(6, 4, 4),
        sigma_density_um=(6, 30, 30),
        occ=0.1,
        n_bands=3,
        tiles=(2, 2),
        min_cells=20,
        pool=(2, 3, 3),
        lm_window=(3, 5, 5),
        rot_step=2.0,
        scale_ratio=1.07,
        f_step=0.05,
        peaks_per_pose=3,
        per_combo=0,
        ex_pia_z_um: float | None = None,
    ):
        self.iv = np.asarray(iv_cells, float)[:, :3]
        self.S = self.iv - iv_grid.centre_um  # br_search raw - C0
        self.ex = np.asarray(ex_cells, float)[:, :3]
        self.iv_grid, self.ex_grid = iv_grid, ex_grid
        self.vx, self.sig_s, self.sig_l, self.occ = (
            voxel_um,
            sigma_match_um,
            sigma_density_um,
            occ,
        )
        self.pool, self.lm_window = tuple(pool), tuple(lm_window)
        self.rot_step, self.scale_ratio, self.f_step = (
            rot_step,
            scale_ratio,
            f_step,
        )
        self.peaks_per_pose, self.per_combo, self.ex_pia_z_um = (
            peaks_per_pose,
            per_combo,
            ex_pia_z_um,
        )
        self.pieces = self._pieces(n_bands, tiles, min_cells)
        if not self.pieces:
            raise ValueError(
                f"no piece has ≥ min_cells ({min_cells}) cells: "
                f"{len(self.iv)} in-vivo cells in {n_bands} bands x "
                f"{tiles} tiles"
            )
        self._ex_cache = None  # (pad, ex spectra)
        self._prior: Prior | None = None

    def _pieces(self, n_bands, tiles, min_cells):
        """br_search.pieces: depth bands x lateral tiles splitting the in-vivo
        FOV extent evenly about its centre."""
        S = self.S
        d = S[:, 0]
        e = np.linspace(d.min(), d.max() + 1, n_bands + 1)
        (ny, nx), (hy, hx) = tiles, self.iv_grid.extent_um[1:] / 2
        ty = np.digitize(S[:, 1], np.linspace(-hy, hy, ny + 1)[1:-1])
        tx = np.digitize(S[:, 2], np.linspace(-hx, hx, nx + 1)[1:-1])
        out = []
        for i in range(n_bands):
            for qy in range(ny):
                for qx in range(nx):
                    m = (d >= e[i]) & (d < e[i + 1]) & (ty == qy) & (tx == qx)
                    if m.sum() >= min_cells:
                        out.append(m)
        return out

    def _pad(self, prior: Prior):
        """Low-side pad (voxels) that fits the splatted in-vivo cells at every
        pose of the prior grids."""
        iz, iy, ix = self.iv_grid.extent_um
        lat = max(iy, ix) * prior.lateral_scales(self.scale_ratio).max() * 1.42
        tmax = max(abs(float(t)) for tl in prior.tilts for t in tl)
        pz = (
            int(
                (iz * prior.axial_factors(self.f_step).max() + 2 * tmax * lat)
                / self.vx
            )
            + 4
        )
        pl = int(lat / self.vx) + 4
        return pz, pl, pl

    def _ex_volumes(self, pad):
        """br_search.ex_volumes, cached per pad: (rfft C, rfft E, shape, g2,
        rho)."""
        if self._ex_cache is not None and self._ex_cache[0] == pad:
            return self._ex_cache[1]
        self._ex_cache = None
        import cupy as cp
        import cupyx.scipy.ndimage as cnd

        vx = self.vx

        def sv(s):
            return [x / vx for x in s]

        shp = tuple(int(e / vx) + 1 for e in self.ex_grid.extent_um)
        n = cp.zeros(tuple(s + p for s, p in zip(shp, pad)), cp.float32)
        k = (
            np.clip(np.rint(self.ex / vx).astype(int), 0, np.array(shp) - 1)
            + pad
        )
        cp.add.at(n, tuple(cp.asarray(k.T)), 1.0)
        gs = cnd.gaussian_filter(n, sv(self.sig_s), mode="constant")
        gl = cnd.gaussian_filter(n, sv(self.sig_l), mode="constant")
        occ = (
            cnd.gaussian_filter(n, sv((6, 15, 15)), mode="constant")
            > self.occ * float(cp.median(gl[gl > 0.05 * gl.max()]))
        ).astype(cp.float32)
        gl = gl / cp.maximum(
            cnd.gaussian_filter(occ, sv(self.sig_l), mode="constant"), 0.25
        )  # density inside tissue only
        del occ
        r = [
            int(4 * s / vx + 0.5) + 1 for s in self.sig_s
        ]  # impulse box just past the kernel radius: same sum g^2
        d = cp.zeros(tuple(2 * x + 1 for x in r), cp.float32)
        d[tuple(r)] = 1
        g2 = float((cnd.gaussian_filter(d, sv(self.sig_s)) ** 2).sum())
        rho = float(cp.median(gl[gl > 0.05 * gl.max()]))
        out = (cp.fft.rfftn(gs), cp.fft.rfftn(gl), n.shape, g2, rho)
        del n, gs, gl
        self._ex_cache = (pad, out)
        return out

    def _pose(self, mirror, rot_deg, scale, f, tilt, depth_sign):
        """Linear part Lm (package convention), lowest corner lo (um) and voxel
        indices k of the posed in-vivo cells."""
        Lm = pose_to_affine(
            mirror=mirror,
            rot_deg=rot_deg,
            scale=scale,
            f=f,
            depth_sign=depth_sign,
            centre_iv_um=np.zeros(3),
            centre_ex_um=np.zeros(3),
            tilt=tilt,
        )[:3, :3]
        P = self.S @ Lm.T
        lo = P.min(0)
        return Lm, lo, np.rint((P - lo) / self.vx).astype(int)

    def _piece_z(self, k, m, ex):
        import cupy as cp

        Fs, Fl, shp, g2, rho = ex
        vi = cp.zeros(shp, cp.float32)
        cp.add.at(vi, tuple(cp.asarray(k[m].T)), 1.0)
        Fi = cp.conj(cp.fft.rfftn(vi))
        del vi
        cc = cp.fft.irfftn(Fi * Fs, shp)
        ee = cp.fft.irfftn(Fi * Fl, shp)
        return (cc - ee) / cp.sqrt((ee + 0.25 * rho * m.sum()) * g2)

    def _map(self, k, ex):
        return combine(
            [
                pool_max(self._piece_z(k, m, ex), self.pool)
                for m in self.pieces
            ],
            "sum",
        )

    def score_pose(
        self,
        mirror,
        rot_deg,
        scale,
        f,
        tilt=(0, 0),
        *,
        prior: Prior | None = None,
    ):
        """Summed pooled vote map (cupy, pooled voxels) at one pose. prior
        gives the depth sign and the pad (map origin);
        default = the prior of the last propose() call."""
        prior = prior or self._prior
        if prior is None:
            raise ValueError(
                "score_pose needs a prior (pass prior= or call propose first)"
            )
        pad = self._pad(prior)
        return self._map(
            self._pose(mirror, rot_deg, scale, f, tilt, prior.depth_sign)[2],
            self._ex_volumes(pad),
        )

    def propose(self, prior: Prior, top_k: int) -> list[Hit]:
        """Search the prior grids; return up to top_k hits ranked by summed
        pooled z (rank 0 = best)."""
        import cupy as cp

        win = prior.depth_window_um
        if win is not None and self.ex_pia_z_um is None:
            raise ValueError("Prior.depth_window_um needs ex_pia_z_um")
        self._prior = prior
        sign, vx, P = prior.depth_sign, self.vx, np.array(self.pool)
        grids = dict(
            rot_deg=prior.rotations(self.rot_step),
            scale=prior.lateral_scales(self.scale_ratio),
            f=prior.axial_factors(self.f_step),
        )
        n = (
            len(prior.mirrors())
            * len(prior.tilts)
            * len(grids["scale"])
            * len(grids["f"])
            * len(grids["rot_deg"])
        )
        log.info(
            "cellfft: %d poses (mirror %d x tilt %d x scale %d x f %d x rot "
            "%d)",
            n,
            len(prior.mirrors()),
            len(prior.tilts),
            len(grids["scale"]),
            len(grids["f"]),
            len(grids["rot_deg"]),
        )
        t0 = time.perf_counter()
        pad = self._pad(prior)
        ex = self._ex_volumes(pad)
        zwin = (
            None
            if win is None
            else np.sort(self.ex_pia_z_um + sign * np.asarray(win, float))
        )  # ex z of slice 0
        cands: list = []
        rot_best: dict = {}
        i, every = (
            0,
            max(1, n // 20),
            # progress: ~20 log lines per search (pose count, elapsed, ETA,
            # best so
            # far)
        )
        for mirror in prior.mirrors():
            for tilt in prior.tilts:
                for scale in grids["scale"]:
                    for f in grids["f"]:
                        for rot in grids["rot_deg"]:
                            Lm, lo, k = self._pose(
                                mirror, rot, scale, f, tilt, sign
                            )
                            tot = self._map(k, ex)
                            if zwin is not None:  # br_search ZPRIOR
                                zl, zh = [
                                    int(
                                        np.floor(
                                            (
                                                (zz + lo[0]) / vx
                                                + pad[0]
                                                - P[0] // 2
                                            )
                                            / P[0]
                                        )
                                        + d
                                    )
                                    for zz, d in zip(zwin, (1, 0))
                                ]
                                tot[: max(zl, 0)] = -cp.inf
                                tot[max(zh + 1, 0) :] = -cp.inf
                            for v, t in top_peaks(tot, self.peaks_per_pose):
                                tc = np.array(t) * P + P // 2
                                cen = (
                                    -lo + (tc - pad) * vx
                                )  # ex um of the FOV centre at slice 0
                                key = (
                                    mirror,
                                    float(scale),
                                    float(f),
                                    tuple(map(float, tilt)),
                                )
                                rot_best.setdefault(key, {}).setdefault(
                                    float(rot), v
                                )  # peaks come best first
                                A0 = pose_to_affine(
                                    mirror=mirror,
                                    rot_deg=rot,
                                    scale=scale,
                                    f=f,
                                    depth_sign=sign,
                                    centre_iv_um=self.iv_grid.centre_um,
                                    centre_ex_um=cen,
                                    tilt=tilt,
                                )
                                cands.append(
                                    Hit(
                                        A0,
                                        v,
                                        self.name,
                                        params=dict(
                                            mirror=bool(mirror),
                                            rot_deg=float(rot),
                                            scale=float(scale),
                                            f=float(f),
                                            tilt=tuple(map(float, tilt)),
                                            centre_ex_um=cen[1:],
                                            peak_voxel=tc,
                                        ),
                                    )
                                )
                            del tot
                            i += 1
                            if i % every == 0 or i == n:
                                dt = time.perf_counter() - t0
                                b = (
                                    max(cands, key=lambda h: h.score)
                                    if cands
                                    else None
                                )
                                log.info(
                                    "cellfft: %d/%d poses, %.0f s elapsed, "
                                    "ETA %.0f s%s",
                                    i,
                                    n,
                                    dt,
                                    dt / i * (n - i),
                                    f"; best so far {b.score:.3g} mirror "
                                    f"{b.params['mirror']} rot "
                                    f"{b.params['rot_deg']:.1f} "
                                    f"scale {b.params['scale']:.3f} f "
                                    f"{b.params['f']:.2f} centre ex um "
                                    f"{np.round(b.params['centre_ex_um'], 0)}"
                                    if b
                                    else "",
                                )
        # per-combo robust z of the best rotation vs that combo's rotation
        # maxima (br_search cz); stored, not ranked on
        cz = {}
        for key, r in rot_best.items():
            v = np.array(list(r.values()))
            cz[key] = (v.max() - np.median(v)) / (
                1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9
            )
        if self.per_combo:  # br_search PER: dedupe only within a combination
            groups: dict = {}
            for h in cands:
                groups.setdefault(combo_key(h), []).append(h)
            kept = rank_per_combo(
                [h for g in groups.values() for h in dedupe(g)], self.per_combo
            )
        else:
            kept = dedupe(cands)
        kept = kept[:top_k]
        for rank, h in enumerate(kept):
            p = h.params
            Lm, lo, k = self._pose(
                p["mirror"], p["rot_deg"], p["scale"], p["f"], p["tilt"], sign
            )
            X, Y = (
                [],
                [],
                # per piece best translation near the peak -> landmark at the
                # piece
                # centroid
            )
            for m in self.pieces:
                z = self._piece_z(k, m, ex)
                sl = tuple(
                    slice(max(0, a - w), a + w + 1)
                    for a, w in zip(p["peak_voxel"], self.lm_window)
                )
                j = np.array(
                    np.unravel_index(int(cp.argmax(z[sl])), z[sl].shape)
                ) + [s.start for s in sl]
                X.append(self.iv[m].mean(0))
                Y.append(Lm @ self.S[m].mean(0) - lo + (j - pad) * vx)
                del z
            h.affine, _ = fit_affine(X, Y, base=h.affine)
            h.rank = rank
            z0 = float(h.affine[0] @ np.r_[self.iv_grid.centre_um, 1])
            edge = edge_flags({a: p[a] for a in grids}, grids, prior)
            if zwin is not None and np.abs(zwin - z0).min() <= P[0] * vx:
                edge.append("depth")
            p.update(
                edge=edge,
                combo_z=float(cz[combo_key(h)]),
                z_slice0_ex=z0,
                landmarks_iv=np.array(X),
                landmarks_ex=np.array(Y),
            )
        log.info(
            "cellfft: %d hits in %.0f s%s",
            len(kept),
            time.perf_counter() - t0,
            f"; best {kept[0].summary()}" if kept else "",
        )
        return kept
