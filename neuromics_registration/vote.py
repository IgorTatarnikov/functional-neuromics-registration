"""Shared vote step (spec 4.3): per-piece score maps -> tolerance filter ->
combine -> peaks -> dedupe.
Maps are cupy arrays in and out."""

from typing import Literal

import numpy as np


def pool_max(z, block=(2, 3, 3), footprint=3):
    """Max-pool z by `block` voxels (edge remainder cropped), then a
    `footprint`-cell max filter (br_search.search.pool)."""
    import cupyx.scipy.ndimage as cnd

    n = [s // p * p for s, p in zip(z.shape, block)]
    z = z[: n[0], : n[1], : n[2]]
    return cnd.maximum_filter(
        z.reshape(
            n[0] // block[0],
            block[0],
            n[1] // block[1],
            block[1],
            n[2] // block[2],
            block[2],
        ).max((1, 3, 5)),
        footprint,
    )


def zscore_maxfilter(m, valid, size_px):
    """z-score m over the `valid` mask (0 outside), then a max filter of
    `size_px` px (101_br_ncc.pose per patch)."""
    import cupy as cp
    import cupyx.scipy.ndimage as cnd

    mu, sd = float(m[valid].mean()), float(m[valid].std()) + 1e-6
    return cnd.maximum_filter(cp.where(valid, (m - mu) / sd, 0), size=size_px)


def combine(maps, how: Literal["sum", "mean"]):
    """Sum (CellFFT) or mean (PatchNCC) of equally shaped maps."""
    if how not in ("sum", "mean"):
        raise ValueError(f"how must be 'sum' or 'mean', got {how!r}")
    tot = sum(maps[1:], maps[0].copy())
    return tot / len(maps) if how == "mean" else tot


def top_peaks(score, n=3, suppress=(2, 3, 3)):
    """Up to n (value, index) peaks; each pick blanks +-suppress cells around
    it. Stops at non-finite values.
    score is not modified."""
    import cupy as cp

    s = score.copy()
    out = []
    for _ in range(n):
        i = int(cp.argmax(s))
        v = float(s.ravel()[i])
        if not np.isfinite(v):
            break
        t = tuple(int(a) for a in np.unravel_index(i, s.shape))
        out.append((v, t))
        s[
            tuple(slice(max(0, a - r), a + r + 1) for a, r in zip(t, suppress))
        ] = -cp.inf
    return out


def dedupe(hits, *, min_dist_um=60.0, min_rot_deg=15.0):
    """Walk hits by descending score; keep a hit when, against every kept one,
    its centre_ex_um (y, x) is
    > min_dist_um away, its rot_deg differs by > min_rot_deg (deg, circular),
    or its mirror differs."""
    kept = []
    cen, rot, mir = (
        np.empty((len(hits), 2)),
        np.empty(len(hits)),
        np.empty(len(hits), bool),
    )
    for h in sorted(hits, key=lambda h: -h.score):
        p, n = h.params, len(kept)
        d = np.hypot(*(cen[:n] - p["centre_ex_um"]).T)
        dr = np.abs((rot[:n] - p["rot_deg"] + 180) % 360 - 180)
        if (
            (d <= min_dist_um) & (dr <= min_rot_deg) & (mir[:n] == p["mirror"])
        ).any():
            continue
        cen[n], rot[n], mir[n] = p["centre_ex_um"], p["rot_deg"], p["mirror"]
        kept.append(h)
    return kept


def combo_key(h):
    """(mirror, scale, f, tilt) of a hit; tilt is None when the proposer has no
    tilt grid."""
    p = h.params
    return (
        p["mirror"],
        p["scale"],
        p["f"],
        tuple(p["tilt"]) if p.get("tilt") is not None else None,
    )


def rank_per_combo(hits, per: int):
    """Keep the top `per` hits (by score) of each (mirror, scale, f[, tilt])
    combination, in descending score order."""
    n: dict = {}
    out: list = []
    for h in sorted(hits, key=lambda h: -h.score):
        k = combo_key(h)
        if n.get(k, 0) < per:
            n[k] = n.get(k, 0) + 1
            out.append(h)
    return out
