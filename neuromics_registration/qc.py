"""QC figures and the run report. Figures: matplotlib Figure objects without
pyplot (the caller's backend is never switched), 200 dpi by default, um axes.
Overlay convention: ex is resampled into the in-vivo frame through the affine
(in-vivo um -> ex um)."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import (
    Figure,  # no pyplot: never touches the caller's backend or open figures
)
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import detect, preprocess
from .io import Grid, Volume
from .transform import apply, pose_distance

DPI, FS = 200, 14


def _step(grid: Grid, max_px) -> int:
    return max(1, int(np.ceil(max(grid.shape[1:]) / max_px)))


def resample_ex_to_iv(
    ex: Volume, A, iv_grid: Grid, *, max_px=512
) -> np.ndarray:
    """ex sampled on the in-vivo grid (lateral stride so ny, nx <= max_px)
    through A; linear, 0 outside.
    Returns (nz, ny', nx') float32. Lateral stride s: in-vivo voxel (j, k) sits
    at (j*s*vy, k*s*vx) um."""
    s = _step(iv_grid, max_px)
    nz, ny, nx = iv_grid.shape
    vz, vy, vx = iv_grid.voxel_um
    yy, xx = np.meshgrid(
        np.arange(0, ny, s) * vy, np.arange(0, nx, s) * vx, indexing="ij"
    )
    ex_data, ex_vox = (
        np.asarray(ex.data, np.float32),
        np.asarray(ex.voxel_um, float),
    )
    out = np.empty((nz, *yy.shape), np.float32)
    for i in range(nz):
        P = np.stack([np.full(yy.size, i * vz), yy.ravel(), xx.ravel()], 1)
        idx = apply(A, P) / ex_vox
        out[i] = ndi.map_coordinates(
            ex_data, idx.T, order=1, mode="constant", cval=0.0
        ).reshape(yy.shape)
    return out


def _norm(a):
    lo, hi = np.percentile(a, (1, 99.5))
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def _save(fig, path, dpi=DPI) -> Path:
    path = Path(path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def detections_figure(vol, pts_um, path, *, z_um=None, slab_um=15.0) -> Path:
    """MIP of the slab [z_um, z_um + slab_um) (um; default the volume's middle)
    with detected points (N,3 um) circled."""
    vz, vy, vx = vol.voxel_um
    nz, ny, nx = vol.data.shape
    z0 = nz * vz / 2 - slab_um / 2 if z_um is None else z_um
    k0, k1 = int(z0 / vz), max(int(z0 / vz) + 1, int((z0 + slab_um) / vz))
    img = _norm(np.asarray(vol.data[k0:k1], np.float32).max(0))
    pts = np.asarray(pts_um, float).reshape(-1, 3)
    pts = pts[(pts[:, 0] >= z0) & (pts[:, 0] < z0 + slab_um)]
    fig = Figure(figsize=(8, 8))
    ax = fig.subplots()
    ax.imshow(img, cmap="gray", extent=(0, nx * vx, ny * vy, 0))
    ax.scatter(
        pts[:, 2],
        pts[:, 1],
        s=120,
        facecolors="none",
        edgecolors="red",
        linewidths=1,
    )
    ax.set_xlabel("x (um)", fontsize=FS)
    ax.set_ylabel("y (um)", fontsize=FS)
    ax.set_title(
        f"{vol.name} z {z0:.0f}-{z0 + slab_um:.0f} um, {len(pts)} cells",
        fontsize=FS,
    )
    ax.tick_params(labelsize=FS)
    return _save(fig, path)


def overlay_figure(
    iv: Volume, ex: Volume, A, path, *, n_bands=3, title="", dpi=DPI
) -> Path:
    """Rows = n_bands equal depth bands (MIP each) + a full MIP; columns =
    in-vivo | ex at A | merge (in-vivo green, ex magenta)."""
    s = _step(iv.grid, 512)
    a = np.asarray(iv.data[:, ::s, ::s], np.float32)
    b = resample_ex_to_iv(ex, A, iv.grid, max_px=512)
    nz = a.shape[0]
    edges = np.linspace(0, nz, n_bands + 1).astype(int)
    rows = [
        (
            f"z {edges[i] * iv.voxel_um[0]:.0f}-"
            f"{edges[i + 1] * iv.voxel_um[0]:.0f} um",
            edges[i],
            max(edges[i + 1], edges[i] + 1),
        )
        for i in range(n_bands)
    ] + [("all", 0, nz)]
    ext = (
        0,
        a.shape[2] * s * iv.voxel_um[2],
        a.shape[1] * s * iv.voxel_um[1],
        0,
    )
    fig = Figure(figsize=(15, 5 * len(rows)))
    axs = fig.subplots(len(rows), 3, squeeze=False)
    for r, (lab, k0, k1) in enumerate(rows):
        pa, pb = _norm(a[k0:k1].max(0)), _norm(b[k0:k1].max(0))
        merge = np.stack([pb, pa, pb], -1)
        for c, (im, name) in enumerate(
            (
                (pa, "in-vivo"),
                (pb, "ex"),
                (merge, "merge (iv green / ex magenta)"),
            )
        ):
            ax = axs[r, c]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, extent=ext)
            ax.set_title(f"{name}\n{lab}", fontsize=FS)
            ax.tick_params(labelsize=FS)
            ax.set_xlabel("x (um)", fontsize=FS)
            if c == 0:
                ax.set_ylabel("y (um)", fontsize=FS)
    if title:
        fig.suptitle(title, fontsize=FS + 2, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, path, dpi)


def null_strip_figure(verdict, path, *, dpi=DPI) -> Path:
    """Refined hit score (line) vs near / far null scores. Filled = valid,
    hollow = off tissue (tissue_fraction < 0.5),
    x = reconverged (not valid but on tissue)."""
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    seen = set()
    for g, x in (("near", 0), ("far", 1)):
        for n in (n for n in verdict.nulls if n.group == g):
            xs = x + rng.uniform(-0.15, 0.15)
            if n.valid:
                kind, kw = "valid", dict(marker="o", c="C0")
            elif n.tissue_fraction >= 0.5:
                kind, kw = "reconverged", dict(marker="x", c="C3")
            else:
                kind, kw = (
                    "off tissue",
                    dict(marker="o", facecolors="none", edgecolors="C7"),
                )
            ax.scatter(
                xs, n.score, s=60, label=None if kind in seen else kind, **kw
            )
            seen.add(kind)
    ax.axhline(
        verdict.refined_score,
        color="k",
        ls="--",
        label=f"hit {verdict.refined_score:.3g}",
    )
    ax.set_xticks([0, 1], ["near", "far"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("refined score", fontsize=FS)
    ax.tick_params(labelsize=FS)
    ax.set_title(
        f"{verdict.hit.proposer} #{verdict.hit.rank}: {verdict.status}",
        fontsize=FS,
    )
    ax.legend(fontsize=FS - 2)
    return _save(fig, path, dpi)


def _mutual_nn(P, E, radius_um, w, index=False):
    """bool (len(P),): P[i] and its nearest E are each other's nearest
    neighbour within radius_um, distances on (z, y, x) * w.
    index=True: (ok, j), j[i] the matched E index (meaningful where ok)."""
    if len(P) == 0 or len(E) == 0:
        ok = np.zeros(len(P), bool)
        return (ok, np.full(len(P), -1)) if index else ok
    d, j = cKDTree(E * w).query(P * w, distance_upper_bound=radius_um)
    ok = np.isfinite(d)
    i = np.flatnonzero(ok)
    ok[i[cKDTree(P * w).query(E[j[i]] * w)[1] != i]] = False
    return (ok, j) if index else ok


def plane_cells(img, voxel_yx_um, *, soma_um=8.0) -> np.ndarray:
    """Cells detected on one 2D in-vivo plane image (detect.cells on a 1-slice
    volume): (N, 2) um (y, x)."""
    v = preprocess.positive(
        Volume(np.asarray(img, np.float32)[None], (1.0, *voxel_yx_um))
    )
    return detect.cells(v, soma_um=soma_um, exclude_border=(0, 6, 6))[0][:, 1:]


def timecourse_match(
    planes,
    A,
    ex_cells,
    *,
    voxel_yx_um,
    soma_um=8.0,
    radius_um=5.0,
    z_weight=0.5,
) -> list[dict]:
    """% of the cells recorded in each time-course plane that land on an ex
    cell at affine A (in-vivo um -> ex um).
    planes: (name, 2D mean image of the time course, z_um) with z_um the
    plane's depth in A's in-vivo frame (depth below slice 0 of the
    oriented stack). Cells: plane_cells on the mean image (single frames are
    too noisy), placed at z_um. Matched = mutual nearest neighbour with an
    ex cell (N,3 um) within radius_um, distances in ex um with z scaled by
    z_weight (the in-vivo axial resolution is
    poor; Module 2 scripts/30). chance = the same matching with the plane's
    cells rotated 90 deg about the FOV centre.
    Returns one row per plane plus "all" (pooled): plane, z_um, n_cells,
    n_matched, matched, chance (fractions, nan
    when no cells); plane rows also carry yx_um (N,2) and ok (N,) for
    figures."""
    E, w = (
        np.asarray(ex_cells, float).reshape(-1, 3),
        np.array([z_weight, 1.0, 1.0]),
    )
    rows = []
    for name, img, z in planes:
        yx = plane_cells(img, voxel_yx_um, soma_um=soma_um)
        c = (np.array(np.shape(img)[-2:]) - 1) / 2 * np.asarray(voxel_yx_um)
        rot = np.c_[yx[:, 1] - c[1], c[0] - yx[:, 0]] + c
        ok = _mutual_nn(
            apply(A, np.c_[np.full(len(yx), z), yx]), E, radius_um, w
        )
        okc = _mutual_nn(
            apply(A, np.c_[np.full(len(yx), z), rot]), E, radius_um, w
        )
        rows.append(
            dict(
                plane=name,
                z_um=float(z),
                n_cells=len(yx),
                n_matched=int(ok.sum()),
                matched=float(ok.mean()) if len(yx) else np.nan,
                chance=float(okc.mean()) if len(yx) else np.nan,
                n_chance=int(okc.sum()),
                yx_um=yx,
                ok=ok,
            )
        )
    n = sum(r["n_cells"] for r in rows)
    rows.append(
        dict(
            plane="all",
            z_um=np.nan,
            n_cells=n,
            n_matched=sum(r["n_matched"] for r in rows),
            matched=sum(r["n_matched"] for r in rows) / n if n else np.nan,
            chance=sum(r["n_chance"] for r in rows) / n if n else np.nan,
            n_chance=sum(r["n_chance"] for r in rows),
        )
    )
    return rows


def timecourse_figure(
    rows, planes, voxel_yx_um, path, *, title="", max_px=512, dpi=DPI
) -> Path:
    """One panel per time-course plane: the plane image (lateral stride so it
    is <= max_px) with its cells, matched
    green, unmatched red (rows from timecourse_match, same order as planes)."""
    n = len(planes)
    nc = min(n, 3)
    fig = Figure(figsize=(6 * nc, 6.4 * -(-n // nc)))
    axs = np.atleast_1d(fig.subplots(-(-n // nc), nc, squeeze=False)).ravel()
    vy, vx = voxel_yx_um
    for ax, r, (name, img, _) in zip(axs, rows, planes):
        s = max(1, int(np.ceil(max(np.shape(img)) / max_px)))
        a = np.asarray(img, np.float32)[::s, ::s]
        ax.imshow(
            _norm(a),
            cmap="gray",
            extent=(0, a.shape[1] * s * vx, a.shape[0] * s * vy, 0),
        )
        for m, col in ((r["ok"], "lime"), (~r["ok"], "red")):
            ax.scatter(
                r["yx_um"][m, 1],
                r["yx_um"][m, 0],
                s=60,
                facecolors="none",
                edgecolors=col,
                linewidths=1,
            )
        ax.set_title(
            f"{name} z {r['z_um']:.0f} um: {r['n_matched']}/{r['n_cells']} "
            f"matched ({_f(r['matched'], '.0%')}), "
            f"chance {_f(r['chance'], '.0%')}",
            fontsize=FS - 2,
        )
        ax.set_xlabel("x (um)", fontsize=FS)
        ax.tick_params(labelsize=FS - 2)
    for ax in axs[n:]:
        ax.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=FS + 2)
    fig.tight_layout()
    return _save(fig, path, dpi)


def _timecourse_lines(rows):
    L = [
        "| plane | z um | cells | matched | % matched | chance |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['plane']} | {_f(r['z_um'], '.0f')} | {r['n_cells']} | "
            f"{r['n_matched']} | {_f(r['matched'], '.1%')} "
            f"| {_f(r['chance'], '.1%')} |"
        )
    return L


def _group_stats(v, g):
    ns = [n for n in v.nulls if n.group == g]
    sc = [n.score for n in ns if n.valid]
    return dict(
        count=len(ns),
        valid=len(sc),
        max=max(sc) if sc else None,
        median=float(np.median(sc)) if sc else None,
        raw_max=max((n.score for n in ns), default=None),
    )


def _f(x, fmt=".3g"):
    return (
        "-"
        if x is None or (isinstance(x, float) and np.isnan(x))
        else format(x, fmt)
    )


def _hit_dict(h):
    return dict(
        affine=np.asarray(h.affine).tolist(),
        score=float(h.score),
        proposer=h.proposer,
        rank=h.rank,
        params=h.params,
    )


def sort_verdicts(verdicts):
    """Passed first, then the rest, each by refined score (best first)."""
    return sorted(
        verdicts, key=lambda v: (v.status != "pass", -v.refined_score)
    )


def pose_groups(verdicts, grid: Grid, tol_um=30.0):
    """Group verdicts whose refined poses lie within tol_um (median
    pose_distance over the in-vivo grid) of a group's
    best member. Returns groups best first, each best first. Two passing groups
    = passes at different places: they
    cannot all be right. One group with several passes = the same place; keep
    its best (highest score) refinement."""
    groups: list = []
    for v in sorted(verdicts, key=lambda v: -v.refined_score):
        g = next(
            (
                g
                for g in groups
                if pose_distance(g[0].refined_affine, v.refined_affine, grid)[
                    0
                ]
                <= tol_um
            ),
            None,
        )
        (g.append(v) if g is not None else groups.append([v]))
    return groups


def report(
    verdicts,
    iv,
    ex,
    out_dir,
    *,
    prior,
    hits_by_proposer,
    n_overlays=3,
    dpi=DPI,
    same_place_um=30.0,
    timecourse=None,
    ex_cells=None,
    timecourse_kw=None,
) -> Path:
    """Write SUMMARY.md, run.json and numbered PNGs
    (``01_overlay_<proposer>_<rank>.png``, ``02_nulls_...``) into out_dir.
    Verdicts are ordered passed first, then the rest, each by refined score.
    Figures for up to n_overlays passing
    verdicts (the best verdict when none passes), at dpi. Passing poses are
    grouped by place (pose_groups, same_place_um).
    timecourse: (name, 2D image, z_um) planes recorded as time courses, z_um in
    the oriented in-vivo frame; with
    ex_cells (N,3 um) each figured verdict gets the time-course match table
    (timecourse_match, keywords timecourse_kw;
    lateral voxel = iv's) and ``03_timecourse_<tag>.png``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vs = sort_verdicts(verdicts)
    passed = [v for v in vs if v.status == "pass"]
    figs, tc = [], {}
    for v in passed[:n_overlays] or vs[:1]:
        tag = f"{v.hit.proposer}_{v.hit.rank}"
        o = overlay_figure(
            iv,
            ex,
            v.refined_affine,
            out / f"01_overlay_{tag}.png",
            title=f"{tag} {v.status} refined score {v.refined_score:.3g}",
            dpi=dpi,
        )
        n = null_strip_figure(v, out / f"02_nulls_{tag}.png", dpi=dpi)
        figs.append((tag, o.name, n.name))
        if timecourse:
            if ex_cells is None:
                raise ValueError("timecourse needs ex_cells")
            if any(
                np.shape(img)[-2:] != iv.grid.shape[1:]
                for _, img, _ in timecourse
            ):
                raise ValueError(
                    "time-course planes must have the in-vivo stack's lateral "
                    f"shape {iv.grid.shape[1:]}"
                )
            rows = timecourse_match(
                timecourse,
                v.refined_affine,
                ex_cells,
                voxel_yx_um=iv.voxel_um[1:],
                **(timecourse_kw or {}),
            )
            f = timecourse_figure(
                rows,
                timecourse,
                iv.voxel_um[1:],
                out / f"03_timecourse_{tag}.png",
                title=f"{tag} {v.status}: time-course planes",
                dpi=dpi,
            )
            tc[tag] = (rows, f.name)

    L = ["# Registration run", "", "## Prior", ""]
    L += [f"- {k}: {val}" for k, val in vars(prior).items() if k != "notes"]
    L += [
        f"- notes: {prior.notes}",
        "",
        "## Proposer top-K (scores are proposer-internal, never compared "
        "across proposers)",
        "",
    ]
    for name, hits in hits_by_proposer.items():
        L += [
            f"### {name}",
            "",
            "| rank | score | mirror | rot_deg | scale | f | centre_ex_um | "
            "edge |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for h in hits:
            p = h.params
            edge = ", ".join(p.get("edge", [])) or "-"
            L.append(
                f"| {h.rank} | {h.score:.4g} | {p.get('mirror')} | "
                f"{_f(p.get('rot_deg'), '.1f')} | {_f(p.get('scale'), '.3f')} "
                f"| {_f(p.get('f'), '.3f')} | "
                f"{np.round(p.get('centre_ex_um', []), 0).tolist()} | {edge} |"
            )
        L.append("")
    L += [
        "## Verdicts (passed first, then by refined score)",
        "",
        "| proposer | rank | status | refined score | margin | near "
        "n/valid/max/median/raw max | far n/valid/max/median/raw max | notes "
        "|",
        "|---|---|---|---|---|---|---|---|",
    ]
    stats = {}
    for v in vs:
        st = {g: _group_stats(v, g) for g in ("near", "far")}
        stats[id(v)] = st

        def cell(s):
            return (
                f"{s['count']}/{s['valid']}/{_f(s['max'])}/"
                f"{_f(s['median'])}/{_f(s['raw_max'])}"
            )

        L.append(
            f"| {v.hit.proposer} | {v.hit.rank} | {v.status} | "
            f"{v.refined_score:.4g} | {v.margin:.2f}x | {cell(st['near'])} | "
            f"{cell(st['far'])} "
            f"| {'; '.join(v.notes) or '-'} |"
        )
    groups = pose_groups(passed, iv.grid, same_place_um)
    if tc:
        L += [
            "",
            "## Time-course planes (cells detected on each plane, % with a "
            "mutual-NN ex cell at the pose)",
            "",
        ]
        for tag, (rows, _) in tc.items():
            L += [f"### {tag}", ""] + _timecourse_lines(rows) + [""]
    L += [
        "",
        f"## Passing poses by place (within {same_place_um:g} um median)",
        "",
    ]
    if len(groups) > 1:
        L += [
            f"**Passes at {len(groups)} different places: they cannot all be "
            "right.** Trust the best margin only after "
            "checking its overlay.",
            "",
        ]

    def _member(j, v, g):
        s = (
            f"{v.hit.proposer} #{v.hit.rank} z {v.refined_score:.3g} "
            f"margin {v.margin:.2f}x"
        )
        if j:
            d = pose_distance(g[0].refined_affine, v.refined_affine, iv.grid)
            s += f" ({d[0]:.1f} um from the best)"
        return s

    for i, g in enumerate(groups):
        L.append(
            f"- place {i}: "
            + "; ".join(_member(j, v, g) for j, v in enumerate(g))
        )
    if not groups:
        L.append("- no pass")
    L += ["", "## Figures", ""]
    for tag, o_name, n_name in figs:
        L += (
            [f"### {tag}", f"![overlay]({o_name})", f"![nulls]({n_name})"]
            + ([f"![timecourse]({tc[tag][1]})"] if tag in tc else [])
            + [""]
        )
    (out / "SUMMARY.md").write_text("\n".join(L))

    run = dict(
        prior={k: val for k, val in vars(prior).items()},
        hits_by_proposer={
            k: [_hit_dict(h) for h in hs] for k, hs in hits_by_proposer.items()
        },
        verdicts=[
            dict(
                hit=_hit_dict(v.hit),
                refined_affine=np.asarray(v.refined_affine).tolist(),
                refined_score=float(v.refined_score),
                margin=float(v.margin),
                status=v.status,
                notes=v.notes,
                null_stats=stats[id(v)],
                nulls=[
                    dict(
                        group=n.group,
                        seed_affine=np.asarray(n.seed_affine).tolist(),
                        refined_affine=np.asarray(n.refined_affine).tolist(),
                        score=float(n.score),
                        end_lat_um=float(n.end_lat_um),
                        end_z_um=float(n.end_z_um),
                        tissue_fraction=float(n.tissue_fraction),
                        valid=bool(n.valid),
                    )
                    for n in v.nulls
                ],
            )
            for v in vs
        ],
        timecourse={
            tag: [
                {k: val for k, val in r.items() if k not in ("yx_um", "ok")}
                for r in rows
            ]
            for tag, (rows, _) in tc.items()
        },
    )
    (out / "run.json").write_text(
        json.dumps(
            run,
            indent=1,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    )
    return out / "SUMMARY.md"
