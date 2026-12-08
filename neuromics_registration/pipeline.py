"""nr.register: the documented chain (orient, masks, cells, proposers,
verifier, report) in one call. Every stage stays
public in its module for a custom chain; this file is only the wiring and the
frame facts taken from the Prior."""

import hashlib
import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from . import detect, io, preprocess, qc
from .io import Grid
from .prior import Prior
from .propose import CellFFT, PatchNCC
from .propose.base import Hit
from .validate import BandRefiner, DescentVerifier
from .validate.base import NullResult, Verdict

log = logging.getLogger(__name__)
PROPOSERS = ("cellfft", "patchncc")


@dataclass(repr=False, eq=False)
class TimecoursePlane:
    """One in-vivo plane recorded as a time course. slice_index: the plane in
    the in-vivo stack as acquired. z_um: its
    depth in the oriented in-vivo frame (the affine's input z). image: the
    time-course mean image (ny, nx), as given.
    cells_yx_um: (N, 2) um cells detected on image (qc.plane_cells) when the
    run was made, frozen: a cell's id is its
    row index, so reviews keyed on it stay valid when the detector changes."""

    name: str
    slice_index: int
    z_um: float
    image: np.ndarray
    cells_yx_um: np.ndarray


@dataclass(repr=False)
class Run:
    """hits: proposer name -> its top-K Hits. verdicts: passed first, best
    first (qc.sort_verdicts). iv_cells / ex_cells:
    (N, 3) um detections (in-vivo oriented, slice 0 at the pia). timings: stage
    -> s. summary_path: the report's SUMMARY.md.
    prior: the Prior used. iv_grid: the oriented in-vivo grid. ex_grid: the ex
    grid the affines map into (a review must
    pass an ex volume on this grid). soma_um: detection soma diameter.
    timecourse: the time-course planes (TimecoursePlane).
    Saved with save_run, reopened with load_run."""

    hits: dict
    verdicts: list
    iv_cells: np.ndarray
    ex_cells: np.ndarray
    timings: dict
    summary_path: Path
    prior: Prior | None = None
    iv_grid: Grid | None = None
    ex_grid: Grid | None = None
    soma_um: float | None = None
    timecourse: list = field(default_factory=list)

    def __repr__(self):
        n = sum(v.status == "pass" for v in self.verdicts)
        best = f"; best {self.verdicts[0].summary()}" if self.verdicts else ""
        return f"Run({len(self.verdicts)} verdicts, {n} pass{best})"


def _hit_meta(h):
    return dict(
        score=float(h.score),
        proposer=h.proposer,
        rank=int(h.rank),
        params=h.params,
    )


def _grid_meta(g):
    return (
        None
        if g is None
        else dict(shape=list(g.shape), voxel_um=list(g.voxel_um))
    )


def _grid(d):
    return (
        None
        if d is None
        else Grid(
            tuple(int(x) for x in d["shape"]),
            tuple(float(x) for x in d["voxel_um"]),
        )
    )


def _tuples(x):
    return tuple(_tuples(y) for y in x) if isinstance(x, list) else x


def save_run(run: Run, out_dir) -> Path:
    """Write run to out_dir as run_export.json (scalars, prior, grids) +
    run_export.npz (arrays, no pickle); returns the
    json path. Image volumes are not saved: pass them again when reviewing
    (load_run)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arr = dict(
        iv_cells=np.asarray(run.iv_cells, float).reshape(-1, 3),
        ex_cells=np.asarray(run.ex_cells, float).reshape(-1, 3),
    )
    hits = {}
    for name, hs in run.hits.items():
        hits[name] = [_hit_meta(h) for h in hs]
        for i, h in enumerate(hs):
            arr[f"hit_{name}_{i}"] = np.asarray(h.affine, float)
    verdicts = []
    for i, v in enumerate(run.verdicts):
        arr[f"verdict{i}_hit"] = np.asarray(v.hit.affine, float)
        arr[f"verdict{i}_refined"] = np.asarray(v.refined_affine, float)
        nulls = []
        for j, n in enumerate(v.nulls):
            arr[f"verdict{i}_null{j}_seed"] = np.asarray(n.seed_affine, float)
            arr[f"verdict{i}_null{j}_refined"] = np.asarray(
                n.refined_affine, float
            )
            nulls.append(
                dict(
                    group=n.group,
                    score=float(n.score),
                    end_lat_um=float(n.end_lat_um),
                    end_z_um=float(n.end_z_um),
                    tissue_fraction=float(n.tissue_fraction),
                    valid=bool(n.valid),
                )
            )
        verdicts.append(
            dict(
                hit=_hit_meta(v.hit),
                refined_score=float(v.refined_score),
                status=v.status,
                notes=list(v.notes),
                nulls=nulls,
            )
        )
    planes = []
    for i, p in enumerate(run.timecourse):
        arr[f"tc{i}_image"] = np.asarray(p.image)
        arr[f"tc{i}_cells"] = np.asarray(p.cells_yx_um, float).reshape(-1, 2)
        planes.append(
            dict(
                name=p.name, slice_index=int(p.slice_index), z_um=float(p.z_um)
            )
        )
    meta = dict(
        hits=hits,
        verdicts=verdicts,
        timings=run.timings,
        timecourse=planes,
        summary_path=os.path.relpath(run.summary_path, out),
        soma_um=run.soma_um,
        prior=None if run.prior is None else vars(run.prior),
        iv_grid=_grid_meta(run.iv_grid),
        ex_grid=_grid_meta(run.ex_grid),
    )
    np.savez(out / "run_export.npz", allow_pickle=False, **arr)
    path = out / "run_export.json"
    path.write_text(
        json.dumps(
            meta,
            indent=1,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    )
    return path


def load_run(out_dir) -> Run:
    """The Run save_run wrote to out_dir. Hit params come back json-native
    (arrays as lists)."""
    out = Path(out_dir)
    m = json.loads((out / "run_export.json").read_text())
    with np.load(out / "run_export.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}

    def hit(d, A):
        return Hit(
            affine=A,
            score=d["score"],
            proposer=d["proposer"],
            rank=d["rank"],
            params=d["params"],
        )

    hits = {
        name: [hit(d, a[f"hit_{name}_{i}"]) for i, d in enumerate(hs)]
        for name, hs in m["hits"].items()
    }
    verdicts = [
        Verdict(
            hit(d["hit"], a[f"verdict{i}_hit"]),
            a[f"verdict{i}_refined"],
            d["refined_score"],
            d["status"],
            [
                NullResult(
                    n["group"],
                    a[f"verdict{i}_null{j}_seed"],
                    a[f"verdict{i}_null{j}_refined"],
                    n["score"],
                    n["end_lat_um"],
                    n["end_z_um"],
                    n["tissue_fraction"],
                    n["valid"],
                )
                for j, n in enumerate(d["nulls"])
            ],
            d["notes"],
        )
        for i, d in enumerate(m["verdicts"])
    ]
    planes = [
        TimecoursePlane(
            p["name"],
            p["slice_index"],
            p["z_um"],
            a[f"tc{i}_image"],
            a[f"tc{i}_cells"],
        )
        for i, p in enumerate(m["timecourse"])
    ]
    prior = (
        None
        if m["prior"] is None
        else Prior(
            **{f.name: _tuples(m["prior"][f.name]) for f in fields(Prior)}
        )
    )
    return Run(
        hits,
        verdicts,
        a["iv_cells"],
        a["ex_cells"],
        m["timings"],
        out / m["summary_path"],
        prior=prior,
        iv_grid=_grid(m["iv_grid"]),
        ex_grid=_grid(m["ex_grid"]),
        soma_um=m["soma_um"],
        timecourse=planes,
    )


def register(
    iv,
    ex,
    ex_background,
    prior,
    out_dir,
    *,
    proposers=PROPOSERS,
    top_k=5,
    soma_um=8.0,
    cellfft_kw=None,
    patchncc_kw=None,
    planes_kw=None,
    bands_kw=None,
    verifier_kw=None,
    report_kw=None,
    cache_dir=None,
    tissue_mask=True,
    timecourse=None,
    band_refine=None,
) -> Run:
    """In-vivo Volume iv (as acquired: oriented here from prior.iv_pia_side) ->
    ex Volume ex. ex_background: the
    Volume the ex tissue mask is made from (e.g. DAPI / autofluorescence); None
    = ex itself. prior: frame facts and
    search ranges (Prior). out_dir: the report (qc.report). proposers: any of
    "cellfft", "patchncc"; top_k hits each.
    soma_um: detect.cells soma diameter, both sides. ``*_kw``: keywords for
    CellFFT, PatchNCC, detect.exvivo_planes,
    detect.invivo_bands (e.g. band_slices for a thin in-vivo stack),
    DescentVerifier (e.g. min_margin=1.5) and qc.report. cache_dir: the ex
    detections are saved there, keyed on the ex
    shape, voxel, name, soma_um and tissue mask size, and reloaded on a rerun
    (delete the dir when the data changes in
    place). tissue_mask=False: no ex tissue mask, the entire ex stack is used
    (ex_background unused): ex cells everywhere,
    only verifier nulls leaving the array are excluded. CellFFT + verifier
    only: PatchNCC reads its planes below the
    pia, which comes from the mask (without it, the stack face), so it needs
    planes_kw=dict(pia_z_um=...) then. On
    697L and the 695 swap pair this left every CellFFT pose and verdict
    unchanged (derivatives/neuromics_solved/
    SUMMARY.md, "no ex tissue mask"); untested on small ex volumes, where
    off-tissue far nulls would be easy competitors.
    timecourse: (name, 2D mean image of the time course, slice index in iv as
    acquired) for the planes recorded as time courses; the report
    then gives % of each plane's cells matched at the pose
    (qc.timecourse_match), the QC that matters downstream, and
    Run.timecourse keeps the planes with their cells for review (nr.review).
    band_refine: True or BandRefiner keywords: each hit's affine is refined by
    image-NCC depth bands (validate.BandRefiner)
    before the verifier; params["band_refine"] keeps the proposer's affine and
    f and the refinement rounds (a refinement
    with too few usable cells leaves the hit unchanged). Use it whenever the
    depth axis matters and the cell verifier
    cannot pair cells (dark somata): PatchNCC's f / d0 are pulled off by a
    wrong ex pia (OLI-M-0107 f 0.62 -> 0.95).
    The run is saved to out_dir (save_run; reopen with load_run).
    Progress goes to logging.getLogger("neuromics_registration") at INFO."""
    bad = set(proposers) - set(PROPOSERS)
    if bad or not proposers:
        raise ValueError(
            f"proposers must be a non-empty subset of {PROPOSERS}, got "
            f"{proposers}"
        )
    if (
        not tissue_mask
        and "patchncc" in proposers
        and "pia_z_um" not in (planes_kw or {})
    ):
        raise ValueError(
            "tissue_mask=False: PatchNCC needs the ex pia surface, which "
            "comes from the tissue mask; "
            "use proposers=('cellfft',) or give planes_kw=dict(pia_z_um=...)"
        )
    if timecourse:
        bad_planes = [
            name
            for name, img, _ in timecourse
            if np.shape(img)[-2:] != iv.grid.shape[1:]
        ]
        if bad_planes:
            raise ValueError(
                f"time-course planes {bad_planes}: lateral shape differs "
                f"from the in-vivo stack {iv.grid.shape[1:]}; "
                "they must share its pixel size (resample them onto the "
                "stack's lateral grid first)"
            )
        nz, vz = iv.grid.shape[0], iv.voxel_um[0]
        flip = prior.iv_pia_side == "last_slice"
        tc_planes = [
            TimecoursePlane(
                name,
                int(k),
                ((nz - 1 - k) if flip else k) * vz,
                np.asarray(img),
                qc.plane_cells(img, iv.voxel_um[1:], soma_um=soma_um),
            )
            for name, img, k in timecourse
        ]
        timecourse = [(p.name, p.image, p.z_um) for p in tc_planes]
    t = {}

    @contextmanager
    def stage(name):
        log.info("[%s] ...", name)
        t0 = time.perf_counter()
        yield
        t[name] = time.perf_counter() - t0
        log.info("[%s] %.0f s", name, t[name])

    with stage("prepare"):
        iv = io.orient_invivo(iv, prior)
        iv_valid = preprocess.invivo_mask(iv)
        iv = preprocess.positive(iv)
        if tissue_mask:
            ex_tissue = detect.tissue_mask(
                ex if ex_background is None else ex_background
            )
            frac = float(np.mean(ex_tissue.data))
            if frac > 0.95:
                log.warning(
                    "ex tissue mask covers %.1f%% of the stack: the mask "
                    "volume (%s) is likely bright outside the "
                    "tissue, which puts the pia at the stack face; check "
                    "detect.pia_surface or use another channel",
                    100 * frac,
                    (ex if ex_background is None else ex_background).name,
                )
        else:
            ex_tissue = io.Volume(
                np.ones(ex.grid.shape, bool), tuple(ex.voxel_um), ex.name
            )
            log.info("no tissue mask: the entire ex stack is used")
        vy, (lo, hi) = iv.voxel_um[1], prior.lateral_scale
        log.info(
            "declared in-vivo voxel %s um; lateral_scale %g-%g (ex um per "
            "declared in-vivo um) -> true in-vivo px "
            "%.3g-%.3g um",
            tuple(iv.voxel_um),
            lo,
            hi,
            lo * vy,
            hi * vy,
        )
    with stage("detect"):
        iv_cells, _ = detect.cells(iv, soma_um=soma_um, mask=iv_valid)
        ex_cells = _ex_cells(ex, ex_tissue, soma_um, cache_dir)
        log.info("%d in-vivo cells, %d ex cells", len(iv_cells), len(ex_cells))
    pia = (planes_kw or {}).get("pia_z_um")
    if pia is None:
        pia = detect.pia_surface(ex_tissue, prior.ex_pia_side)
    hits = {}
    if "cellfft" in proposers:
        with stage("cellfft"):
            kw = dict(cellfft_kw or {})
            if prior.depth_window_um is not None:
                kw.setdefault("ex_pia_z_um", float(np.median(pia)))
            hits["cellfft"] = CellFFT(
                iv_cells, iv.grid, ex_cells, ex.grid, **kw
            ).propose(prior, top_k)
    if "patchncc" in proposers:
        with stage("patchncc"):
            pkw = {
                k: v for k, v in (planes_kw or {}).items() if k != "pia_z_um"
            }
            planes = detect.exvivo_planes(
                ex, ex_tissue, prior, pia_z_um=pia, **pkw
            )
            hits["patchncc"] = PatchNCC(
                detect.invivo_bands(iv, **(bands_kw or {})),
                planes,
                **(patchncc_kw or {}),
            ).propose(prior, top_k)
    if band_refine:
        with stage("band_refine"):
            br = BandRefiner(
                iv,
                ex,
                iv_valid=iv_valid,
                **({} if band_refine is True else dict(band_refine)),
            )
            for h in (h for hs in hits.values() for h in hs):
                r = br.refine(h.affine)
                h.params["band_refine"] = dict(
                    ok=r.ok,
                    median_ncc=r.median_ncc,
                    rounds=r.rounds,
                    f_proposer=h.params.get("f"),
                    affine_proposer=np.asarray(h.affine, float).tolist(),
                )
                if r.ok:
                    h.affine = r.affine
                    h.params["f"] = float(prior.depth_sign * r.affine[0, 0])
                log.info(
                    "band refine %s #%d: ok %s, median NCC %.3f, f %s -> %.3f",
                    h.proposer,
                    h.rank,
                    r.ok,
                    r.median_ncc,
                    h.params["band_refine"]["f_proposer"],
                    h.params["f"],
                )
            del br
    with stage("verify"):
        v = DescentVerifier(
            iv_cells, iv.grid, ex_cells, ex_tissue, **(verifier_kw or {})
        )
        verdicts = v.verify([h for hs in hits.values() for h in hs], prior)
    with stage("report"):
        path = qc.report(
            verdicts,
            iv,
            ex,
            out_dir,
            prior=prior,
            hits_by_proposer=hits,
            timecourse=timecourse,
            ex_cells=ex_cells,
            **(report_kw or {}),
        )
    run = Run(
        hits,
        qc.sort_verdicts(verdicts),
        iv_cells,
        ex_cells,
        t,
        path,
        prior=prior,
        iv_grid=iv.grid,
        ex_grid=ex.grid,
        soma_um=float(soma_um),
        timecourse=tc_planes if timecourse else [],
    )
    save_run(run, out_dir)
    return run


def _ex_cells(ex, ex_tissue, soma_um, cache_dir):
    if cache_dir is None:
        return detect.cells(ex, soma_um=soma_um, mask=ex_tissue)[0]
    key = repr(
        (
            ex.grid.shape,
            ex.grid.voxel_um,
            ex.name,
            float(soma_um),
            int(np.count_nonzero(ex_tissue.data)),
        )
    )
    p = (
        Path(cache_dir)
        / f"ex_cells_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npy"
    )
    if p.exists():
        log.info("ex cells from %s", p)
        return np.load(p)
    pts = detect.cells(ex, soma_um=soma_um, mask=ex_tissue)[0]
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, pts)
    return pts
