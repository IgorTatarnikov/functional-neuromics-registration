"""nr.register: the documented chain (orient, masks, cells, proposers, verifier, report) in one call. Every stage stays
public in its module for a custom chain; this file is only the wiring and the frame facts taken from the Prior."""
import hashlib
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import detect, io, preprocess, qc
from .propose import CellFFT, PatchNCC
from .validate import DescentVerifier

log = logging.getLogger(__name__)
PROPOSERS = ("cellfft", "patchncc")


@dataclass(repr=False)
class Run:
    """hits: proposer name -> its top-K Hits. verdicts: passed first, best first (qc.sort_verdicts). iv_cells / ex_cells:
    (N, 3) um detections (in-vivo oriented, slice 0 at the pia). timings: stage -> s. summary_path: the report's SUMMARY.md."""
    hits: dict
    verdicts: list
    iv_cells: np.ndarray
    ex_cells: np.ndarray
    timings: dict
    summary_path: Path

    def __repr__(self):
        n = sum(v.status == "pass" for v in self.verdicts)
        best = f"; best {self.verdicts[0].summary()}" if self.verdicts else ""
        return f"Run({len(self.verdicts)} verdicts, {n} pass{best})"


def register(iv, ex, ex_background, prior, out_dir, *, proposers=PROPOSERS, top_k=5, soma_um=8.0, cellfft_kw=None,
             patchncc_kw=None, planes_kw=None, verifier_kw=None, report_kw=None, cache_dir=None,
             tissue_mask=True, timecourse=None) -> Run:
    """In-vivo Volume iv (as acquired: oriented here from prior.iv_pia_side) -> ex Volume ex. ex_background: the
    Volume the ex tissue mask is made from (e.g. DAPI / autofluorescence); None = ex itself. prior: frame facts and
    search ranges (Prior). out_dir: the report (qc.report). proposers: any of "cellfft", "patchncc"; top_k hits each.
    soma_um: detect.cells soma diameter, both sides. ``*_kw``: keywords for CellFFT, PatchNCC, detect.exvivo_planes,
    DescentVerifier (e.g. min_margin=1.5) and qc.report. cache_dir: the ex detections are saved there, keyed on the ex
    shape, voxel, name, soma_um and tissue mask size, and reloaded on a rerun (delete the dir when the data changes in
    place). tissue_mask=False: no ex tissue mask, the entire ex stack is used (ex_background unused): ex cells everywhere,
    only verifier nulls leaving the array are excluded. CellFFT + verifier only: PatchNCC reads its planes below the
    pia, which comes from the mask (without it, the stack face), so it needs planes_kw=dict(pia_z_um=...) then. On
    697L and the 695 swap pair this left every CellFFT pose and verdict unchanged (derivatives/neuromics_solved/
    SUMMARY.md, "no ex tissue mask"); untested on small ex volumes, where off-tissue far nulls would be easy competitors.
    timecourse: (name, 2D mean image of the time course, slice index in iv as acquired) for the planes recorded as time courses; the report
    then gives % of each plane's cells matched at the pose (qc.timecourse_match), the QC that matters downstream.
    Progress goes to logging.getLogger("neuromics_registration") at INFO."""
    bad = set(proposers) - set(PROPOSERS)
    if bad or not proposers:
        raise ValueError(f"proposers must be a non-empty subset of {PROPOSERS}, got {proposers}")
    if not tissue_mask and "patchncc" in proposers and "pia_z_um" not in (planes_kw or {}):
        raise ValueError("tissue_mask=False: PatchNCC needs the ex pia surface, which comes from the tissue mask; "
                         "use proposers=('cellfft',) or give planes_kw=dict(pia_z_um=...)")
    if timecourse:
        bad = [name for name, img, _ in timecourse if np.shape(img)[-2:] != iv.grid.shape[1:]]
        if bad:
            raise ValueError(f"time-course planes {bad}: lateral shape differs from the in-vivo stack {iv.grid.shape[1:]}; "
                             "they must share its pixel size (resample them onto the stack's lateral grid first)")
        nz, vz = iv.grid.shape[0], iv.voxel_um[0]
        flip = prior.iv_pia_side == "last_slice"
        timecourse = [(name, img, ((nz - 1 - k) if flip else k) * vz) for name, img, k in timecourse]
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
            ex_tissue = detect.tissue_mask(ex if ex_background is None else ex_background)
        else:
            ex_tissue = io.Volume(np.ones(ex.grid.shape, bool), tuple(ex.voxel_um), ex.name)
            log.info("no tissue mask: the entire ex stack is used")
        vy, (lo, hi) = iv.voxel_um[1], prior.lateral_scale
        log.info("declared in-vivo voxel %s um; lateral_scale %g-%g (ex um per declared in-vivo um) -> true in-vivo px "
                 "%.3g-%.3g um", tuple(iv.voxel_um), lo, hi, lo * vy, hi * vy)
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
            hits["cellfft"] = CellFFT(iv_cells, iv.grid, ex_cells, ex.grid, **kw).propose(prior, top_k)
    if "patchncc" in proposers:
        with stage("patchncc"):
            pkw = {k: v for k, v in (planes_kw or {}).items() if k != "pia_z_um"}
            planes = detect.exvivo_planes(ex, ex_tissue, prior, pia_z_um=pia, **pkw)
            hits["patchncc"] = PatchNCC(detect.invivo_bands(iv), planes, **(patchncc_kw or {})).propose(prior, top_k)
    with stage("verify"):
        v = DescentVerifier(iv_cells, iv.grid, ex_cells, ex_tissue, **(verifier_kw or {}))
        verdicts = v.verify([h for hs in hits.values() for h in hs], prior)
    with stage("report"):
        path = qc.report(verdicts, iv, ex, out_dir, prior=prior, hits_by_proposer=hits, timecourse=timecourse,
                         ex_cells=ex_cells, **(report_kw or {}))
    return Run(hits, qc.sort_verdicts(verdicts), iv_cells, ex_cells, t, path)


def _ex_cells(ex, ex_tissue, soma_um, cache_dir):
    if cache_dir is None:
        return detect.cells(ex, soma_um=soma_um, mask=ex_tissue)[0]
    key = repr((ex.grid.shape, ex.grid.voxel_um, ex.name, float(soma_um), int(np.count_nonzero(ex_tissue.data))))
    p = Path(cache_dir) / f"ex_cells_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npy"
    if p.exists():
        log.info("ex cells from %s", p)
        return np.load(p)
    pts = detect.cells(ex, soma_um=soma_um, mask=ex_tissue)[0]
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, pts)
    return pts
