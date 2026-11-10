"""Review of the time-course plane matches (headless core; the napari window is nr.review).

Every cell detected on a time-course plane (Run.timecourse, frozen ids) gets one row: ``candidate`` (automatic
mutual-nearest-neighbour partner, as qc.timecourse_match), ``unmatched``, then ``accepted`` or ``rejected`` once
reviewed. The table is saved after every decision to a CSV (atomic replace) with a sidecar ``<csv>.json`` naming the
pose, so a reopened review never mixes poses.

Plane frame: lateral in-vivo um of the time-course image; depth offsets are ex um along the in-vivo z axis mapped by
the affine (in-vivo z = z_um + offset / depth_scale(A))."""
import csv
import datetime
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .qc import _mutual_nn
from .transform import apply

FIELDS = ["plane", "slice_index", "cell_id", "source", "iv_y_px", "iv_x_px", "iv_z_um", "iv_y_um", "iv_x_um", "status",
          "partner_source", "shared_partner", "ex_z_um", "ex_y_um", "ex_x_um", "ex_z_vox", "ex_y_vox", "ex_x_vox",
          "ex_cell_index", "dist_um", "reviewed_at"]
_INT = {"slice_index", "cell_id", "ex_cell_index"}
_STR = {"plane", "source", "status", "partner_source", "reviewed_at"}
_EX = ["ex_z_um", "ex_y_um", "ex_x_um", "ex_z_vox", "ex_y_vox", "ex_x_vox"]


def depth_scale(A) -> float:
    """Ex um per in-vivo um along the in-vivo z axis: norm(A[:3, 0])."""
    return float(np.linalg.norm(np.asarray(A, float)[:3, 0]))


def sample_plane(ex, A, z_um, shape_yx, voxel_yx_um, offsets_um=(0.0,)) -> np.ndarray:
    """Ex Volume ex resampled onto the in-vivo plane at depth z_um under affine A: (len(offsets_um), ny, nx) float32,
    trilinear, 0 outside the volume. Offset d (ex um) samples in-vivo z = z_um + d / depth_scale(A). Only the bounding
    box of the footprint is read from ex.data (by slicing), so an h5py dataset or dask array works."""
    A, offs = np.asarray(A, float), np.atleast_1d(np.asarray(offsets_um, float))
    (ny, nx), (vy, vx) = shape_yx, voxel_yx_um
    vox, shape = np.asarray(ex.voxel_um, float), np.asarray(ex.data.shape[-3:])
    zs = z_um + offs / depth_scale(A)
    corners = np.array([[z, y, x] for z in (zs.min(), zs.max()) for y in (0, (ny - 1) * vy) for x in (0, (nx - 1) * vx)])
    c = apply(A, corners) / vox
    lo = np.clip(np.floor(c.min(0)).astype(int) - 1, 0, shape)
    hi = np.clip(np.ceil(c.max(0)).astype(int) + 2, 0, shape)
    out = np.zeros((len(offs), ny, nx), np.float32)
    if np.any(hi <= lo):
        return out
    box = np.asarray(ex.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32)
    yx = (np.mgrid[:ny, :nx].reshape(2, -1).T * [vy, vx]).astype(float)
    for k, z in enumerate(zs):
        g = (apply(A, np.c_[np.full(len(yx), z), yx]) / vox - lo).T
        out[k] = ndi.map_coordinates(box, g, order=1, mode="constant", cval=0.0).reshape(ny, nx)
    return out


def ex_near_plane(A, z_um, ex_cells, half_um):
    """(idx, P): the ex cells within +-half_um (ex um along the mapped z axis) of the plane at z_um; P (M, 3) =
    (offset ex um, y um, x um) in the plane frame."""
    E = np.asarray(ex_cells, float).reshape(-1, 3)
    s = apply(np.linalg.inv(np.asarray(A, float)), E)
    off = (s[:, 0] - z_um) * depth_scale(A)
    idx = np.flatnonzero(np.abs(off) <= half_um)
    return idx, np.c_[off[idx], s[idx, 1:]]


def snap(yx_um, A, z_um, ex_cells, half_um, snap_um):
    """Index of the ex cell within the slab (+-half_um) nearest yx_um in the plane frame, if within snap_um; else None."""
    idx, P = ex_near_plane(A, z_um, ex_cells, half_um)
    if not len(idx):
        return None
    d, k = cKDTree(P[:, 1:]).query(np.asarray(yx_um, float))
    return int(idx[k]) if d <= snap_um else None


def choose_verdict(run, verdict):
    """verdict index to review: given, or the best (0) when it passed; otherwise ValueError."""
    if verdict is not None:
        return int(verdict)
    if run.verdicts and run.verdicts[0].status == "pass":
        return 0
    raise ValueError("no passing verdict to review: choose one explicitly with verdict=<index into run.verdicts>")


def check_ex(run, ex):
    """ex (a Volume or a list of Volumes, e.g. GFP and RFP) as a list; ValueError if any grid differs from run.ex_grid
    (another pyramid level or binning would silently give wrong coordinates)."""
    vols = list(ex) if isinstance(ex, (list, tuple)) else [ex]
    for v in vols:
        g = (tuple(v.data.shape[-3:]), tuple(float(x) for x in v.voxel_um))
        if run.ex_grid is not None and g != (tuple(run.ex_grid.shape), tuple(run.ex_grid.voxel_um)):
            raise ValueError(f"ex grid {g} differs from the run's ex grid {run.ex_grid}: pass the ex volume the run was made on")
    return vols


def _parse(k, v):
    if v == "" or k in _STR:
        return v
    if k in _INT:
        return int(v)
    if k == "shared_partner":
        return v == "True"
    return float(v)


def _atomic_write(path, write):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        write(f)
    os.replace(tmp, path)  # a crash mid-write never truncates earlier decisions


class ReviewTable:
    """Review rows for run's time-course planes under verdict index verdict, saved to csv_path after every change.
    rows: dicts with FIELDS keys, ordered by plane then cell_id. Reopening an existing csv restores its decisions
    (ValueError if its sidecar names another verdict or affine)."""

    def __init__(self, run, verdict, csv_path, *, radius_um=5.0, z_weight=0.5):
        self.run, self.verdict, self.path = run, int(verdict), Path(csv_path)
        self.A = np.asarray(run.verdicts[self.verdict].refined_affine, float)
        self.w = np.array([z_weight, 1.0, 1.0])
        self.radius_um, self.z_weight = radius_um, z_weight
        self.planes = {p.name: p for p in run.timecourse}
        self.iv_vox = np.asarray(run.iv_grid.voxel_um[1:], float)
        self.ex_vox = np.asarray(run.ex_grid.voxel_um, float)
        E = np.asarray(run.ex_cells, float).reshape(-1, 3)
        self.rows = []
        for p in run.timecourse:
            yx = np.asarray(p.cells_yx_um, float).reshape(-1, 2)
            ok, j = _mutual_nn(apply(self.A, np.c_[np.full(len(yx), p.z_um), yx]), E, radius_um, self.w, index=True)
            for k in range(len(yx)):
                r = self._row(p, k, yx[k], "detected")
                if ok[k]:
                    self._partner(r, E[j[k]], int(j[k]), "auto")
                    r["status"] = "candidate"
                self.rows.append(r)
        if self.path.exists():
            self._merge()
        self.save()

    def _row(self, p, cell_id, yx_um, source):
        r = dict.fromkeys(FIELDS, "")
        r.update(plane=p.name, slice_index=int(p.slice_index), cell_id=int(cell_id), source=source, status="unmatched",
                 iv_y_px=float(yx_um[0] / self.iv_vox[0]), iv_x_px=float(yx_um[1] / self.iv_vox[1]), iv_z_um=float(p.z_um),
                 iv_y_um=float(yx_um[0]), iv_x_um=float(yx_um[1]), shared_partner=False)
        return r

    def _partner(self, r, ex_um, ex_index, source):
        ex_um = np.asarray(ex_um, float)
        r.update(zip(_EX, [float(x) for x in np.r_[ex_um, ex_um / self.ex_vox]]))
        r["ex_cell_index"] = "" if ex_index is None else int(ex_index)
        r["partner_source"] = source
        iv = apply(self.A, [[r["iv_z_um"], r["iv_y_um"], r["iv_x_um"]]])[0]
        r["dist_um"] = float(np.linalg.norm((iv - ex_um) * self.w))

    def _sidecar(self):
        g = self.run.ex_grid
        return dict(run_dir=str(Path(self.run.summary_path).parent), verdict=self.verdict, affine=self.A.tolist(),
                    ex_grid=dict(shape=list(g.shape), voxel_um=list(g.voxel_um)), radius_um=self.radius_um,
                    z_weight=self.z_weight, soma_um=self.run.soma_um)

    def _merge(self):
        side = self.path.with_name(self.path.name + ".json")
        if not side.exists():
            raise ValueError(f"{self.path} exists without its sidecar {side}: cannot tell which pose it was made with")
        s = json.loads(side.read_text())
        if s["verdict"] != self.verdict or not np.allclose(s["affine"], self.A):
            raise ValueError(f"{self.path} was reviewed at a different pose (verdict {s['verdict']}); "
                             "use another csv_path or the same verdict")
        with open(self.path, newline="") as f:
            saved = [{k: _parse(k, v) for k, v in r.items()} for r in csv.DictReader(f)]
        by = {(r["plane"], r["cell_id"]): i for i, r in enumerate(self.rows)}
        for r in saved:
            key = (r["plane"], r["cell_id"])
            if key in by:
                self.rows[by[key]] = r
            else:
                self.rows.append(r)  # an added cell
        order = {name: i for i, name in enumerate(self.planes)}
        self.rows.sort(key=lambda r: (order.get(r["plane"], len(order)), r["cell_id"]))

    def save(self):
        def rows(f):
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        _atomic_write(self.path, rows)
        _atomic_write(self.path.with_name(self.path.name + ".json"), lambda f: json.dump(self._sidecar(), f, indent=1))

    def _done(self, i, status):
        self.rows[i]["status"] = status
        self.rows[i]["reviewed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        self.save()

    def plane_rows(self, plane):
        """Row indices of plane, in cell_id order."""
        return [i for i, r in enumerate(self.rows) if r["plane"] == plane]

    def accept(self, i):
        """Confirm row i's partner (ValueError when it has none: set one with set_partner)."""
        if self.rows[i]["ex_z_um"] == "":
            raise ValueError(f"row {i} has no partner to accept; set one with set_partner")
        self._done(i, "accepted")

    def reject(self, i):
        """Row i has no usable partner. Its partner columns are kept for the record."""
        self._done(i, "rejected")

    def set_partner(self, i, ex_um, *, ex_index, source, force=False):
        """Make ex_um (ex um; ex_index into run.ex_cells, or None for a free point) row i's accepted partner. If another
        accepted row already has ex_index, nothing changes and that row's index is returned, unless force: then both rows
        get shared_partner=True. Returns None when the partner was set."""
        if ex_index is not None:
            owner = next((k for k, r in enumerate(self.rows)
                          if k != i and r["status"] == "accepted" and r["ex_cell_index"] == int(ex_index)), None)
            if owner is not None and not force:
                return owner
            if owner is not None:
                self.rows[owner]["shared_partner"] = self.rows[i]["shared_partner"] = True
        self._partner(self.rows[i], ex_um, ex_index, source)
        self._done(i, "accepted")
        return None

    def add_cell(self, plane, y_px, x_px):
        """A cell the detector missed, at pixel (y_px, x_px) of plane's image: a new ``unmatched`` row (source
        ``added``, cell_id after the plane's frozen detections and earlier additions). Returns its row index."""
        p = self.planes[plane]
        mine = self.plane_rows(plane)
        cid = max([len(p.cells_yx_um)] + [self.rows[k]["cell_id"] + 1 for k in mine])
        r = self._row(p, cid, np.array([y_px, x_px]) * self.iv_vox, "added")
        at = (mine[-1] + 1) if mine else next((k for k, q in enumerate(self.rows)
                                                if list(self.planes).index(q["plane"]) > list(self.planes).index(plane)),
                                               len(self.rows))
        self.rows.insert(at, r)
        self.save()
        return at
