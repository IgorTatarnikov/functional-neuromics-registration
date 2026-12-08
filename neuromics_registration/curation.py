"""Review of the time-course plane matches: nr.review opens a napari window
(Reviewer) over a ReviewTable.

Every cell detected on a time-course plane (Run.timecourse, frozen ids) gets
one row: ``candidate`` (automatic
mutual-nearest-neighbour partner, as qc.timecourse_match), ``unmatched``, then
``accepted`` or ``rejected`` once
reviewed. The table is saved after every decision to a CSV (atomic replace)
with a sidecar ``<csv>.json`` naming the
pose, so a reopened review never mixes poses.

Plane frame: lateral in-vivo um of the time-course image; depth offsets are ex
um along the in-vivo z axis mapped by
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

FIELDS = [
    "plane",
    "slice_index",
    "cell_id",
    "source",
    "iv_y_px",
    "iv_x_px",
    "iv_z_um",
    "iv_y_um",
    "iv_x_um",
    "status",
    "partner_source",
    "shared_partner",
    "ex_z_um",
    "ex_y_um",
    "ex_x_um",
    "ex_z_vox",
    "ex_y_vox",
    "ex_x_vox",
    "ex_cell_index",
    "dist_um",
    "reviewed_at",
]
_INT = {"slice_index", "cell_id", "ex_cell_index"}
_STR = {"plane", "source", "status", "partner_source", "reviewed_at"}
_EX = ["ex_z_um", "ex_y_um", "ex_x_um", "ex_z_vox", "ex_y_vox", "ex_x_vox"]


def depth_scale(A) -> float:
    """Ex um per in-vivo um along the in-vivo z axis: norm(A[:3, 0])."""
    return float(np.linalg.norm(np.asarray(A, float)[:3, 0]))


def sample_plane(
    ex, A, z_um, shape_yx, voxel_yx_um, offsets_um=(0.0,)
) -> np.ndarray:
    """Ex Volume ex resampled onto the in-vivo plane at depth z_um under affine
    A: (len(offsets_um), ny, nx) float32,
    trilinear, 0 outside the volume. Offset d (ex um) samples in-vivo z = z_um
    + d / depth_scale(A). Only the bounding
    box of the footprint is read from ex.data (by slicing), so an h5py dataset
    or dask array works."""
    A, offs = (
        np.asarray(A, float),
        np.atleast_1d(np.asarray(offsets_um, float)),
    )
    (ny, nx), (vy, vx) = shape_yx, voxel_yx_um
    vox, shape = np.asarray(ex.voxel_um, float), np.asarray(ex.data.shape[-3:])
    zs = z_um + offs / depth_scale(A)
    corners = np.array(
        [
            [z, y, x]
            for z in (zs.min(), zs.max())
            for y in (0, (ny - 1) * vy)
            for x in (0, (nx - 1) * vx)
        ]
    )
    c = apply(A, corners) / vox
    lo = np.clip(np.floor(c.min(0)).astype(int) - 1, 0, shape)
    hi = np.clip(np.ceil(c.max(0)).astype(int) + 2, 0, shape)
    out = np.zeros((len(offs), ny, nx), np.float32)
    if np.any(hi <= lo):
        return out
    box = np.asarray(
        ex.data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], np.float32
    )
    yx = (np.mgrid[:ny, :nx].reshape(2, -1).T * [vy, vx]).astype(float)
    for k, z in enumerate(zs):
        g = (apply(A, np.c_[np.full(len(yx), z), yx]) / vox - lo).T
        out[k] = ndi.map_coordinates(
            box, g, order=1, mode="constant", cval=0.0
        ).reshape(ny, nx)
    return out


def ex_near_plane(A, z_um, ex_cells, half_um):
    """(idx, P): the ex cells within +-half_um (ex um along the mapped z axis)
    of the plane at z_um; P (M, 3) =
    (offset ex um, y um, x um) in the plane frame."""
    E = np.asarray(ex_cells, float).reshape(-1, 3)
    s = apply(np.linalg.inv(np.asarray(A, float)), E)
    off = (s[:, 0] - z_um) * depth_scale(A)
    idx = np.flatnonzero(np.abs(off) <= half_um)
    return idx, np.c_[off[idx], s[idx, 1:]]


def snap(yx_um, A, z_um, ex_cells, half_um, snap_um):
    """Index of the ex cell within the slab (+-half_um) nearest yx_um in the
    plane frame, if within snap_um; else None."""
    idx, P = ex_near_plane(A, z_um, ex_cells, half_um)
    if not len(idx):
        return None
    d, k = cKDTree(P[:, 1:]).query(np.asarray(yx_um, float))
    return int(idx[k]) if d <= snap_um else None


def choose_verdict(run, verdict):
    """verdict index to review: given, or the best (0) when it passed;
    otherwise ValueError."""
    if verdict is not None:
        return int(verdict)
    if run.verdicts and run.verdicts[0].status == "pass":
        return 0
    raise ValueError(
        "no passing verdict to review: choose one explicitly with "
        "verdict=<index into run.verdicts>"
    )


def check_ex(run, ex):
    """ex (a Volume or a list of Volumes, e.g. GFP and RFP) as a list;
    ValueError if any grid differs from run.ex_grid
    (another pyramid level or binning would silently give wrong
    coordinates)."""
    vols = list(ex) if isinstance(ex, (list, tuple)) else [ex]
    if run.ex_grid is None:
        raise ValueError(
            "run has no ex_grid (made before save_run existed?): cannot check "
            "the ex volume's frame"
        )
    for v in vols:
        if len(v.data.shape) != 3:
            raise ValueError(
                "ex volume must be 3D (z, y, x), got shape "
                f"{tuple(v.data.shape)}: pass one Volume per channel"
            )
        g = (tuple(v.data.shape), tuple(float(x) for x in v.voxel_um))
        if g != (tuple(run.ex_grid.shape), tuple(run.ex_grid.voxel_um)):
            raise ValueError(
                f"ex grid {g} differs from the run's ex grid {run.ex_grid}: "
                "pass the ex volume the run was made on"
            )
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
    os.replace(
        tmp, path
    )  # a crash mid-write never truncates earlier decisions


class ReviewTable:
    """Review rows for run's time-course planes under verdict index verdict,
    saved to csv_path after every change.
    rows: dicts with FIELDS keys, ordered by plane then cell_id. Reopening an
    existing csv restores its decisions
    (ValueError if its sidecar names another verdict, affine, matching
    parameters or plane cell counts).
    shared_partner is derived on every save: True for each accepted row whose
    ex cell another accepted row holds."""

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
            ok, j = _mutual_nn(
                apply(self.A, np.c_[np.full(len(yx), p.z_um), yx]),
                E,
                radius_um,
                self.w,
                index=True,
            )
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
        r.update(
            plane=p.name,
            slice_index=int(p.slice_index),
            cell_id=int(cell_id),
            source=source,
            status="unmatched",
            iv_y_px=float(yx_um[0] / self.iv_vox[0]),
            iv_x_px=float(yx_um[1] / self.iv_vox[1]),
            iv_z_um=float(p.z_um),
            iv_y_um=float(yx_um[0]),
            iv_x_um=float(yx_um[1]),
            shared_partner=False,
        )
        return r

    def _partner(self, r, ex_um, ex_index, source):
        ex_um = np.asarray(ex_um, float)
        r.update(
            zip(_EX, [float(x) for x in np.r_[ex_um, ex_um / self.ex_vox]])
        )
        r["ex_cell_index"] = "" if ex_index is None else int(ex_index)
        r["partner_source"] = source
        iv = apply(self.A, [[r["iv_z_um"], r["iv_y_um"], r["iv_x_um"]]])[0]
        r["dist_um"] = float(np.linalg.norm((iv - ex_um) * self.w))

    def _sidecar(self):
        g = self.run.ex_grid
        return dict(
            run_dir=str(Path(self.run.summary_path).parent),
            verdict=self.verdict,
            affine=self.A.tolist(),
            ex_grid=dict(shape=list(g.shape), voxel_um=list(g.voxel_um)),
            radius_um=self.radius_um,
            z_weight=self.z_weight,
            soma_um=self.run.soma_um,
            n_cells={p.name: len(p.cells_yx_um) for p in self.run.timecourse},
        )

    def _merge(self):
        side = self.path.with_name(self.path.name + ".json")
        if not side.exists():
            raise ValueError(
                f"{self.path} exists without its sidecar {side}: cannot tell "
                "which pose it was made with"
            )
        s = json.loads(side.read_text())
        if s["verdict"] != self.verdict or not np.allclose(
            s["affine"], self.A
        ):
            raise ValueError(
                f"{self.path} was reviewed at a different pose (verdict "
                f"{s['verdict']}); "
                "use another csv_path or the same verdict"
            )
        now = self._sidecar()
        for k in ("radius_um", "z_weight", "soma_um", "n_cells"):
            if s.get(k) != now[k]:
                raise ValueError(
                    f"{self.path} was made with {k}={s.get(k)!r}, now "
                    f"{now[k]!r} (another run's cells or "
                    "matching parameters): use another csv_path or the same "
                    "settings"
                )
        with open(self.path, newline="") as f:
            saved = [
                {k: _parse(k, v) for k, v in r.items()}
                for r in csv.DictReader(f)
            ]
        by = {(r["plane"], r["cell_id"]): i for i, r in enumerate(self.rows)}
        for r in saved:
            key = (r["plane"], r["cell_id"])
            if key in by:
                self.rows[by[key]] = r
            else:
                self.rows.append(r)  # an added cell
        order = {name: i for i, name in enumerate(self.planes)}
        self.rows.sort(
            key=lambda r: (order.get(r["plane"], len(order)), r["cell_id"])
        )

    def save(self):
        held = [
            r["ex_cell_index"]
            for r in self.rows
            if r["status"] == "accepted" and r["ex_cell_index"] != ""
        ]
        for r in self.rows:
            r["shared_partner"] = (
                r["status"] == "accepted"
                and r["ex_cell_index"] != ""
                and held.count(r["ex_cell_index"]) > 1
            )

        def rows(f):
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows)

        # sidecar first: a crash in between leaves a sidecar without a CSV (a
        # fresh start), never the reverse
        _atomic_write(
            self.path.with_name(self.path.name + ".json"),
            lambda f: json.dump(self._sidecar(), f, indent=1),
        )
        _atomic_write(self.path, rows)

    def _done(self, i, status):
        self.rows[i]["status"] = status
        self.rows[i]["reviewed_at"] = datetime.datetime.now().isoformat(
            timespec="seconds"
        )
        self.save()

    def plane_rows(self, plane):
        """Row indices of plane, in cell_id order."""
        return [i for i, r in enumerate(self.rows) if r["plane"] == plane]

    def _owner(self, i, ex_index):
        if ex_index in ("", None):
            return None
        return next(
            (
                k
                for k, r in enumerate(self.rows)
                if k != i
                and r["status"] == "accepted"
                and r["ex_cell_index"] == int(ex_index)
            ),
            None,
        )

    def accept(self, i, force=False):
        """Confirm row i's partner (ValueError when it has none: set one with
        set_partner). If another accepted row
        already holds that ex cell, nothing changes and that row's index is
        returned, unless force. Returns None when
        accepted."""
        if self.rows[i]["ex_z_um"] == "":
            raise ValueError(
                f"row {i} has no partner to accept; set one with set_partner"
            )
        owner = self._owner(i, self.rows[i]["ex_cell_index"])
        if owner is not None and not force:
            return owner
        self._done(i, "accepted")
        return None

    def reject(self, i):
        """Row i has no usable partner. Its partner columns are kept for the
        record."""
        self._done(i, "rejected")

    def set_partner(self, i, ex_um, *, ex_index, source, force=False):
        """Make ex_um (ex um; ex_index into run.ex_cells, or None for a free
        point) row i's accepted partner. If another
        accepted row already has ex_index, nothing changes and that row's index
        is returned, unless force (the rows are
        then flagged shared_partner). Returns None when the partner was set."""
        owner = self._owner(i, ex_index)
        if owner is not None and not force:
            return owner
        self._partner(self.rows[i], ex_um, ex_index, source)
        self._done(i, "accepted")
        return None

    def add_cell(self, plane, y_px, x_px):
        """A cell the detector missed, at pixel (y_px, x_px) of plane's image:
        a new ``unmatched`` row (source
        ``added``, cell_id after the plane's frozen detections and earlier
        additions). Returns its row index."""
        p = self.planes[plane]
        mine = self.plane_rows(plane)
        cid = max(
            [len(p.cells_yx_um)] + [self.rows[k]["cell_id"] + 1 for k in mine]
        )
        r = self._row(p, cid, np.array([y_px, x_px]) * self.iv_vox, "added")
        at = (
            (mine[-1] + 1)
            if mine
            else next(
                (
                    k
                    for k, q in enumerate(self.rows)
                    if list(self.planes).index(q["plane"])
                    > list(self.planes).index(plane)
                ),
                len(self.rows),
            )
        )
        self.rows.insert(at, r)
        self.save()
        return at


STATUS_COL = dict(
    candidate="white", unmatched="red", accepted="lime", rejected="gray"
)
EX_COLS = ("green", "magenta", "cyan", "yellow")


def _limits(a):
    """1-99.8 percentile contrast limits of the in-volume (non-zero) pixels."""
    v = a[a > 0]
    lo, hi = np.percentile(v, [1, 99.8]) if v.size else (0.0, 1.0)
    return float(lo), float(max(hi, lo + 1e-6))


class Reviewer:
    """The napari review window over a ReviewTable. ex: Volumes on run.ex_grid
    (one layer each)."""

    def __init__(
        self, run, table, ex, *, slab_um=10.0, snap_um=4.0, show=True
    ):
        import napari

        self.run, self.t, self.ex, self.snap_um, self.show = (
            run,
            table,
            list(ex),
            snap_um,
            show,
        )
        self.A, self.vox = table.A, table.iv_vox
        self.E = np.asarray(run.ex_cells, float).reshape(-1, 3)
        self.planes = table.planes
        self.cur, self.mode, self.plane = None, None, None
        self.confirm = self._ask
        v = self.viewer = napari.Viewer(show=show, title="time-course review")
        sc, shape, n = (
            tuple(self.vox),
            next(iter(self.planes.values())).image.shape,
            len(self.ex),
        )
        z = np.zeros(shape, np.float32)
        self.L_iv = v.add_image(
            z, name="in-vivo mean", scale=sc, colormap="gray"
        )
        self.L_pad = [
            v.add_image(z[:2, :2], name=f"pad {k}", scale=sc, visible=False)
            for k in range(n - 1)
        ]
        self.L_ivp = v.add_points(
            np.zeros((0, 2)),
            name="in-vivo cells",
            size=10,
            face_color="transparent",
            border_color="white",
            border_width=0.15,
        )
        self.L_pl = [
            v.add_image(
                z,
                name=f"ex {k} plane",
                scale=sc,
                colormap=EX_COLS[k % 4],
                blending="additive",
            )
            for k in range(n)
        ]
        self.L_exp = v.add_points(
            np.zeros((0, 2)),
            name="ex cells (plane)",
            size=8,
            face_color="transparent",
            border_color="yellow",
            border_width=0.12,
        )
        self.L_mip = [
            v.add_image(
                z,
                name=f"ex {k} MIP",
                scale=sc,
                colormap=EX_COLS[k % 4],
                blending="additive",
            )
            for k in range(n)
        ]
        self.L_exm = v.add_points(
            np.zeros((0, 2)),
            name="ex cells (MIP)",
            size=8,
            face_color="transparent",
            border_color="yellow",
            border_width=0.12,
        )
        self.tiles = [
            [self.L_iv, *self.L_pad, self.L_ivp],
            [*self.L_pl, self.L_exp],
            [*self.L_mip, self.L_exm],
        ]
        v.canvas.grid.enabled, v.canvas.grid.shape, v.canvas.grid.stride = (
            True,
            (1, 3),
            n + 1,
        )
        v.layers.selection.active = (
            self.L_iv
        )  # keep points-layer shortcuts out of the way of ours
        self.set_slab(slab_um, _refresh=False)
        self._dock()
        self._bind()
        self.set_plane(next(iter(self.planes)))
        first = next(
            (
                i
                for i, r in enumerate(self.t.rows)
                if r["plane"] == self.plane.name
            ),
            None,
        )
        if first is not None:
            self.goto(first)

    # ------------------------------------------------------------ dock and
    # keys
    def _dock(self):
        from qtpy.QtWidgets import (
            QAbstractItemView,
            QComboBox,
            QDoubleSpinBox,
            QHBoxLayout,
            QLabel,
            QPushButton,
            QTableWidget,
            QVBoxLayout,
            QWidget,
        )

        w = QWidget()
        lay = QVBoxLayout(w)
        self.w_plane = QComboBox()
        self.w_plane.addItems(list(self.planes))
        self.w_plane.currentTextChanged.connect(
            lambda name: (
                self.set_plane(name) if name != self.plane.name else None
            )
        )
        lay.addWidget(QLabel("plane"))
        lay.addWidget(self.w_plane)
        self.w_tab = QTableWidget(0, 4)
        self.w_tab.setHorizontalHeaderLabels(
            ["cell", "status", "dist um", "source"]
        )
        self.w_tab.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.w_tab.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.w_tab.verticalHeader().setVisible(False)
        self.w_tab.cellClicked.connect(
            lambda r, _: self.goto(self.t.plane_rows(self.plane.name)[r])
        )
        lay.addWidget(self.w_tab)
        self.w_slab = QDoubleSpinBox()
        self.w_slab.setRange(0, 50)
        self.w_slab.setSingleStep(2)
        self.w_slab.setSuffix(" um")
        self.w_slab.setMaximum(max(50.0, self.slab))
        self.w_slab.setValue(self.slab)
        self.w_slab.valueChanged.connect(self.set_slab)
        row = QHBoxLayout()
        row.addWidget(QLabel("slab +-"))
        row.addWidget(self.w_slab)
        lay.addLayout(row)
        for keys in (
            (("accept (y)", self.accept), ("reject (x)", self.reject)),
            (
                ("set partner (p)", lambda: self.arm("partner")),
                ("add cell (a)", lambda: self.arm("add")),
            ),
            (
                ("previous (b)", self.prev),
                ("next unreviewed (n)", self.next_unreviewed),
            ),
        ):
            row = QHBoxLayout()
            for label, fn in keys:
                b = QPushButton(label)
                b.clicked.connect(lambda _=False, fn=fn: fn())
                row.addWidget(b)
            lay.addLayout(row)
        self.w_info = QLabel("")
        self.w_info.setWordWrap(True)
        lay.addWidget(self.w_info)
        self.viewer.window.add_dock_widget(w, area="right", name="review")

    def _bind(self):
        v = self.viewer
        for key, fn in (
            ("y", self.accept),
            ("x", self.reject),
            ("p", lambda: self.arm("partner")),
            ("a", lambda: self.arm("add")),
            ("n", self.next_unreviewed),
            ("b", self.prev),
        ):
            # the active layer's keymap comes first (Image binds Y/X, Points
            # binds P/A): bind on every layer too
            for target in (v, *v.layers):
                target.bind_key(key, lambda _t, fn=fn: fn(), overwrite=True)

        def click(viewer, event):
            moved = False
            yield
            while event.type == "mouse_move":
                moved = True
                yield
            if not moved and self.mode and event.viewbox is not None:
                self.on_click(
                    int(event.viewbox[1]), np.asarray(event.position)[-2:]
                )

        v.mouse_drag_callbacks.append(click)

    def _ask(self, owner):
        if not self.show:
            return False
        from qtpy.QtWidgets import QMessageBox

        r = self.t.rows[owner]
        return (
            QMessageBox.question(
                None,
                "partner already used",
                "That ex cell is already the accepted partner of "
                f"{r['plane']} cell {r['cell_id']}. "
                "Assign it anyway (both rows flagged shared_partner)?",
            )
            == QMessageBox.Yes
        )

    # ------------------------------------------------------------ state
    def set_slab(self, slab_um, _refresh=True):
        self.slab = float(slab_um)
        step = float(self.ex[0].voxel_um[0])
        side = np.arange(step, self.slab + 1e-9, step)
        self.offs = np.r_[-side[::-1], 0.0, side]
        if _refresh:
            self.set_plane(self.plane.name)

    def set_plane(self, name):
        p = self.plane = self.planes[name]
        stacks = [
            sample_plane(e, self.A, p.z_um, p.image.shape, self.vox, self.offs)
            for e in self.ex
        ]
        i0 = int(np.flatnonzero(self.offs == 0)[0])
        for L, s in zip(self.L_pl, stacks):
            L.data = s[i0]
            L.contrast_limits = _limits(L.data)
        for L, s in zip(self.L_mip, stacks):
            L.data = s.max(0)
            L.contrast_limits = _limits(L.data)
        self.depth_stack = sum(
            s / max(float(np.percentile(s, 99.5)), 1e-6) for s in stacks
        )  # for manual-partner depth
        self.L_iv.data = np.asarray(p.image, np.float32)
        self.L_iv.reset_contrast_limits()
        if self.w_plane.currentText() != name:
            self.w_plane.setCurrentText(name)
        if self.cur is not None and self.t.rows[self.cur]["plane"] != name:
            self.cur = None
        self.refresh()

    def refresh(self):
        rows = [self.t.rows[i] for i in self.t.plane_rows(self.plane.name)]
        yx = np.array([[r["iv_y_um"], r["iv_x_um"]] for r in rows]).reshape(
            -1, 2
        )
        self.L_ivp.data = yx
        if len(rows):
            self.L_ivp.border_color = [STATUS_COL[r["status"]] for r in rows]
            self.L_ivp.size = [
                16 if self.t.rows.index(r) == self.cur else 10 for r in rows
            ]
        idx, P = ex_near_plane(self.A, self.plane.z_um, self.E, self.slab)
        inside = np.all(
            (P[:, 1:] >= 0)
            & (P[:, 1:] <= np.array(self.plane.image.shape) * self.vox),
            axis=1,
        )
        idx, P = idx[inside], P[inside]  # only the plane's footprint
        used = {
            r["ex_cell_index"]
            for r in self.t.rows
            if r["status"] == "accepted" and r["ex_cell_index"] != ""
        }
        mine = self.t.rows[self.cur] if self.cur is not None else None
        pts, cols = (
            list(P[:, 1:]),
            ["lime" if k in used else "yellow" for k in idx],
        )
        if mine is not None and mine["ex_z_um"] != "":
            s = apply(
                np.linalg.inv(self.A),
                [[mine["ex_z_um"], mine["ex_y_um"], mine["ex_x_um"]]],
            )[0]
            pts.append(s[1:])
            cols.append("cyan")
        for L in (self.L_exp, self.L_exm):
            L.data = np.array(pts).reshape(-1, 2)
            if pts:
                L.border_color = cols
        self._fill_table(rows)

    def _fill_table(self, rows):
        from qtpy.QtGui import QColor
        from qtpy.QtWidgets import QTableWidgetItem

        tab = self.w_tab
        tab.setRowCount(len(rows))
        col = dict(
            candidate="black",
            unmatched="red",
            accepted="darkgreen",
            rejected="gray",
        )
        for k, r in enumerate(rows):
            d = "" if r["dist_um"] == "" else f"{r['dist_um']:.1f}"
            for c, val in enumerate(
                (str(r["cell_id"]), r["status"], d, r["source"])
            ):
                it = QTableWidgetItem(val)
                it.setForeground(QColor(col[r["status"]]))
                tab.setItem(k, c, it)
        tab.resizeColumnsToContents()
        if (
            self.cur is not None
            and self.t.rows[self.cur]["plane"] == self.plane.name
        ):
            tab.selectRow(self.t.plane_rows(self.plane.name).index(self.cur))
        n = {s: sum(r["status"] == s for r in rows) for s in STATUS_COL}
        if self.cur is None:
            cur = ""
        else:
            row = self.t.rows[self.cur]
            cur = f"current: cell {row['cell_id']} ({row['status']}). "
        mode = (
            f"armed: {self.mode} - click in tile "
            f"{'0' if self.mode == 'add' else '1 or 2'}. "
            if self.mode
            else ""
        )
        self.w_info.setText(
            mode + cur + ", ".join(f"{k} {v}" for k, v in n.items())
        )

    # ------------------------------------------------------------ actions
    def goto(self, i):
        r = self.t.rows[i]
        if r["plane"] != self.plane.name:
            self.cur = i
            self.set_plane(r["plane"])
        self.cur = i
        self.viewer.scene.camera.center = (r["iv_y_um"], r["iv_x_um"])
        self.refresh()

    def arm(self, mode):
        self.mode = mode
        self.refresh()

    def accept(self):
        if self.cur is None:
            return
        try:
            owner = self.t.accept(self.cur)
        except ValueError as e:
            self.w_info.setText(str(e))
            return
        if owner is not None:
            if not self.confirm(owner):
                self.refresh()
                return
            self.t.accept(self.cur, force=True)
        self.next_unreviewed()

    def reject(self):
        if self.cur is not None:
            self.t.reject(self.cur)
            self.next_unreviewed()

    def next_unreviewed(self):
        n = len(self.t.rows)
        start = -1 if self.cur is None else self.cur
        j = next(
            (
                k % n
                for k in range(start + 1, start + 1 + n)
                if self.t.rows[k % n]["status"] in ("candidate", "unmatched")
            ),
            None,
        )
        if j is not None:
            self.goto(j)
        else:
            self.refresh()

    def prev(self):
        if self.cur:
            self.goto(self.cur - 1)

    def on_click(self, tile, yx_um):
        """A click at plane-frame yx_um (um) in tile 0/1/2 while a mode is
        armed."""
        mode, self.mode = self.mode, None
        p, yx_um = self.plane, np.asarray(yx_um, float)
        if mode == "add" and tile == 0:
            self.cur = self.t.add_cell(p.name, *(yx_um / self.vox))
        elif mode == "partner" and tile in (1, 2) and self.cur is not None:
            k = snap(yx_um, self.A, p.z_um, self.E, self.slab, self.snap_um)
            if k is not None:
                ex_um, src = self.E[k], "snapped"
            else:
                py, px = np.clip(
                    np.rint(yx_um / self.vox).astype(int),
                    0,
                    np.array(p.image.shape) - 1,
                )
                off = self.offs[int(np.argmax(self.depth_stack[:, py, px]))]
                ex_um, src = (
                    apply(
                        self.A, [[p.z_um + off / depth_scale(self.A), *yx_um]]
                    )[0],
                    "manual",
                )
            owner = self.t.set_partner(self.cur, ex_um, ex_index=k, source=src)
            if owner is not None and self.confirm(owner):
                self.t.set_partner(
                    self.cur, ex_um, ex_index=k, source=src, force=True
                )
        self.refresh()


def figure(table, plane, tiles, voxel_yx_um, path, *, max_px=512):
    """PNG, 1x3 panels: mean image | ex on plane | ex MIP. tiles = [mean (ny,
    nx), plane (C, ny, nx), MIP (C, ny, nx)];
    ex panels are an RGB composite (ch0 green, ch1 magenta), each channel
    1-99.5 percentile-normalised; cells as rings
    coloured by status; lateral stride so each panel is <= max_px."""
    from matplotlib.figure import Figure

    def norm(a):
        lo, hi = np.percentile(a, [1, 99.5])
        return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

    def rgb(c):
        out = np.zeros((*c.shape[1:], 3))
        for k, ch in enumerate(c):
            out += norm(ch)[..., None] * ([0, 1, 0] if k == 0 else [1, 0, 1])
        return np.clip(out, 0, 1)

    mean, pl, mip = tiles
    s = max(1, int(np.ceil(max(mean.shape) / max_px)))
    vy, vx = voxel_yx_um
    ext = (0, mean.shape[1] * vx, mean.shape[0] * vy, 0)
    rows = [table.rows[i] for i in table.plane_rows(plane)]
    fig = Figure(figsize=(18, 6.4))
    axs = fig.subplots(1, 3)
    for ax, img, title in zip(
        axs,
        (
            norm(mean[::s, ::s].astype(np.float32)),
            rgb(pl[:, ::s, ::s]),
            rgb(mip[:, ::s, ::s]),
        ),
        ("in-vivo mean", "ex on plane", "ex slab MIP"),
    ):
        ax.imshow(img, cmap="gray", extent=ext)
        for st, c in STATUS_COL.items():
            yx = np.array(
                [
                    [r["iv_y_um"], r["iv_x_um"]]
                    for r in rows
                    if r["status"] == st
                ]
            ).reshape(-1, 2)
            ax.scatter(
                yx[:, 1],
                yx[:, 0],
                s=40,
                facecolors="none",
                edgecolors=c,
                linewidths=0.8,
                label=f"{st} {len(yx)}",
            )
        ax.set_title(title)
        ax.set_xlabel("x (um)")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{plane}: time-course review")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return Path(path)


def review(
    run,
    ex,
    *,
    verdict=None,
    slab_um=10.0,
    snap_um=4.0,
    radius_um=5.0,
    z_weight=0.5,
    csv_path=None,
    show=True,
) -> list:
    """Review run's time-course plane matches in napari; returns the table rows
    (dicts with FIELDS keys).

    ex: the ex Volume the run was made on, or a list of Volumes on that grid
    (one layer each, e.g. GFP and RFP); any
    array that supports slicing works as data (numpy, h5py dataset, dask), only
    the plane's box is read. verdict: index
    into run.verdicts (default: the best, if it passed). csv_path: default
    ``timecourse_review.csv`` next to the run's
    SUMMARY.md; an existing file is resumed. show=False: build and save the
    table only, no window. The grid and
    verdict are checked before any window opens."""
    vols = check_ex(run, ex)
    i = choose_verdict(run, verdict)
    path = (
        Path(run.summary_path).parent / "timecourse_review.csv"
        if csv_path is None
        else Path(csv_path)
    )
    table = ReviewTable(run, i, path, radius_um=radius_um, z_weight=z_weight)
    if show:
        import napari

        Reviewer(run, table, vols, slab_um=slab_um, snap_um=snap_um)
        napari.run()
    return table.rows
