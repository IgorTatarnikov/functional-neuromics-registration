"""Headless review core (curation.py): plane resampling, snapping, the
ReviewTable and its CSV."""

import csv

import numpy as np
import pytest
from scipy import ndimage as ndi

from neuromics_registration import Grid, Hit, Run, Verdict, Volume
from neuromics_registration.curation import (
    FIELDS,
    ReviewTable,
    check_ex,
    choose_verdict,
    depth_scale,
    ex_near_plane,
    sample_plane,
    snap,
)
from neuromics_registration.pipeline import TimecoursePlane
from neuromics_registration.transform import apply, pose_to_affine

IV_GRID = Grid((20, 256, 256), (2.0, 1.0, 1.0))
EX_GRID = Grid((60, 300, 300), (2.0, 1.0, 1.0))
FREE_YX = np.array(
    [128.0, 40.0]
)  # no plane cell within 20 um: room for an off-plane blob


def _affine(centre_ex=(60.0, 150.0, 150.0)):
    return pose_to_affine(
        mirror=False,
        rot_deg=20.0,
        scale=0.9,
        f=0.8,
        depth_sign=1,
        centre_iv_um=np.array([0.0, 128, 128]),
        centre_ex_um=np.array(centre_ex),
    )


def _cells(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        p = rng.uniform(30, 226, 2)
        if np.linalg.norm(p - FREE_YX) > 20 and all(
            np.linalg.norm(p - q) > 15 for q in out
        ):
            out.append(p)
    return np.array(out)


def _run(tmp_path, n=40, status="pass", A=None):
    """Plane p10 (z 10 um) with n cells; the first half have an ex cell exactly
    at their mapped position (ex index i =
    cell i), plus 30 distractors 40 um deeper. Plane p20 has no cells."""
    A = _affine() if A is None else A
    yx = _cells(n)
    rng = np.random.default_rng(1)
    ex = np.r_[
        apply(A, np.c_[np.full(n // 2, 10.0), yx[: n // 2]]),
        apply(A, np.c_[np.full(30, 50.0), rng.uniform(30, 226, (30, 2))]),
    ]
    planes = [
        TimecoursePlane("p10", 5, 10.0, np.zeros((256, 256), np.uint16), yx),
        TimecoursePlane(
            "p20", 10, 20.0, np.zeros((256, 256), np.uint16), np.zeros((0, 2))
        ),
    ]
    v = Verdict(Hit(A, 1.0, "cellfft", 0), A, 1.0, status, [])
    return Run(
        {"cellfft": [v.hit]},
        [v],
        np.zeros((0, 3)),
        ex,
        {},
        tmp_path / "SUMMARY.md",
        iv_grid=IV_GRID,
        ex_grid=EX_GRID,
        soma_um=8.0,
        timecourse=planes,
    )


class _Sliced:
    """Array stand-in (like an h5py dataset): slicing only, every key recorded,
    no __array__."""

    def __init__(self, a):
        self.a, self.keys = a, []
        self.shape, self.dtype, self.ndim = a.shape, a.dtype, a.ndim

    def __getitem__(self, key):
        self.keys.append(key)
        return self.a[key]


def _render(points_ex_um):
    a = np.zeros(EX_GRID.shape, np.float32)
    for p in np.rint(np.asarray(points_ex_um) / EX_GRID.voxel_um).astype(int):
        a[tuple(p)] = 1.0
    a = ndi.gaussian_filter(a, 2.0)
    return (a / a.max() * 3000).astype(np.uint16)


def test_sample_plane_recovers_cells():
    A, yx = _affine(), _cells(30)
    ds = depth_scale(A)
    off = apply(
        A, [[10.0 + 6.0 / ds, *FREE_YX]]
    )  # one blob 6 ex um below the plane
    data = _Sliced(
        _render(np.r_[apply(A, np.c_[np.full(len(yx), 10.0), yx]), off])
    )
    ex = Volume(data, EX_GRID.voxel_um)
    t = sample_plane(ex, A, 10.0, (256, 256), (1.0, 1.0))[0]
    on = t[np.rint(yx[:, 0]).astype(int), np.rint(yx[:, 1]).astype(int)]
    assert t.dtype == np.float32 and on.mean() > 5 * np.median(t)
    assert data.keys and all(
        isinstance(s, slice) for k in data.keys for s in k
    )
    assert all(
        np.prod([s.stop - s.start for s in k]) < np.prod(EX_GRID.shape)
        for k in data.keys
    )
    offs = np.arange(-10, 11, 2.0)
    stack = sample_plane(ex, A, 10.0, (256, 256), (1.0, 1.0), offsets_um=offs)
    assert stack.shape == (len(offs), 256, 256)
    assert (
        abs(offs[np.argmax(stack[:, int(FREE_YX[0]), int(FREE_YX[1])])] - 6.0)
        <= 2.0
    )
    # half the footprint outside the volume (ex y < 0): zeros there, no error,
    # no wrap-around
    A2 = _affine((60.0, 20.0, 150.0))
    out = sample_plane(ex, A2, 10.0, (256, 256), (1.0, 1.0))[0]
    ey = apply(
        A2,
        np.c_[
            np.full(256 * 256, 10.0),
            np.mgrid[:256, :256].reshape(2, -1).T.astype(float),
        ],
    )[:, 1].reshape(256, 256)
    assert np.all(out[ey < -2] == 0) and out[ey > 2].max() > 0


def test_ex_near_plane_and_snap():
    A, yx = _affine(), _cells(10)
    ds = depth_scale(A)
    E = np.r_[
        apply(A, np.c_[np.full(10, 10.0), yx]),
        apply(A, [[10.0 + 15.0 / ds, *FREE_YX]]),
    ]
    idx, P = ex_near_plane(A, 10.0, E, 10.0)
    assert (
        list(idx) == list(range(10))
        and np.allclose(P[:, 0], 0, atol=1e-9)
        and np.allclose(P[:, 1:], yx)
    )
    assert snap(yx[3] + [2.0, 0.0], A, 10.0, E, 10.0, 4.0) == 3
    assert snap(yx[3] + [10.0, 0.0], A, 10.0, E, 10.0, 4.0) is None
    assert (
        snap(FREE_YX, A, 10.0, E, 10.0, 4.0) is None
    )  # 15 um off-plane, slab +-10
    assert snap(FREE_YX, A, 10.0, E, 20.0, 4.0) == 10


def test_table_initial_and_empty_plane(tmp_path):
    run = _run(tmp_path)
    t = ReviewTable(run, 0, tmp_path / "review.csv")
    p10 = t.plane_rows("p10")
    assert len(p10) == 40 and t.plane_rows("p20") == []
    for i in p10[:20]:
        r = t.rows[i]
        assert (r["status"], r["partner_source"], r["ex_cell_index"]) == (
            "candidate",
            "auto",
            r["cell_id"],
        )
        assert (
            np.isclose(r["dist_um"], 0.0, atol=1e-6)
            and r["slice_index"] == 5
            and r["source"] == "detected"
        )
        assert np.isclose(r["ex_z_vox"], r["ex_z_um"] / 2.0)
    assert all(
        t.rows[i]["status"] == "unmatched" and t.rows[i]["ex_z_um"] == ""
        for i in p10[20:]
    )
    r = t.rows[p10[7]]
    assert (
        np.isclose(r["iv_y_px"], run.timecourse[0].cells_yx_um[7, 0])
        and r["iv_z_um"] == 10.0
    )
    j = t.add_cell("p20", 5.0, 5.0)
    assert (
        t.rows[j]["cell_id"],
        t.rows[j]["source"],
        t.rows[j]["status"],
    ) == (0, "added", "unmatched")
    with open(tmp_path / "review.csv") as f:
        assert next(csv.reader(f)) == FIELDS


def test_decisions_persist(tmp_path):
    run, path = _run(tmp_path), tmp_path / "review.csv"
    t = ReviewTable(run, 0, path)
    t.accept(0)
    t.reject(1)
    t.accept(3)
    with pytest.raises(ValueError, match="no partner"):
        t.accept(30)  # unmatched: nothing to accept
    t.set_partner(25, [70.0, 150.0, 150.0], ex_index=None, source="manual")
    j = t.add_cell("p10", 50.0, 60.0)
    assert t.rows[j]["cell_id"] == 40
    assert (
        t.set_partner(j, run.ex_cells[3], ex_index=3, source="snapped") == 3
    )  # ex cell 3 is row 3's accepted partner
    assert t.rows[j]["status"] == "unmatched" and t.rows[j]["ex_z_um"] == ""
    assert (
        t.set_partner(
            j, run.ex_cells[3], ex_index=3, source="snapped", force=True
        )
        is None
    )
    assert (
        t.rows[3]["shared_partner"] is True
        and t.rows[j]["shared_partner"] is True
    )
    assert [t.rows[i]["status"] for i in (0, 1, 3, 25, j)] == [
        "accepted",
        "rejected",
        "accepted",
        "accepted",
        "accepted",
    ]
    assert (
        t.rows[1]["ex_cell_index"] == 1
    )  # reject keeps the auto partner for the record
    assert (
        t.rows[25]["partner_source"] == "manual"
        and t.rows[25]["ex_cell_index"] == ""
    )
    assert t.rows[0]["reviewed_at"] and t.rows[2]["reviewed_at"] == ""
    t2 = ReviewTable(run, 0, path)
    assert t2.rows == t.rows
    assert not path.with_suffix(".tmp").exists()


def test_guards(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(ValueError, match="ex grid"):
        check_ex(
            run, Volume(np.zeros((60, 300, 299), np.uint16), EX_GRID.voxel_um)
        )
    assert (
        len(
            check_ex(
                run,
                Volume(np.zeros(EX_GRID.shape, np.uint16), EX_GRID.voxel_um),
            )
        )
        == 1
    )
    assert choose_verdict(run, None) == 0
    with pytest.raises(ValueError, match="verdict="):
        choose_verdict(_run(tmp_path, status="fail"), None)
    assert choose_verdict(_run(tmp_path, status="fail"), 0) == 0
    ReviewTable(run, 0, tmp_path / "review.csv").accept(0)
    with pytest.raises(ValueError, match="different pose"):
        ReviewTable(
            _run(tmp_path, A=_affine((60.0, 155.0, 150.0))),
            0,
            tmp_path / "review.csv",
        )


def test_accept_checks_shared_partner(tmp_path):
    """Accepting a candidate whose ex cell another row already holds asks first
    (returns the owner), like set_partner."""
    run = _run(tmp_path)
    t = ReviewTable(run, 0, tmp_path / "review.csv")
    j = t.plane_rows("p10")[-1]  # unmatched
    assert (
        t.set_partner(j, run.ex_cells[3], ex_index=3, source="snapped") is None
    )  # row 3 only a candidate
    assert t.accept(3) == j and t.rows[3]["status"] == "candidate"
    assert t.accept(3, force=True) is None
    assert (
        t.rows[3]["status"] == "accepted"
        and t.rows[3]["shared_partner"] is True
        and t.rows[j]["shared_partner"] is True
    )


def test_shared_flag_follows_the_rows(tmp_path):
    """shared_partner is True exactly while two accepted rows hold the same ex
    cell."""
    run = _run(tmp_path)
    t = ReviewTable(run, 0, tmp_path / "review.csv")
    a, b, c = t.plane_rows("p10")[-3:]
    t.accept(3)
    t.set_partner(a, run.ex_cells[3], ex_index=3, source="snapped", force=True)
    t.set_partner(b, run.ex_cells[3], ex_index=3, source="snapped", force=True)
    assert all(
        t.rows[i]["shared_partner"] for i in (3, a, b)
    )  # every holder flagged, not only the first owner
    t.set_partner(b, [70.0, 150.0, 150.0], ex_index=None, source="manual")
    t.reject(a)
    assert not any(t.rows[i]["shared_partner"] for i in (3, a, b, c))
    assert not any(
        r["shared_partner"]
        for r in ReviewTable(run, 0, tmp_path / "review.csv").rows
    )


def test_resume_checks_review_parameters(tmp_path):
    run = _run(tmp_path)
    ReviewTable(run, 0, tmp_path / "review.csv").accept(0)
    with pytest.raises(ValueError, match="radius_um"):
        ReviewTable(run, 0, tmp_path / "review.csv", radius_um=3.0)
    with pytest.raises(ValueError, match="cells"):
        ReviewTable(
            _run(tmp_path, n=38), 0, tmp_path / "review.csv"
        )  # same pose, other detections


def test_sidecar_written_before_csv(tmp_path, monkeypatch):
    """A crash after the first write still leaves a resumable pair (sidecar
    first, then the CSV)."""
    import neuromics_registration.curation as cu

    run, path = _run(tmp_path), tmp_path / "review.csv"
    real, calls = cu._atomic_write, []

    def flaky(p, write):
        calls.append(p)
        if len(calls) == 2:
            raise OSError("crash")
        real(p, write)

    monkeypatch.setattr(cu, "_atomic_write", flaky)
    with pytest.raises(OSError):
        ReviewTable(run, 0, path)
    monkeypatch.setattr(cu, "_atomic_write", real)
    assert ReviewTable(run, 0, path).rows[0]["status"] == "candidate"


def test_check_ex_rejects_4d_and_missing_grid(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(ValueError, match="3D"):
        check_ex(
            run,
            Volume(np.zeros((2, *EX_GRID.shape), np.uint16), EX_GRID.voxel_um),
        )  # (C, Z, Y, X)
    run.ex_grid = None
    with pytest.raises(ValueError, match="ex_grid"):
        check_ex(
            run, Volume(np.zeros(EX_GRID.shape, np.uint16), EX_GRID.voxel_um)
        )
