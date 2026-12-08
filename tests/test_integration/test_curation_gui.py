"""The napari review window (curation.Reviewer) and the nr.review entry point,
headless (offscreen Qt)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import neuromics_registration as nr
from neuromics_registration import Volume
from neuromics_registration import curation as cu
from neuromics_registration.transform import apply
from tests.test_unit.test_curation import EX_GRID, FREE_YX, _render, _run


@pytest.fixture
def viewer_ok():
    napari = pytest.importorskip("napari")
    try:
        napari.Viewer(show=False).close()
    except Exception as e:  # no usable Qt platform
        pytest.skip(f"napari viewer unavailable: {e}")


def _ex(run):
    """The plane's cells rendered at the pose, plus one blob 8 ex um off the
    plane (so the slab width matters)."""
    p = run.timecourse[0]
    A = run.verdicts[0].refined_affine
    off = apply(A, [[p.z_um + 8.0 / cu.depth_scale(A), *FREE_YX]])
    return Volume(
        _render(
            np.r_[
                apply(
                    A,
                    np.c_[np.full(len(p.cells_yx_um), p.z_um), p.cells_yx_um],
                ),
                off,
            ]
        ),
        EX_GRID.voxel_um,
    )


def test_reviewer_wiring(tmp_path, viewer_ok):
    run = _run(tmp_path)
    ex = _ex(run)
    t = cu.ReviewTable(run, 0, tmp_path / "review.csv")
    R = cu.Reviewer(run, t, [ex, ex], show=False)
    try:
        assert (
            len({len(g) for g in R.tiles}) == 1
        )  # grid.stride needs equal layer counts per tile
        assert [L.name for L in R.viewer.layers] == [
            L.name for g in R.tiles for L in g
        ]
        R.goto(4)
        assert np.allclose(
            R.viewer.scene.camera.center[-2:],
            (t.rows[4]["iv_y_um"], t.rows[4]["iv_x_um"]),
        )
        r = t.rows[4]
        s = apply(
            np.linalg.inv(R.A), [[r["ex_z_um"], r["ex_y_um"], r["ex_x_um"]]]
        )[0]
        R.arm("partner")
        R.on_click(1, s[1:] + [1.0, 0.0])
        assert (
            t.rows[4]["status"] == "accepted"
            and t.rows[4]["partner_source"] == "snapped"
        )
        R.on_click(1, s[1:])  # not armed any more: nothing happens
        assert t.rows[4]["reviewed_at"] and len(t.rows) == 40
        R.arm("add")
        R.on_click(0, (200.0, 30.0))
        j = R.cur
        assert len(t.rows) == 41 and t.rows[j]["source"] == "added"
        R.arm("partner")
        R.on_click(
            2, (200.0, 30.0)
        )  # no ex detection there: a manual point at the slab depth
        assert (
            t.rows[j]["status"] == "accepted"
            and t.rows[j]["partner_source"] == "manual"
        )
        before = R.L_mip[0].data.copy()
        R.set_slab(4.0)
        assert len(R.offs) == 5 and not np.array_equal(before, R.L_mip[0].data)
        R.set_plane("p20")  # empty plane: no rows, no error
        assert len(R.L_ivp.data) == 0
        f = cu.figure(
            t,
            "p10",
            [
                run.timecourse[0].image,
                np.zeros((2, 256, 256)),
                np.ones((2, 256, 256)),
            ],
            R.vox,
            tmp_path / "p10.png",
        )
        assert f.exists() and f.stat().st_size > 0
    finally:
        R.viewer.close()


def test_review_entry_point(tmp_path, viewer_ok):
    run = _run(tmp_path)
    rows = nr.review(run, [_ex(run)], show=False)
    assert (
        len(rows) == 40 and (tmp_path / "timecourse_review.csv").exists()
    )  # default: next to the run's report
    with pytest.raises(ValueError, match="ex grid"):
        nr.review(
            run,
            Volume(np.zeros((60, 300, 299), np.uint16), EX_GRID.voxel_um),
            show=False,
        )
    with pytest.raises(ValueError, match="verdict="):
        nr.review(
            _run(tmp_path, status="fail"),
            [_ex(run)],
            show=False,
            csv_path=tmp_path / "x.csv",
        )


def test_keys_reach_the_reviewer(tmp_path, viewer_ok):
    """y/x/p/a must work whichever layer is active (napari's Image layer binds
    Y/X, Points binds P/A)."""
    run = _run(tmp_path)
    t = cu.ReviewTable(run, 0, tmp_path / "review.csv")
    R = cu.Reviewer(run, t, [_ex(run)], slab_um=4.0, show=False)
    try:
        assert (
            R.w_slab.value() == 4.0 and len(R.offs) == 5
        )  # the dock shows the slab in use
        press = R.viewer.window._qt_viewer._key_map_handler.press_key
        R.goto(0)
        press("y")
        assert (
            t.rows[0]["status"] == "accepted" and R.cur != 0
        )  # accepted, moved to the next unreviewed
        R.viewer.layers.selection.active = R.L_ivp  # a Points layer
        R.goto(1)
        press("x")
        assert t.rows[1]["status"] == "rejected"
        press("p")
        assert R.mode == "partner"
        R.viewer.layers.selection.active = R.L_exp
        press("a")
        assert R.mode == "add"
    finally:
        R.viewer.close()


def test_gui_accept_asks_before_sharing(tmp_path, viewer_ok):
    run = _run(tmp_path)
    t = cu.ReviewTable(run, 0, tmp_path / "review.csv")
    R = cu.Reviewer(run, t, [_ex(run)], show=False)
    try:
        j = t.plane_rows("p10")[-1]
        t.set_partner(j, run.ex_cells[3], ex_index=3, source="snapped")
        asked = []
        R.confirm = lambda owner: asked.append(owner) or False
        R.goto(3)
        R.accept()
        assert asked == [j] and t.rows[3]["status"] == "candidate"
        R.confirm = lambda owner: True
        R.goto(3)
        R.accept()
        assert (
            t.rows[3]["status"] == "accepted"
            and t.rows[3]["shared_partner"] is True
        )
    finally:
        R.viewer.close()
