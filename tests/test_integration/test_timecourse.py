import numpy as np

from neuromics_registration.qc import timecourse_match
from neuromics_registration.transform import apply, pose_to_affine


def test_timecourse_match_uses_plane_depth():
    """Ex partners exist only for the plane at z 40: that plane matches ~all,
    the same image placed at z 100 matches
    none, and the rotated chance control stays low."""
    rng = np.random.default_rng(0)
    vy = 1.0
    yx = rng.uniform(30, 220, (60, 2))
    yx = yx[
        np.all(
            np.linalg.norm(yx[:, None] - yx[None], axis=2)
            + np.eye(len(yx)) * 99
            > 15,
            1,
        )
    ]  # separated somata
    yy, xx = np.mgrid[:256, :256] * vy
    img = 10 + sum(
        100 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 3.0**2))
        for y, x in yx
    )
    A = pose_to_affine(
        mirror=False,
        rot_deg=20.0,
        scale=0.9,
        f=0.8,
        depth_sign=1,
        centre_iv_um=np.array([0, 128, 128]),
        centre_ex_um=np.array([200.0, 300.0, 300.0]),
    )
    ex = apply(A, np.c_[np.full(len(yx), 40.0), yx])
    rows = timecourse_match(
        [("p40", img, 40.0), ("p100", img, 100.0)], A, ex, voxel_yx_um=(vy, vy)
    )
    by = {r["plane"]: r for r in rows}
    assert by["p40"]["n_cells"] >= 0.9 * len(yx)
    assert by["p40"]["matched"] >= 0.9 and by["p40"]["chance"] <= 0.15
    assert by["p100"]["matched"] == 0.0
    assert by["all"]["n_cells"] == by["p40"]["n_cells"] + by["p100"]["n_cells"]


def test_report_timecourse_section(tmp_path):
    """The rendered synthetic pair at its true pose: a slice of the in-vivo
    stack used as a time-course plane is matched
    well above chance, and the report carries the table and the figure."""
    import json

    from neuromics_registration.prior import Prior
    from neuromics_registration.propose.base import Hit
    from neuromics_registration.qc import report
    from neuromics_registration.synth import make_pair
    from neuromics_registration.validate.base import Verdict

    s = make_pair(seed=7, render=True, ex_extent_um=(200, 400, 400))
    h = Hit(affine=s.truth, score=1.0, proposer="cellfft", params={})
    v = Verdict(
        hit=h,
        refined_affine=s.truth,
        refined_score=9.0,
        status="pass",
        nulls=[],
        notes=[],
    )
    k = int(np.median(s.iv_cells[:, 0]) / s.iv.voxel_um[0])
    p = report(
        [v],
        s.iv,
        s.ex,
        tmp_path,
        prior=Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        hits_by_proposer={"cellfft": [h]},
        timecourse=[("mid", s.iv.data[k], k * s.iv.voxel_um[0])],
        ex_cells=s.ex_cells,
    )
    assert (
        "Time-course planes" in p.read_text()
        and (tmp_path / "03_timecourse_cellfft_0.png").exists()
    )
    mid = json.loads((tmp_path / "run.json").read_text())["timecourse"][
        "cellfft_0"
    ][0]
    assert mid["n_cells"] > 0 and mid["matched"] > mid["chance"] + 0.2, mid
