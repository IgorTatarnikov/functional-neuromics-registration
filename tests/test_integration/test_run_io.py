"""Run export / import (save_run / load_run): everything review needs survives
a round trip."""

from pathlib import Path

import numpy as np

from neuromics_registration import (
    Grid,
    Hit,
    Prior,
    Run,
    Verdict,
    load_run,
    save_run,
)
from neuromics_registration.pipeline import TimecoursePlane
from neuromics_registration.validate.base import NullResult


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    A, A2 = np.eye(4), np.eye(4)
    A[:3, 3] = [1, 2, 3]
    A2[:3, :3] = rng.normal(size=(3, 3))
    hit = Hit(
        affine=A,
        score=3.0,
        proposer="cellfft",
        rank=0,
        params=dict(rot_deg=10.0, centre_ex_um=np.array([1.0, 2, 3])),
    )
    v = Verdict(
        hit,
        refined_affine=A2,
        refined_score=5.0,
        status="pass",
        nulls=[NullResult("far", A, A2, 1.0, 3.0, 2.0, 0.9, True)],
        notes=["x"],
    )
    prior = Prior(
        ex_pia_side="z_max",
        iv_pia_side="last_slice",
        rotation_deg=(10, 20),
        tilts=((0.0, 0.0), (2.0, 0.0)),
    )
    planes = [
        TimecoursePlane(
            "p3",
            3,
            34.0,
            rng.integers(0, 4000, (16, 16)).astype(np.uint16),
            rng.uniform(0, 16, (5, 2)),
        ),
        TimecoursePlane(
            "p7",
            7,
            26.0,
            rng.integers(0, 4000, (16, 16)).astype(np.uint16),
            np.zeros((0, 2)),
        ),
    ]
    run = Run(
        hits={"cellfft": [hit]},
        verdicts=[v],
        iv_cells=rng.normal(size=(9, 3)),
        ex_cells=rng.normal(size=(11, 3)),
        timings={"detect": 1.5},
        summary_path=tmp_path / "SUMMARY.md",
        prior=prior,
        iv_grid=Grid((10, 16, 16), (2.0, 1.0, 1.0)),
        ex_grid=Grid((40, 50, 60), (2.0, 0.5, 0.5)),
        soma_um=8.0,
        timecourse=planes,
    )
    assert save_run(run, tmp_path) == tmp_path / "run_export.json"
    r2 = load_run(tmp_path)

    assert np.array_equal(
        r2.verdicts[0].refined_affine, A2
    ) and np.array_equal(r2.hits["cellfft"][0].affine, A)
    assert np.array_equal(r2.iv_cells, run.iv_cells) and np.array_equal(
        r2.ex_cells, run.ex_cells
    )
    for p, q in zip(run.timecourse, r2.timecourse, strict=True):
        assert np.array_equal(p.image, q.image) and q.image.dtype == np.uint16
        assert (
            np.array_equal(p.cells_yx_um, q.cells_yx_um)
            and q.cells_yx_um.shape[1] == 2
        )
        assert (q.name, q.slice_index, q.z_um) == (
            p.name,
            p.slice_index,
            p.z_um,
        )
    assert r2.timecourse[1].cells_yx_um.shape == (0, 2)
    assert (
        r2.prior == run.prior
        and r2.iv_grid == run.iv_grid
        and r2.ex_grid == run.ex_grid
    )
    assert (
        r2.verdicts[0].status == "pass"
        and r2.verdicts[0].margin == run.verdicts[0].margin
    )
    assert (
        r2.verdicts[0].notes == ["x"]
        and r2.hits["cellfft"][0].params["rot_deg"] == 10.0
    )
    assert r2.soma_um == 8.0 and r2.timings == {"detect": 1.5}
    assert r2.summary_path == run.summary_path


def test_load_run_relative_summary(tmp_path):
    """The export is relocatable: summary_path is stored relative to the run
    directory."""
    run = Run(
        {},
        [],
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        {},
        tmp_path / "a" / "SUMMARY.md",
    )
    save_run(run, tmp_path / "a")
    (tmp_path / "a").rename(tmp_path / "b")
    r2 = load_run(tmp_path / "b")
    assert (
        r2.summary_path == tmp_path / "b" / "SUMMARY.md"
        and r2.timecourse == []
        and r2.prior is None
    )
    assert isinstance(r2.summary_path, Path)
