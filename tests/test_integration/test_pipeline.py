"""nr.register (the documented entry point) on a synthetic pair stored
last-slice-at-pia."""

import json
import logging

import numpy as np
import pytest

import neuromics_registration as nr
from neuromics_registration.transform import apply


def test_register(gpu, tmp_path, caplog):
    s = nr.synth.make_pair(
        seed=4,
        render=True,
        rot_deg=200.0,
        keep=0.6,
        ex_extent_um=(260, 1400, 1400),
    )
    prior = nr.Prior(
        ex_pia_side="z_max",
        iv_pia_side="last_slice",
        mirror=False,
        rotation_deg=(190, 210),
        lateral_scale=(0.74, 0.86),
        axial_factor=(0.8, 1.0),
        depth_window_um=(20.0, 60.0),
    )
    iv = nr.Volume(
        s.iv.data[::-1], s.iv.voxel_um
    )  # as acquired: pia at the last slice
    kw = dict(
        top_k=1,
        planes_kw=dict(px_um=4.0),
        cache_dir=tmp_path / "cache",
        verifier_kw=dict(n_near=10, n_far=10, min_valid=5, min_valid_far=5),
    )
    with caplog.at_level(logging.INFO, logger="neuromics_registration"):
        run = nr.register(iv, s.ex, None, prior, tmp_path / "run", **kw)
    assert set(run.hits) == {"cellfft", "patchncc"} and len(run.verdicts) == 2
    best = run.verdicts[0]  # passes first, best first
    c = s.iv_grid.centre_um
    assert best.status == "pass"
    assert (
        np.linalg.norm(
            apply(best.refined_affine, [c])[0] - apply(s.truth, [c])[0]
        )
        < 10.0
    )
    assert run.summary_path.exists() and set(run.timings) >= {
        "detect",
        "cellfft",
        "patchncc",
        "verify",
        "report",
    }
    log = caplog.text
    assert "poses" in log and "true in-vivo px" in log and "verified" in log
    assert list((tmp_path / "cache").glob("ex_cells_*.npy"))
    # time-course plane given as a slice index of the stack as acquired (pia
    # last): register flips it to the pose's z.
    # Shallow plane (25th percentile of cell depth), so a missed flip would put
    # it far from its ex cells.
    k = int(np.percentile(s.iv_cells[:, 0], 25) / s.iv.voxel_um[0])
    k_acq = iv.data.shape[0] - 1 - k
    again = nr.register(
        iv,
        s.ex,
        None,
        prior,
        tmp_path / "run2",
        proposers=("cellfft",),
        timecourse=[("tc", iv.data[k_acq], k_acq)],
        **kw,
    )  # cached ex cells
    assert np.array_equal(again.ex_cells, run.ex_cells) and set(
        again.hits
    ) == {"cellfft"}
    r = nr.load_run(tmp_path / "run2")  # register saves the run
    assert (
        r.timecourse[0].slice_index == k_acq
        and r.timecourse[0].z_um == k * s.iv.voxel_um[0]
    )
    assert len(r.timecourse[0].cells_yx_um) > 0 and r.ex_grid == s.ex.grid
    tc = json.loads((tmp_path / "run2/run.json").read_text())["timecourse"][
        "cellfft_0"
    ][0]
    assert (
        tc["z_um"] == k * s.iv.voxel_um[0]
        and tc["matched"] > tc["chance"] + 0.2
    ), tc
    with pytest.raises(ValueError, match="lateral shape"):
        nr.register(
            iv,
            s.ex,
            None,
            prior,
            tmp_path / "run5",
            proposers=("cellfft",),
            timecourse=[("bad", iv.data[k_acq][::2, ::2], k_acq)],
            **kw,
        )

    nomask = nr.register(
        iv,
        s.ex,
        None,
        prior,
        tmp_path / "run3",
        proposers=("cellfft",),
        tissue_mask=False,
        **kw,
    )
    assert (
        nomask.verdicts[0].status == "pass"
    )  # CellFFT + verifier on the entire ex stack
    with pytest.raises(ValueError, match="pia"):
        nr.register(
            iv, s.ex, None, prior, tmp_path / "run4", tissue_mask=False, **kw
        )  # PatchNCC needs the mask


def test_register_band_refine(gpu, tmp_path):
    """band_refine: hits are refined before the verifier; the proposer's affine
    / f are kept in params["band_refine"]."""
    s = nr.synth.make_pair(
        seed=4,
        render=True,
        rot_deg=200.0,
        keep=0.6,
        ex_extent_um=(260, 1400, 1400),
    )
    prior = nr.Prior(
        ex_pia_side="z_max",
        iv_pia_side="last_slice",
        mirror=False,
        rotation_deg=(190, 210),
        lateral_scale=(0.74, 0.86),
        axial_factor=(0.8, 1.0),
        depth_window_um=(20.0, 60.0),
    )
    iv = nr.Volume(s.iv.data[::-1], s.iv.voxel_um)
    run = nr.register(
        iv,
        s.ex,
        None,
        prior,
        tmp_path / "run",
        proposers=("cellfft",),
        top_k=1,
        cache_dir=tmp_path / "cache",
        band_refine=dict(dz_um=(24.0, 12.0), lat_um=15.0),
        verifier_kw=dict(n_near=10, n_far=10, min_valid=5, min_valid_far=5),
    )
    h = run.hits["cellfft"][0]
    br = h.params["band_refine"]
    assert {
        "ok",
        "median_ncc",
        "rounds",
        "f_proposer",
        "affine_proposer",
    } <= set(br) and "band_refine" in run.timings
    # wiring: the hit carries the refiner's result (the seed if every round was
    # rejected: this CellFFT hit already sits at
    # the optimum, so the guard may reject; recovery itself is pinned by
    # tests/test_bandrefine.py)
    accepted = any(not r.get("rejected") for r in br["rounds"])
    assert br["ok"] and accepted == (
        not np.allclose(h.affine, br["affine_proposer"])
    )
    c = s.iv_grid.centre_um

    def d(A):
        return np.linalg.norm(apply(A, [c])[0] - apply(s.truth, [c])[0])

    assert (
        d(h.affine) <= d(np.array(br["affine_proposer"])) + 2.0
        and d(h.affine) < 10.0
    )
    assert run.verdicts[0].status == "pass"
    h2 = nr.load_run(tmp_path / "run").hits["cellfft"][0]  # saved with the run
    assert h2.params["band_refine"]["f_proposer"] == br["f_proposer"]
