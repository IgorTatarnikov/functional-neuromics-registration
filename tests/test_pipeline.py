"""nr.register (the documented entry point) on a synthetic pair stored last-slice-at-pia."""
import logging

import numpy as np
import pytest

import neuromics_registration as nr
from neuromics_registration.transform import apply


def test_register(gpu, tmp_path, caplog):
    s = nr.synth.make_pair(seed=4, render=True, rot_deg=200.0, keep=0.6, ex_extent_um=(260, 1400, 1400))
    prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="last_slice", mirror=False, rotation_deg=(190, 210),
                     lateral_scale=(0.74, 0.86), axial_factor=(0.8, 1.0), depth_window_um=(20.0, 60.0))
    iv = nr.Volume(s.iv.data[::-1], s.iv.voxel_um)  # as acquired: pia at the last slice
    kw = dict(top_k=1, planes_kw=dict(px_um=4.0), cache_dir=tmp_path / "cache",
              verifier_kw=dict(n_near=10, n_far=10, min_valid=5, min_valid_far=5))
    with caplog.at_level(logging.INFO, logger="neuromics_registration"):
        run = nr.register(iv, s.ex, None, prior, tmp_path / "run", **kw)
    assert set(run.hits) == {"cellfft", "patchncc"} and len(run.verdicts) == 2
    best = run.verdicts[0]  # passes first, best first
    c = s.iv_grid.centre_um
    assert best.status == "pass"
    assert np.linalg.norm(apply(best.refined_affine, [c])[0] - apply(s.truth, [c])[0]) < 10.0
    assert run.summary_path.exists() and set(run.timings) >= {"detect", "cellfft", "patchncc", "verify", "report"}
    log = caplog.text
    assert "poses" in log and "true in-vivo px" in log and "verified" in log
    assert list((tmp_path / "cache").glob("ex_cells_*.npy"))
    again = nr.register(iv, s.ex, None, prior, tmp_path / "run2", proposers=("cellfft",), **kw)  # cached ex cells
    assert np.array_equal(again.ex_cells, run.ex_cells) and set(again.hits) == {"cellfft"}

    nomask = nr.register(iv, s.ex, None, prior, tmp_path / "run3", proposers=("cellfft",), tissue_mask=False, **kw)
    assert nomask.verdicts[0].status == "pass"  # CellFFT + verifier on the entire ex stack
    with pytest.raises(ValueError, match="pia"):
        nr.register(iv, s.ex, None, prior, tmp_path / "run4", tissue_mask=False, **kw)  # PatchNCC needs the mask
