"""The neuromics_registration docstring usage, run on a synthetic pair stored last-slice-at-pia."""
import numpy as np

import neuromics_registration as nr
from neuromics_registration.transform import apply


def test_documented_pipeline(gpu, tmp_path):
    s = nr.synth.make_pair(seed=4, render=True, rot_deg=200.0, keep=0.6, ex_extent_um=(260, 1400, 1400))
    prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="last_slice", mirror=False,
                     rotation_deg=(190, 210), lateral_scale=(0.74, 0.86), axial_factor=(0.8, 1.0))
    iv = nr.io.orient_invivo(nr.Volume(s.iv.data[::-1], s.iv.voxel_um), prior.iv_pia_side)
    iv_valid = nr.preprocess.invivo_mask(iv)
    iv = nr.preprocess.positive(iv)
    ex = s.ex

    ex_tissue = nr.detect.tissue_mask(ex)
    iv_cells, _ = nr.detect.cells(iv, soma_um=8.0, mask=iv_valid)
    ex_cells, _ = nr.detect.cells(ex, soma_um=8.0, mask=ex_tissue)

    hits_cells = nr.propose.CellFFT(iv_cells, iv.grid, ex_cells, ex.grid).propose(prior, top_k=1)
    pia = nr.detect.pia_surface(ex_tissue, prior.ex_pia_side)
    planes = nr.detect.exvivo_planes(ex, ex_tissue, pia, prior.ex_pia_side, px_um=4.0)
    hits_ncc = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), planes, d0_um=(20, 70, 10)).propose(prior, top_k=1)

    verdicts = nr.validate.LocalScanVerifier(iv_cells, iv.grid, ex_cells, ex_tissue, n_near=10, n_far=10,
                                             min_valid=5, min_valid_far=5).verify(hits_cells + hits_ncc, prior)
    out = nr.qc.report(verdicts, iv, ex, tmp_path / "run", prior=prior,
                       hits_by_proposer={"cellfft": hits_cells, "patchncc": hits_ncc})

    c = s.iv_grid.centre_um
    best = max(verdicts, key=lambda v: v.refined_score)
    assert best.status == "pass"
    assert np.linalg.norm(apply(best.refined_affine, [c])[0] - apply(s.truth, [c])[0]) < 10.0
    assert out.exists()
