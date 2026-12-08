"""In-vivo -> ex-vivo volume registration. Affine convention: 4x4 maps in-vivo um (z = depth below slice 0, y, x)
to ex um (z, y, x) of the ex array as stored.

    import logging
    import neuromics_registration as nr
    logging.basicConfig(level=logging.INFO)                                     # stage progress and pose counts

    prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="first_slice", mirror=False, rotation_deg=(170, 210),
                     lateral_scale=(0.92, 1.15), axial_factor=(0.30, 0.55))     # narrow ranges: minutes, not hours
    iv = nr.io.read_tiff("green.tiff", voxel_um=(2.0, 0.75, 0.75))              # declared voxel, see Prior
    ch = nr.io.read_nd2("20x.nd2", channels=(0, 1), bin_xy=4)                   # one pass: DAPI 0, EGFP 1
    run = nr.register(iv, ch[1], ch[0], prior, "derivatives/<dataset>/run1", cache_dir="derivatives/<dataset>/cache",
                      verifier_kw=dict(min_margin=1.5))
    for v in run.verdicts:                                                      # passed first, best first
        print(v.summary())                                                      # 'cellfft #0 pass z 28.7 margin 7.00x ...'

The stages nr.register chains, for a custom chain (pipeline.py is the reference wiring):

    iv = nr.io.orient_invivo(iv, prior); iv_valid = nr.preprocess.invivo_mask(iv); iv = nr.preprocess.positive(iv)
    ex_tissue = nr.detect.tissue_mask(ex_background)
    iv_cells, _ = nr.detect.cells(iv, mask=iv_valid); ex_cells, _ = nr.detect.cells(ex, mask=ex_tissue)
    hits_cells = nr.propose.CellFFT(iv_cells, iv.grid, ex_cells, ex.grid).propose(prior, top_k=5)
    planes = nr.detect.exvivo_planes(ex, ex_tissue, prior)
    hits_ncc = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), planes).propose(prior, top_k=5)
    br = nr.validate.BandRefiner(iv, ex, iv_valid=iv_valid)                    # optional (register(band_refine=True)):
    for h in hits_cells + hits_ncc: h.affine = br.refine(h.affine).affine       # image-NCC depth-axis refinement, no cells
    verdicts = nr.validate.DescentVerifier(iv_cells, iv.grid, ex_cells, ex_tissue).verify(hits_cells + hits_ncc, prior)
    nr.qc.report(verdicts, iv, ex, out_dir, prior=prior, hits_by_proposer={"cellfft": hits_cells, "patchncc": hits_ncc})

Comparing with a known pose: nr.transform.pose_distance(A, B, iv.grid) -> (median, max) um; nr.transform.reframe for
another declared voxel or a cropped stack. Pinned by tests/test_pipeline.py on a synthetic pair.
"""
from . import curation, detect, io, preprocess, propose, qc, synth, transform, validate
from .io import Grid, Volume
from .curation import review
from .pipeline import Run, TimecoursePlane, load_run, register, save_run
from .prior import Prior
from .propose.base import Hit
from .validate.base import Verdict

__all__ = ["io", "detect", "propose", "validate", "qc", "synth", "transform", "register", "Run", "Prior", "Volume", "Grid",
           "Hit", "Verdict", "save_run", "load_run", "TimecoursePlane", "review", "curation"]
