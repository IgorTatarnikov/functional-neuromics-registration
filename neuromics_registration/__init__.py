"""In-vivo -> ex-vivo volume registration. Affine convention: 4x4 maps in-vivo um (z = depth below slice 0, y, x)
to ex um (z, y, x) of the ex array as stored.

    import neuromics_registration as nr

    prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="first_slice",
                     lateral_scale=(0.55, 0.97), axial_factor=(0.6, 1.05), mirror=None)
    iv = nr.io.read_tiff("green.tiff", voxel_um=(2.0, 0.75, 0.75))              # (z, y, x) in um
    iv = nr.io.orient_invivo(iv, prior.iv_pia_side)                             # slice 0 nearest the pia
    iv_valid = nr.preprocess.invivo_mask(iv)                                    # motion-correction padding off
    iv = nr.preprocess.positive(iv)                                             # int16 -> min 1
    ex = nr.io.read_nd2("20x.nd2", channel=1, bin_xy=4)
    ex_background = nr.io.read_nd2("20x.nd2", channel=0, bin_xy=4)

    ex_tissue = nr.detect.tissue_mask(ex_background)                            # bool Volume on ex's grid
    iv_cells, _ = nr.detect.cells(iv, soma_um=8.0, mask=iv_valid)
    ex_cells, _ = nr.detect.cells(ex, soma_um=8.0, mask=ex_tissue)

    hits_cells = nr.propose.CellFFT(iv_cells, iv.grid, ex_cells, ex.grid).propose(prior, top_k=20)
    pia = nr.detect.pia_surface(ex_tissue, prior.ex_pia_side)
    planes = nr.detect.exvivo_planes(ex, ex_tissue, pia, prior.ex_pia_side)
    hits_ncc = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), planes).propose(prior, top_k=20)

    verdicts = nr.validate.LocalScanVerifier(iv_cells, iv.grid, ex_cells, ex_tissue).verify(hits_cells + hits_ncc, prior)
    nr.qc.report(verdicts, iv, ex, "derivatives/<dataset>/neuromics_run1", prior=prior,
                 hits_by_proposer={"cellfft": hits_cells, "patchncc": hits_ncc})

Pinned by tests/test_pipeline.py on a synthetic pair.
"""
from . import detect, io, preprocess, propose, qc, synth, validate
from .io import Grid, Volume
from .prior import Prior
from .propose.base import Hit
from .validate.base import Verdict

__all__ = ["io", "detect", "propose", "validate", "qc", "synth", "Prior", "Volume", "Grid", "Hit", "Verdict"]
