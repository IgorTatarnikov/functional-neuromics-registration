"""In-vivo -> ex-vivo volume registration. Affine convention: 4x4 maps in-vivo um (z = depth below slice 0, y, x)
to ex um (z, y, x) of the ex array as stored.

    import neuromics_registration as nr

    iv = nr.io.read_tiff("green.tiff", voxel_um=(2.0, 0.75, 0.75))              # (z, y, x) in um
    ex = nr.io.read_nd2("20x.nd2", channel=1, bin_xy=4)
    prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="first_slice",
                     lateral_scale=(0.55, 0.97), axial_factor=(0.6, 1.05), mirror=None)

    ex_tissue = nr.detect.tissue_mask(ex_background)
    iv_cells = nr.detect.cells(iv, soma_um=8.0)
    ex_cells = nr.detect.cells(ex, soma_um=8.0, mask=ex_tissue)

    hits_cells = nr.propose.CellFFT(iv_cells, ex_cells, ex_tissue).propose(prior, top_k=20)
    hits_ncc = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), nr.detect.exvivo_planes(ex, ex_tissue, ...)).propose(prior, top_k=20)

    verdicts = nr.validate.LocalScanVerifier(iv_cells, iv.grid, ex_cells, ex_tissue).verify(hits_cells + hits_ncc, prior)
    nr.qc.report(verdicts, iv, ex, "derivatives/<dataset>/neuromics_run1", prior=prior,
                 hits_by_proposer={"cellfft": hits_cells, "patchncc": hits_ncc})
"""
from . import detect, io, propose, qc, synth, validate
from .io import Grid, Volume
from .prior import Prior
from .propose.base import Hit
from .validate.base import Verdict

__all__ = ["io", "detect", "propose", "validate", "qc", "synth", "Prior", "Volume", "Grid", "Hit", "Verdict"]
