import numpy as np

from neuromics_registration.detect import exvivo_planes, invivo_bands, pia_surface
from neuromics_registration.prior import Prior
from neuromics_registration.propose.patchncc import PatchNCC
from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply


def _near(h, s, lat=15.0, rot=3.0):
    p = s.truth_params; c = apply(h.affine, [s.iv_grid.centre_um])[0]; t = apply(s.truth, [s.iv_grid.centre_um])[0]
    return h.params["mirror"] == p["mirror"] and np.hypot(*(c[1:] - t[1:])) < lat and abs(c[0] - t[0]) < lat \
        and abs((h.params["rot_deg"] - p["rot_deg"] + 180) % 360 - 180) < rot


def test_patchncc_finds_mirrored_truth(gpu):
    s = make_pair(seed=4, render=True, mirror=True, rot_deg=200.0, keep=0.6, ex_extent_um=(260, 600, 600))
    planes = exvivo_planes(s.ex, s.ex_tissue, pia_surface(s.ex_tissue, "z_max"), "z_max", px_um=4.0)
    prior = Prior(ex_pia_side="z_max", iv_pia_side="first_slice", mirror=None,
                  rotation_deg=(190, 210), lateral_scale=(0.74, 0.86), axial_factor=(0.8, 1.0))
    hits = PatchNCC(invivo_bands(s.iv, band_slices=30), planes, d0_um=(20, 70, 10)).propose(prior, top_k=5)
    assert any(_near(h, s) for h in hits)
    assert hits[0].params["mirror"] is True
