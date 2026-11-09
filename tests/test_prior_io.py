import numpy as np
import pytest

from neuromics_registration.io import from_array, orient_invivo
from neuromics_registration.prior import Prior


def test_prior_requires_valid_pia():
    with pytest.raises(ValueError, match="ex_pia_side"): Prior(ex_pia_side="top", iv_pia_side="first_slice")
    with pytest.raises(TypeError): Prior(ex_pia_side="z_max")          # iv_pia_side has no default


def test_prior_grids():
    p = Prior(ex_pia_side="z_max", iv_pia_side="first_slice", lateral_scale=(0.7, 0.9), axial_factor=(0.6, 1.05))
    assert p.depth_sign == -1 and p.mirrors() == [False, True]
    assert p.rotations(2.0)[-1] == 358.0 and len(p.rotations(2.0)) == 180
    s = p.lateral_scales(1.05); assert s[0] == 0.7 and abs(s[-1] - 0.9) < 1e-9
    np.testing.assert_allclose(p.axial_factors(0.15), [0.6, 0.75, 0.9, 1.05])


def test_orient_invivo_flips_last_slice():
    v = from_array(np.arange(4)[:, None, None] * np.ones((4, 3, 3)), (2.0, 1.0, 1.0))
    assert orient_invivo(v, "last_slice").data[0, 0, 0] == 3
    assert orient_invivo(v, "first_slice").data[0, 0, 0] == 0
    assert np.allclose(v.grid.centre_um, (0, 1.0, 1.0))
