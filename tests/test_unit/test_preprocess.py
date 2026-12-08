import numpy as np

from neuromics_registration.io import from_array
from neuromics_registration.preprocess import invivo_mask, positive


def test_positive_and_invivo_mask_on_padded_int16():
    rng = np.random.default_rng(0)
    a = rng.integers(-200, 300, (4, 64, 64)).astype(np.int16)
    a[:, :10] = -5
    a[:, :, 50:] = -5  # constant-fill motion-correction padding
    v = from_array(a, (2.0, 0.75, 0.75))
    p = positive(v)
    assert (
        p.data.dtype == np.float32
        and p.data.min() == 1
        and np.allclose(p.data - a, 1 - a.min())
    )
    m = invivo_mask(v).data
    assert not m[:, :10].any() and not m[:, :, 50:].any()  # padding
    assert not m[:, :, :8].any() and not m[:, -8:].any()  # 8 px border
    assert m[:, 20:40, 20:40].all()  # interior kept
    np.testing.assert_array_equal(m, invivo_mask(p).data)  # offset-invariant


def test_qc_import_keeps_backend():
    import subprocess
    import sys

    code = (
        "import matplotlib; matplotlib.use('svg'); import "
        "neuromics_registration; "
        "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
