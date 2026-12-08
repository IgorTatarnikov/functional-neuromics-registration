"""In-vivo preprocessing before detect.cells / detect.invivo_bands. Port of
scripts/br_cells.py (iv_mask and the
`v - v.min() + 1` offset) so the package reproduces the reference in-vivo
recipe
without hand-written steps."""

import numpy as np
from scipy import ndimage as ndi

from .io import Volume


def positive(vol: Volume) -> Volume:
    """float32 copy shifted so its minimum is 1 (ScanImage int16 stacks go
    negative; detect.cells' flat-field divides
    by a smoothed copy, so values must be > 0). br_cells applies it to every
    in-vivo channel."""
    v = np.asarray(vol.data, np.float32)
    return Volume(v - v.min() + 1, vol.voxel_um, vol.name)


def invivo_mask(vol: Volume, *, border_px=8, erode_px=(1, 9, 9)) -> Volume:
    """Valid in-vivo voxels (bool Volume): rows / columns with signal
    (constant-fill padding from motion correction has
    zero std along them), border_px [px] lateral border off, eroded by a box
    erode_px [voxels]. Offset-invariant, so
    it can be computed before or after positive()."""
    a = np.asarray(vol.data, np.float32)
    m = np.broadcast_to(
        (a.std(2, keepdims=True) > 0) & (a.std(1, keepdims=True) > 0), a.shape
    ).copy()
    m[:, :border_px] = m[:, -border_px:] = False
    m[:, :, :border_px] = m[:, :, -border_px:] = False
    return Volume(
        ndi.binary_erosion(m, np.ones(erode_px)), vol.voxel_um, vol.name
    )
