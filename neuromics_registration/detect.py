"""CPU detection and image-product helpers (scipy / skimage). Nothing here
writes files.

Deliberate deviations from the reference scripts (pvb_cells, br_cells,
br_search, 101_br_ncc):

- cells: soma_um is a parameter (DoG sigma = soma_um/(2*1.414) um, = 4/1.414 at
  8 um); mask may be an array or a Volume;
  exclude_border is a keyword (default (1, 6, 6) voxels, as the reference).
- tissue_mask: takes a Volume (the reference took channel 0 of an array);
  parameters are keywords.
- pia_surface: also handles ex_pia_side "z_min" (reference: z max only);
  returns um via mask.voxel_um[0].
- invivo_bands: no padding to 512 (PatchNCC pads); band range/size are
  keywords. The in-vivo DoG sigma is
  dog_um / voxel_um[1] px, which equals 101's fixed 2/15 px when the in-vivo
  lateral voxel is 1.0 (parity run).
- exvivo_planes: the lateral resample is an integer block mean, factor = max(1,
  round(px_um / voxel_y)); px_um is a
  target and the actual plane pixel (factor x voxel_y) is stored in
  Planes.px_um (e.g. 1.70 um ex voxels -> 2x -> 3.41 um, as 101).
  The pia is resampled by linear zoom and the tissue by nearest zoom to the
  plane grid; the pia can be on any lateral
  grid; both pia sides supported; band_um / dz_um / edge_um are keywords.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

from .io import Volume


def _zs(a, m):
    v = a[m]
    return ((a - v.mean()) / (v.std() + 1e-9)).astype(np.float32) * m


def _dog2(a, px, dog_um):
    return ndi.gaussian_filter(a, dog_um[0] / px) - ndi.gaussian_filter(
        a, dog_um[1] / px
    )


def cells(
    vol: Volume,
    *,
    soma_um=8.0,
    thr_mad=5.0,
    mask=None,
    exclude_border=(1, 6, 6),
):
    """3D soma detection: per-voxel flat-field, DoG (sigma = soma_um/(2*1.414)
    um, surround 2.5x), local maxima
    > thr_mad x MAD of the DoG. soma_um: soma diameter [um]; mask: bool array
    or bool Volume of vol's shape (default all True);
    exclude_border: (z, y, x) voxels at the volume edge where peaks are
    ignored.
    Returns (points_um (N,3) = voxel index x voxel size, snr (N,) in MAD
    units).
    Ported from scripts/pvb_cells.py flat/dog3/peaks."""
    v = np.asarray(vol.data, np.float32)
    vox = np.asarray(vol.voxel_um, float)
    if mask is None:
        mask = np.ones(v.shape, bool)
    mask = np.asarray(getattr(mask, "data", mask), bool)
    if mask.shape != v.shape:
        raise ValueError(f"mask shape {mask.shape} != volume shape {v.shape}")
    v = v / (
        ndi.gaussian_filter(v, (5 / vox[0], 40 / vox[1], 40 / vox[2]))
        + np.percentile(v, 20)
        + 1e-3
    )
    s = soma_um / (2 * 1.414) / vox
    d = ndi.gaussian_filter(v, s) - ndi.gaussian_filter(v, 2.5 * s)
    mad = np.median(np.abs(d - np.median(d))) * 1.4826
    pk = peak_local_max(
        d,
        min_distance=max(1, int(round(4 / vox[1]))),
        threshold_abs=thr_mad * mad,
        exclude_border=exclude_border,
    )
    pk = pk[mask[tuple(pk.T)]]
    return pk * vox, d[tuple(pk.T)] / mad


def tissue_mask(vol, *, smooth_px=(1, 12, 12), frac=0.4, erode_px=(1, 7, 7)):
    """Tissue = vol smoothed (gaussian sigma smooth_px [voxels]) > frac x
    median of its upper 70%, eroded by a box
    erode_px [voxels]. Port of scripts/br_cells.ex_mask. Returns a bool Volume
    on vol's grid."""
    d = ndi.gaussian_filter(np.asarray(vol.data, np.float32), smooth_px)
    thr = frac * np.median(d[d > np.percentile(d, 30)])
    return Volume(
        ndi.binary_erosion(d > thr, np.ones(erode_px)),
        tuple(vol.voxel_um),
        vol.name,
    )


def pia_surface(mask: Volume, ex_pia_side) -> np.ndarray:
    """(Y,X) pia z [um]: first tissue plane from the pia side (top for z_max,
    bottom index 0 side for z_min) x vz,
    median 15 + gaussian 5 px smoothed; no-tissue columns take the median. Port
    of br_search.ex_surface."""
    m = np.asarray(mask.data, bool)
    nz = m.shape[0]
    anyt = m.any(0)
    idx = (
        nz - 1 - np.argmax(m[::-1], 0)
        if ex_pia_side == "z_max"
        else np.argmax(m, 0)
    )
    zs = ndi.median_filter(np.where(anyt, idx, 0).astype(float), 15)
    return (
        ndi.gaussian_filter(np.where(anyt, zs, np.median(zs[anyt])), 5)
        * mask.voxel_um[0]
    )


@dataclass
class Bands:
    images: np.ndarray  # (n, Y, X) z-scored DoG of log1p(band mean)
    mask: np.ndarray  # (Y, X) bool
    depth_um: np.ndarray  # (n,) band-centre depth below slice 0
    px_um: float


def invivo_bands(
    vol: Volume,
    *,
    start_slice=0,
    stop_slice=None,
    band_slices=30,
    dog_um=(2.0, 15.0),
) -> Bands:
    """Mean of consecutive band_slices-slice bands from start_slice to
    stop_slice [slices] -> log1p -> DoG
    (sigma dog_um [um], lateral) -> z-score in the valid mask (rows/cols with
    signal in every slice, 12 px border off).
    Port of 101_br_ncc.template without its padding."""
    g = np.asarray(vol.data, np.float32)
    stop = g.shape[0] if stop_slice is None else stop_slice
    v = g[start_slice:stop]
    m = (v.std(2) > 0).all(0)[:, None] & (v.std(1) > 0).all(0)[None]
    m[:12] = m[-12:] = False
    m[:, :12] = m[:, -12:] = False
    g = np.clip(g - g.min(), 0, None)
    px = vol.voxel_um[1]
    imgs, dep = [], []
    for a in range(start_slice, stop - band_slices + 1, band_slices):
        imgs.append(
            _zs(_dog2(np.log1p(g[a : a + band_slices].mean(0)), px, dog_um), m)
        )
        dep.append((a + (band_slices - 1) / 2) * vol.voxel_um[0])
    return Bands(np.stack(imgs), m, np.array(dep), float(px))


@dataclass
class Planes:
    images: (
        np.ndarray
    )  # (n, Y, X) z-scored DoG of ex planes at fixed depth below the pia
    mask: np.ndarray  # (Y, X) bool
    depth_um: np.ndarray  # (n,)
    px_um: float
    pia_z_um: np.ndarray  # (Y, X) on the plane grid


def _resample(a, shape, order):
    return ndi.zoom(a, [n / s for n, s in zip(shape, a.shape)], order=order)


def exvivo_planes(
    vol: Volume,
    tissue: Volume,
    prior,
    *,
    pia_z_um=None,
    px_um=3.4,
    dz_um=4.0,
    band_um=27.0,
    dog_um=(2.0, 15.0),
    edge_um=50.0,
) -> Planes:
    """Planes dz_um [um] apart, depth 0 .. (shallowest available depth - 10 um)
    below the pia surface pia_z_um
    (given on tissue's lateral grid, um; None = pia_surface(tissue,
    prior.ex_pia_side)), linearly interpolated in z, box-averaged over band_um
    [um] of depth,
    log1p -> DoG (dog_um [um]) -> z-score in the mask. Mask = tissue
    (resampled) & all planes inside the stack,
    eroded 2 px, edge_um [um] border off. Port of 101_br_ncc.target."""
    ex_pia_side = prior.ex_pia_side
    if pia_z_um is None:
        pia_z_um = pia_surface(tissue, ex_pia_side)
    e = np.asarray(vol.data, np.float32)
    nz, ny, nx = e.shape
    vz, vy, vx = vol.voxel_um
    k = max(1, round(px_um / vy))
    px_um = k * vy
    ny, nx = ny // k * k, nx // k * k
    e = np.stack(
        [p[:ny, :nx].reshape(ny // k, k, nx // k, k).mean((1, 3)) for p in e]
    )
    sh = e.shape[1:]
    pia = _resample(np.asarray(pia_z_um, float), sh, 1)
    tis = _resample(np.asarray(tissue.data, np.uint8).max(0), sh, 0).astype(
        bool
    )
    sgn = -1 if ex_pia_side == "z_max" else 1
    avail = pia if ex_pia_side == "z_max" else nz * vz - pia
    dep = np.arange(0, np.percentile(avail[tis], 5) - 10, dz_um)
    T_list = []
    for d in dep:
        z = (pia + sgn * d) / vz
        z0 = np.clip(np.floor(z).astype(int), 0, nz - 2)
        w = z - z0
        t = (
            np.take_along_axis(e, z0[None], 0)[0] * (1 - w)
            + np.take_along_axis(e, z0[None] + 1, 0)[0] * w
        )
        T_list.append(np.where((z >= 0) & (z <= nz - 1), t, 0))
    T = ndi.uniform_filter1d(
        np.stack(T_list), max(1, int(round(band_um / dz_um))), axis=0
    )
    m = ndi.binary_erosion(tis & (T > 0).all(0), iterations=2)
    k = int(edge_um / px_um)
    m[:k] = m[-k:] = False
    m[:, :k] = m[:, -k:] = False
    return Planes(
        np.stack([_zs(_dog2(np.log1p(t), px_um, dog_um), m) for t in T]),
        m,
        dep,
        float(px_um),
        pia,
    )
