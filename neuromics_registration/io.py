"""Volumes and grids. Arrays are (z, y, x); voxel sizes in um as (vz, vy,
vx)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int, int]
    voxel_um: tuple[float, float, float]

    @property
    def extent_um(self) -> np.ndarray:
        return np.asarray(self.shape, float) * np.asarray(self.voxel_um, float)

    @property
    def centre_um(self) -> np.ndarray:
        """Slice-0 FOV centre (0, (ny-1)/2*vy, (nx-1)/2*vx)."""
        _, ny, nx = self.shape
        return np.array(
            [
                0.0,
                (ny - 1) / 2 * self.voxel_um[1],
                (nx - 1) / 2 * self.voxel_um[2],
            ]
        )


@dataclass(frozen=True, eq=False)
class Volume:
    data: np.ndarray
    voxel_um: tuple[float, float, float]
    name: str = ""

    @property
    def grid(self) -> Grid:
        z, y, x = self.data.shape[-3:]
        vz, vy, vx = self.voxel_um
        return Grid((z, y, x), (vz, vy, vx))


def from_array(data, voxel_um, name="") -> Volume:
    vz, vy, vx = (float(v) for v in voxel_um)
    return Volume(np.asarray(data), (vz, vy, vx), name)


def read_tiff(
    path, voxel_um, name="", channel: int | None = None, channel_axis: int = 0
) -> Volume:
    import tifffile

    a = tifffile.imread(path)
    if channel is not None:
        a = np.take(a, channel, axis=channel_axis)
    return from_array(a, voxel_um, name or str(path))


def read_nd2(
    path,
    channel: int | None = None,
    bin_xy: int = 1,
    name="",
    *,
    channels=None,
):
    """Read plane by plane; voxel size (z, y, x) um from the nd2 metadata;
    mean-bin xy by bin_xy as each plane arrives
    (peak memory ~ the binned channels read). channel=c -> one Volume;
    channels=(c0, c1, ...) -> {c: Volume} from one
    pass over the file (one read of a large stitch for e.g. EGFP + DAPI)."""
    import nd2

    if (channel is None) == (channels is None):
        raise ValueError("give exactly one of channel or channels")
    if channels is None:
        assert channel is not None
        chans = [int(channel)]
    else:
        chans = [int(c) for c in channels]
    with nd2.ND2File(path) as f:
        sz = f.sizes
        nc = int(sz.get("C") or 1)
        for c in chans:
            if not 0 <= c < nc:
                raise ValueError(
                    f"channel {c} out of range, valid 0..{nc - 1}"
                )
        vx, vy, vz = f.voxel_size()
        nz = sz.get("Z", 1)
        k = bin_xy
        out = {}
        for z in range(nz):
            a = np.asarray(
                f.read_frame(z)
            )  # (C, Y, X), or (Y, X) without a C axis
            for c in chans:
                b = _bin_array((a[c] if "C" in sz else a)[None], k)[0]
                if c not in out:
                    out[c] = np.empty((nz,) + b.shape, b.dtype)
                out[c][z] = b
    vols = {
        c: from_array(d, (vz, vy * k, vx * k), name or f"{path} ch{c}")
        for c, d in out.items()
    }
    return vols if channels is not None else vols[chans[0]]


def _bin_array(d, k, chunk=8):
    """Mean-bin y,x of a (z,y,x) array by k, z in chunks so the float32
    temporary is one chunk."""
    if k == 1:
        return d
    z, y, x = d.shape
    y, x = y // k * k, x // k * k
    out = np.empty((z, y // k, x // k), d.dtype)
    for i in range(0, z, chunk):
        m = (
            d[i : i + chunk, :y, :x]
            .astype(np.float32)
            .reshape(-1, y // k, k, x // k, k)
            .mean((2, 4))
        )
        out[i : i + chunk] = (
            m.round() if np.issubdtype(d.dtype, np.integer) else m
        )
    return out


def bin_xy(vol: Volume, k: int) -> Volume:
    """Mean-bin y and x by k (edge remainder cropped), as br_core.ex; dtype
    preserved."""
    vz, vy, vx = vol.voxel_um
    return from_array(_bin_array(vol.data, k), (vz, vy * k, vx * k), vol.name)


def orient_invivo(vol: Volume, iv_pia_side) -> Volume:
    """Return the stack with slice 0 nearest the pia. iv_pia_side:
    "first_slice" / "last_slice", or a Prior."""
    iv_pia_side = getattr(iv_pia_side, "iv_pia_side", iv_pia_side)
    if iv_pia_side == "last_slice":
        return Volume(vol.data[::-1], vol.voxel_um, vol.name)
    if iv_pia_side != "first_slice":
        raise ValueError(
            "iv_pia_side must be first_slice or last_slice, got "
            f"{iv_pia_side!r}"
        )
    return vol
