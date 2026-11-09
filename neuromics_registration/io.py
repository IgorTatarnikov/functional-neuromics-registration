"""Volumes and grids. Arrays are (z, y, x); voxel sizes in um as (vz, vy, vx)."""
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
        return np.array([0.0, (ny - 1) / 2 * self.voxel_um[1], (nx - 1) / 2 * self.voxel_um[2]])


@dataclass(frozen=True, eq=False)
class Volume:
    data: np.ndarray
    voxel_um: tuple[float, float, float]
    name: str = ""

    @property
    def grid(self) -> Grid:
        return Grid(tuple(self.data.shape[-3:]), tuple(self.voxel_um))


def from_array(data, voxel_um, name="") -> Volume:
    return Volume(np.asarray(data), tuple(float(v) for v in voxel_um), name)


def read_tiff(path, voxel_um, name="", channel: int | None = None, channel_axis: int = 0) -> Volume:
    import tifffile
    a = tifffile.imread(path)
    if channel is not None:
        a = np.take(a, channel, axis=channel_axis)
    return from_array(a, voxel_um, name or str(path))


def read_nd2(path, channel: int, bin_xy: int = 1, name="") -> Volume:
    """Read one channel; voxel size (z, y, x) um from the nd2 metadata; mean-bin xy by bin_xy."""
    import nd2
    with nd2.ND2File(path) as f:
        vx, vy, vz = f.voxel_size()
        ci = list(f.sizes).index("C")
        a = np.asarray(f.asarray()).take(channel, axis=ci)
    return globals()["bin_xy"](from_array(a, (vz, vy, vx), name or str(path)), bin_xy)


def bin_xy(vol: Volume, k: int) -> Volume:
    """Mean-bin y and x by k (edge remainder cropped), as br_core.ex; dtype preserved."""
    if k == 1:
        return vol
    d = vol.data
    z, y, x = d.shape
    y, x = y // k * k, x // k * k
    m = d[:, :y, :x].astype(np.float32).reshape(z, y // k, k, x // k, k).mean((2, 4))
    if np.issubdtype(d.dtype, np.integer):
        m = m.round()
    vz, vy, vx = vol.voxel_um
    return from_array(m.astype(d.dtype), (vz, vy * k, vx * k), vol.name)


def orient_invivo(vol: Volume, iv_pia_side: str) -> Volume:
    """Return the stack with slice 0 nearest the pia."""
    if iv_pia_side == "last_slice":
        return Volume(vol.data[::-1], vol.voxel_um, vol.name)
    if iv_pia_side != "first_slice":
        raise ValueError(f"iv_pia_side must be first_slice or last_slice, got {iv_pia_side!r}")
    return vol
