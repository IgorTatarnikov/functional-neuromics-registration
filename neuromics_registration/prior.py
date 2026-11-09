"""Search prior: pia sides (required) and parameter ranges."""
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Prior:
    """iv_pia_side is not applied by any proposer or verifier: they expect the in-vivo stack with slice 0 nearest the
    pia, so pass it through nr.io.orient_invivo(iv, prior.iv_pia_side) right after loading."""
    ex_pia_side: Literal["z_min", "z_max"]
    iv_pia_side: Literal["first_slice", "last_slice"]
    lateral_scale: tuple[float, float] = (0.5, 2.0)      # ex um per in-vivo um, lateral
    axial_factor: tuple[float, float] = (0.3, 1.8)       # axial / lateral scale
    rotation_deg: tuple[float, float] = (0.0, 360.0)
    mirror: bool | None = None                           # None = search both
    depth_window_um: tuple[float, float] | None = None
    tilts: tuple = ((0.0, 0.0),)
    notes: str = ""

    def __post_init__(self):
        for f, ok in (("ex_pia_side", ("z_min", "z_max")), ("iv_pia_side", ("first_slice", "last_slice"))):
            if getattr(self, f) not in ok:
                raise ValueError(f"{f} must be one of {ok}, got {getattr(self, f)!r}")
        for f in ("lateral_scale", "axial_factor", "rotation_deg", "depth_window_um"):
            r = getattr(self, f)
            if r is not None and r[0] > r[1]:
                raise ValueError(f"{f}: lo > hi {r}")

    @property
    def depth_sign(self) -> int:
        return 1 if self.ex_pia_side == "z_min" else -1

    @property
    def full_circle(self) -> bool:
        return self.rotation_deg[1] - self.rotation_deg[0] >= 360

    def mirrors(self) -> list[bool]:
        return [False, True] if self.mirror is None else [bool(self.mirror)]

    def rotations(self, step_deg) -> np.ndarray:
        lo, hi = self.rotation_deg
        if self.full_circle:
            return np.arange(0, 360, step_deg)
        return np.arange(lo, hi + 1e-9, step_deg)

    def lateral_scales(self, ratio) -> np.ndarray:
        lo, hi = self.lateral_scale
        s = [lo]
        while s[-1] * ratio <= hi * (1 + 1e-9):
            s.append(s[-1] * ratio)
        if hi - s[-1] > 1e-9:
            s.append(hi)
        return np.array(s)

    def axial_factors(self, step) -> np.ndarray:
        lo, hi = self.axial_factor
        return np.arange(lo, hi + 1e-9, step)
