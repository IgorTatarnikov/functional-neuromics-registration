"""Padfield masked NCC over all translations (GPU), port of
scripts/iaa2_search.py (pose_R, warp, Search.__init__ / ncc /
unwrap) with its module globals turned into arguments.

Deviations from iaa2_search:
- Search(T, mt, dep, tdep) took the (band, d0, f) -> plane table and
  precomputed the target spectra of the planes it
  needed; here the table belongs to the caller (PatchNCC), spectra are computed
  lazily per plane on first use, and
  maps(pairs=...) names the (band, plane) pairs to compute (default: every
  pair).
- nmax (Search: ceil(TSIZE * max(SCALES) * IV_UM / PX * sqrt 2) + 2) is the
  argument max_template_px; maps() raises
  when a warped patch would exceed it (circular aliasing). The FFT size changes
  with it; the NCC values change only
  by float32 round-off (~1e-5) and the overlap counts are rounded to integers,
  so validity does not change.
- Overlap counts are rint'ed (iaa2_search used the raw float32 FFT, so
  positions on the min_overlap threshold flipped
  with the FFT size).
- warp scale is given in target px per template px (iaa2_search: scale * IV_UM
  / PX)."""

import numpy as np

from ..detect import Planes


def pose_R(rot_deg, scale, mirror):
    """2x2 map of template offsets (y, x) from the rotation centre -> target
    offsets: scale * R(rot) [* diag(1, -1)]."""
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * scale
    return R @ np.diag([1, -1]) if mirror else R


def warped_side(side_px, scale_px):
    """Side (target px) of the square that holds a side_px template warped at
    scale_px, any rotation."""
    return int(np.ceil(side_px * scale_px * np.sqrt(2))) + 2


def warp(imgs, mask, scale_px, rot_deg, mirror):
    """Template images and mask (square, cupy) -> target grid at scale_px
    target px per template px, rotated about the
    template centre; returns (warped images * warped mask, warped mask >
    0.99)."""
    import cupy as cp
    import cupyx.scipy.ndimage as cnd

    sz = mask.shape[0]
    n = warped_side(sz, scale_px)
    Ri = np.linalg.inv(pose_R(rot_deg, scale_px, mirror))
    off = (sz - 1) / 2 - Ri @ np.array([(n - 1) / 2] * 2)
    Ri, off = cp.asarray(Ri), cp.asarray(off)
    mm = (
        cnd.affine_transform(
            mask, Ri, off, output_shape=(n, n), order=1, cval=0
        )
        > 0.99
    )
    return [
        cnd.affine_transform(x, Ri, off, output_shape=(n, n), order=1, cval=0)
        * mm
        for x in imgs
    ], mm


class MaskedNCC:
    """Masked NCC of warped template bands against the planes of `planes`
    (z-scored images in planes.mask).
    max_template_px: largest warped template side (target px) any maps() call
    may produce; sets the FFT size.
    min_overlap: a translation is valid when the template mask overlaps the
    target mask by > min_overlap of its area."""

    def __init__(self, planes: Planes, max_template_px: int, min_overlap=0.7):
        import cupy as cp
        import cupyx.scipy.fft as cf

        self.planes, self.nmax, self.min_overlap = (
            planes,
            int(max_template_px),
            min_overlap,
        )
        self.sh = planes.images.shape[1:]
        self.N = tuple(
            int(cf.next_fast_len(s + self.nmax)) for s in self.sh
        )  # no circular aliasing
        self._mt = cp.asarray(planes.mask, cp.float32)
        self.FM = self._F(self._mt)
        self._FT: dict = {}

    def _F(self, a):
        import cupy as cp
        import cupyx.scipy.fft as cf

        return cf.rfft2(a.astype(cp.float32), self.N)

    def _iF(self, a):
        import cupyx.scipy.fft as cf

        return cf.irfft2(a, self.N)

    def _ft(self, k):
        """(F(T_k * mt), F(T_k^2 * mt)) of plane k, cached."""
        if k not in self._FT:
            import cupy as cp

            T = cp.asarray(self.planes.images[k], cp.float32)
            self._FT[k] = (self._F(T * self._mt), self._F(T**2 * self._mt))
        return self._FT[k]

    def maps(self, band_imgs, mask, scale_px, rot_deg, mirror, pairs=None):
        """Masked-NCC maps over all translations for each (band, plane) in
        `pairs` (default every pair), -1 where the
        overlap is too small. band_imgs: list of square cupy images (z-scored
        in mask); mask: cupy float32.
        Map index = warped template centre position, see unwrap. Returns
        (dict[(band, plane)] -> cupy map, n = warped side)."""
        import cupy as cp

        tb, mm = warp(band_imgs, mask, scale_px, rot_deg, mirror)
        n = mm.shape[0]
        if n > self.nmax:
            raise ValueError(
                f"warped template side {n} px > max_template_px {self.nmax}"
            )
        if pairs is None:
            pairs = [
                (b, k)
                for b in range(len(band_imgs))
                for k in range(len(self.planes.images))
            ]

        def G(a):
            return cp.conj(self._F(a))

        Gm = G(mm)
        ov = cp.rint(
            self._iF(self.FM * Gm)
            # binary-mask overlap = integer px count; rint drops the float32
            # FFT
            # error (<= 0.03 px measured) so validity at the min_overlap
            # threshold
            # does not depend on the FFT size
        )
        Oc = cp.maximum(ov, 1)
        ok = ov > self.min_overlap * float(mm.sum())
        bands = sorted({b for b, _ in pairs})
        Gt, sT, vT = {}, {}, {}
        for b in bands:
            Gt[b] = G(tb[b])
            sT[b] = self._iF(self.FM * Gt[b])
            vT[b] = cp.maximum(
                self._iF(self.FM * G(tb[b] * tb[b])) - sT[b] ** 2 / Oc, 1e-6
            )
        stat = {}
        for k in sorted({k for _, k in pairs}):
            FT, FT2 = self._ft(k)
            sF = self._iF(FT * Gm)
            stat[k] = (sF, cp.maximum(self._iF(FT2 * Gm) - sF**2 / Oc, 1e-6))
        out = {}
        for b, k in pairs:
            sF, vF = stat[k]
            out[b, k] = cp.where(
                ok,
                (self._iF(self._ft(k)[0] * Gt[b]) - sF * sT[b] / Oc)
                / cp.sqrt(vF * vT[b]),
                -1,
            )
        return out, n

    def unwrap(self, i, n):
        """Flat map index -> (y, x) target px of the warped template centre
        (indices >= plane shape = negative offsets)."""
        iy, ix = np.unravel_index(i, self.N)
        iy, ix = [
            j - N if j >= h else j
            for j, N, h in zip((iy, ix), self.N, self.sh)
        ]
        return iy + (n - 1) / 2, ix + (n - 1) / 2

    def centre_grids(self, n):
        """(cy, cx) cupy grids: unwrap of every map index (pvb_fit.landmarks
        inline)."""
        import cupy as cp

        yy, xx = cp.meshgrid(
            cp.arange(self.N[0]), cp.arange(self.N[1]), indexing="ij"
        )
        return (
            cp.where(yy >= self.sh[0], yy - self.N[0], yy) + (n - 1) / 2,
            cp.where(xx >= self.sh[1], xx - self.N[1], xx) + (n - 1) / 2,
        )
