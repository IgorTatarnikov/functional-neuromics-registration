import numpy as np

from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply
from neuromics_registration.validate.descent import DensityScore, descend


def test_descend_recovers_depth_drift(gpu):
    """Truth drifts ~0.1 ex um per in-vivo um laterally with depth (solved
    data: ~40
    um over 700 um); the seed has no drift
    (as PatchNCC landmark affines) but matches at the FOV middle. Descent must
    recover the pose."""
    s = make_pair(
        seed=7, keep=1.0, spurious_ratio=0.0, iv_shape=(150, 300, 300)
    )
    iv = s.iv_cells
    A = s.truth.copy()
    A[1:3, 0] = (0.10, -0.08)
    pivot = s.iv_grid.extent_um / 2
    A[1:3, 3] -= (
        A[1:3, 0] * pivot[0]
    )  # keep the FOV middle where truth puts it
    rng = np.random.default_rng(0)
    ex = np.r_[
        apply(A, iv) + rng.normal(0, 1.0, iv.shape),
        rng.uniform(0, 600, (3 * len(iv), 3)),
    ]
    seed = A.copy()
    seed[1:3, 0] = 0
    seed[1:3, 3] += A[1:3, 0] * pivot[0]
    L = np.stack(
        np.meshgrid(
            *[np.linspace(0, e, 4) for e in s.iv_grid.extent_um], indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)

    def err(B):
        return np.linalg.norm(apply(B, L) - apply(A, L), axis=1).max()

    assert err(seed) > 15
    z, B = descend(seed, DensityScore(iv, s.iv_grid.extent_um), ex, pivot)
    assert err(B) < 4, err(B)
