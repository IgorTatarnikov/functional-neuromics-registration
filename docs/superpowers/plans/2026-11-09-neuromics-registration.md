# neuromics-registration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A GPU Python package that takes an in-vivo stack, an ex-vivo volume and a Prior, runs one or more proposers (3D cell FFT, patch-vote NCC), verifies their hits against refined nulls and writes QC. It returns a verified in-vivo µm → ex µm affine.

**Architecture:** One flat package `neuromics_registration/` at the repo root. Proposers and validators are classes that take their features at construction and share `propose(prior, top_k)` / `verify(hits, prior)`. Algorithms are ported from the reference scripts named in each task, with no env vars and every parameter an explicit keyword.

**Tech Stack:** Python 3.13, numpy, scipy, cupy (GPU only), scikit-image, tifffile, nd2, matplotlib, pytest; uv.

**Spec:** `docs/superpowers/specs/2026-11-09-neuromics-registration-design.md`. Read it first: §5 holds the recipe values, §4.1 the coordinate convention.

## Global Constraints

- Every uv command runs with `export UV_PROJECT_ENVIRONMENT=~/.venvs/in-vivo-data` (the repo is on exFAT).
- Package directory `neuromics_registration/` at the repo root (no src layout). Distribution name `neuromics-registration`.
- GPU (cupy) only. There is no CPU fallback; small CPU helpers (KD-trees, matplotlib, scipy for QC resampling) are fine.
- No env-var config and no module-level mutable parameters. Every tunable is a keyword argument with a default equal to the 697L/IAA recipe (spec §5), and its units are in the docstring.
- Affine convention: 4×4 maps in-vivo µm (z = depth below slice 0, slice 0 nearest the pia; y; x) → ex µm (z, y, x) of the ex array as stored.
- Never rank hits across proposers by proposer score. Only the verifier's refined score is compared across methods.
- `Prior.ex_pia_side` and `Prior.iv_pia_side` are required and have no defaults.
- Commit on branch `neuromics-registration` and never push. Stage only the files named in the task: the tree has unrelated modified scripts and untracked `.db` / derivatives files.
- Tests are minimal and synthetic. GPU tests skip cleanly when cupy sees no device. Each test file runs in ≤ ~3 min.
- The reference scripts are read-only. Port from them; never import them.

## Review Focus

1. `iv_pia_side="last_slice"`: the in-vivo stack must be flipped so that slice 0 is nearest the pia. Pinned in Task 2 (`test_orient_invivo_flips_last_slice`).
2. `ex_pia_side` "z_min" vs "z_max": the depth sign must follow it, and both must recover the pose. Pinned in Task 4 (CellFFT test parametrised over both).
3. `mirror=None` with a mirrored truth: both mirrors must be searched and the mirrored pose found. Pinned in Task 5 (PatchNCC truth has `mirror=True`).
4. Truth on the edge of a Prior range: the hit must carry an edge flag telling the user to widen. Pinned in Task 4 (`test_cellfft_flags_grid_edge`).
5. A small ex volume where far nulls fall off tissue: the verdict must be "undetermined", never "pass". Pinned in Task 6 (`test_verifier_undetermined_on_small_ex`).

---

## File map

```
pyproject.toml                       modify: name, build-system, dev dep pytest
neuromics_registration/
  __init__.py                        exports + usage docstring (Task 7)
  transform.py                       Task 1
  io.py, prior.py                    Task 2
  synth.py, detect.py                Task 3
  vote.py, propose/{__init__,base,cellfft}.py   Task 4
  propose/_ncc.py, propose/patchncc.py          Task 5
  validate/{__init__,base,score,refine,nulls,localscan}.py   Task 6
  qc.py                              Task 7
tests/conftest.py                    Task 1 (gpu fixture)
tests/test_transform.py … test_qc.py one per task
scripts/parity_697L.py               Task 8
derivatives/neuromics_parity/        Task 8 output (SUMMARY.md + figures)
```

---

### Task 1: Packaging + transform

**Files:**
- Modify: `pyproject.toml`
- Create: `neuromics_registration/__init__.py` (empty for now), `neuromics_registration/transform.py`, `tests/conftest.py`, `tests/test_transform.py`

**Interfaces:**
- Produces:
  - `apply(A: np.ndarray, P: np.ndarray) -> np.ndarray` takes (N,3) points and returns (N,3).
  - `fit_affine(src, dst, base=None, min_z_spread=30.0) -> tuple[np.ndarray, np.ndarray]` returns (A, residuals_um). Port verbatim from `scripts/landmarks_core.py:20-43`.
  - `fit_affine_robust(src, dst, keep=None, k_mad=4.0, n_iter=5) -> tuple[np.ndarray, np.ndarray]` returns (A, keep_mask). Port the loop from `scripts/pvb_fit.py:39-46`; `keep` defaults to all True.
  - `pose_to_affine(*, mirror: bool, rot_deg: float, scale: float, f: float, depth_sign: int, centre_iv_um, centre_ex_um, tilt=(0.0, 0.0)) -> np.ndarray`
  - `affine_to_params(A, depth_sign: int) -> dict`, with keys `mirror, rot_deg, scale, f, tilt`.
  - `rotate_about(A, deg: float, centre_ex_yx) -> np.ndarray` rotates the lateral rows about an ex (y, x) point (`br_search.local_scan` lines 196-197).
  - `tests/conftest.py` fixture `gpu`, which skips the test unless `cupy.cuda.runtime.getDeviceCount() > 0`.

`pose_to_affine` defines the package convention, so implement exactly this. Let `q = p − centre_iv_um`, `L = scale·R(rot)·(diag(1,−1) if mirror else I)` acting on (y, x), where `R` is the standard 2D rotation (`br_search.pose_R`). Then:
`ex_yx = centre_ex_yx + L·q_yx` and `ex_z = centre_ex_z + depth_sign·f·q_z + tilt·(L·q_yx)`.
`affine_to_params` inverts this: mirror is `det(L) < 0`, and `f = depth_sign·A[0,0]`.

- [ ] **Step 1: Packaging.** In `pyproject.toml`:
  - Set `name = "neuromics-registration"`.
  - Delete the `readme = "README.md"` line (README.md is deleted in the working tree, and hatchling fails on a missing readme).
  - Add `[build-system] requires = ["hatchling"], build-backend = "hatchling.build"` and `[tool.hatch.build.targets.wheel] packages = ["neuromics_registration"]`.
  - Run `uv add --dev pytest`.
  - Expected: `uv run python -c "import neuromics_registration"` exits 0.

- [ ] **Step 2: Write failing tests** in `tests/test_transform.py`:
```python
@pytest.mark.parametrize("mirror", [False, True])
def test_pose_roundtrip(mirror):
    A = pose_to_affine(mirror=mirror, rot_deg=37.0, scale=0.8, f=0.9, depth_sign=-1,
                       centre_iv_um=(0, 150, 150), centre_ex_um=(500, 300, 400), tilt=(0.05, -0.03))
    p = affine_to_params(A, depth_sign=-1)
    assert p["mirror"] == mirror and abs(p["rot_deg"] - 37.0) < 1e-6
    assert abs(p["scale"] - 0.8) < 1e-9 and abs(p["f"] - 0.9) < 1e-9
    np.testing.assert_allclose(p["tilt"], (0.05, -0.03), atol=1e-9)
    np.testing.assert_allclose(apply(A, [[0, 150, 150]])[0], (500, 300, 400))

def test_robust_fit_rejects_outliers():
    rng = np.random.default_rng(0); A = pose_to_affine(...)  # any non-trivial pose
    src = rng.uniform(0, 300, (60, 3)); dst = apply(A, src); dst[:18] += rng.uniform(200, 300, (18, 3))   # gross outliers: the ported loop never re-admits a dropped inlier
    B, keep = fit_affine_robust(src, dst)
    assert not keep[:18].any() and keep[18:].all()
    np.testing.assert_allclose(B, A, atol=1e-6)
```
- [ ] **Step 3:** `uv run pytest tests/test_transform.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement `transform.py` with the signatures above.
- [ ] **Step 5:** Rerun. Expected: 3 passed.
- [ ] **Step 6: Commit:** `git add pyproject.toml uv.lock neuromics_registration/__init__.py neuromics_registration/transform.py tests/conftest.py tests/test_transform.py && git commit -m "neuromics-registration: packaging + transform"`

---

### Task 2: io + Prior

**Files:**
- Create: `neuromics_registration/io.py`, `neuromics_registration/prior.py`, `tests/test_prior_io.py`

**Interfaces:**
- Produces (io):
  - `@dataclass(frozen=True) Grid(shape: tuple[int,int,int], voxel_um: tuple[float,float,float])` with properties `extent_um -> np.ndarray` (shape·voxel) and `centre_um -> np.ndarray`, which is the slice-0 FOV centre `(0, (ny−1)/2·vy, (nx−1)/2·vx)`.
  - `@dataclass(frozen=True) Volume(data: np.ndarray, voxel_um: tuple[float,float,float], name: str = "")` with property `grid -> Grid`.
  - `from_array(data, voxel_um, name="") -> Volume`
  - `read_tiff(path, voxel_um, name="", channel: int | None = None, channel_axis: int = 0) -> Volume`
  - `read_nd2(path, channel: int, bin_xy: int = 1, name="") -> Volume`, with voxel size from the nd2 metadata and z step from the metadata.
  - `bin_xy(vol: Volume, k: int) -> Volume`, mean-binned (as in `br_core.ex`).
  - `orient_invivo(vol: Volume, iv_pia_side: str) -> Volume`, which flips z when the pia side is `"last_slice"`.
  - BDV h5 is skipped in v1; add it when a dataset needs it.
- Produces (prior):
  - `@dataclass(frozen=True) Prior(ex_pia_side: Literal["z_min","z_max"], iv_pia_side: Literal["first_slice","last_slice"], lateral_scale=(0.5, 2.0), axial_factor=(0.3, 1.8), rotation_deg=(0.0, 360.0), mirror: bool | None = None, depth_window_um: tuple[float,float] | None = None, tilts=((0.0, 0.0),), notes: str = "")`.
  - `__post_init__` raises `ValueError` naming the field for a bad enum value or for lo > hi.
  - Methods:
    - `depth_sign -> int`: +1 for z_min, −1 for z_max.
    - `mirrors() -> list[bool]`
    - `rotations(step_deg) -> np.ndarray`: full circle gives `arange(0, 360, step)`; otherwise `arange(lo, hi + 1e-9, step)`.
    - `lateral_scales(ratio) -> np.ndarray`: geometric from lo, last value ≤ hi·(1+1e-9), with hi always appended if missing.
    - `axial_factors(step) -> np.ndarray`: arange lo..hi inclusive.
    - `full_circle -> bool`

- [ ] **Step 1: Write failing tests:**
```python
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
```
- [ ] **Step 2:** `uv run pytest tests/test_prior_io.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `io.py` and `prior.py`.
- [ ] **Step 4:** Rerun. Expected: 3 passed.
- [ ] **Step 5: Commit** the three files: `"neuromics-registration: io + Prior"`.

---

### Task 3: Synthetic pairs + detection

**Files:**
- Create: `neuromics_registration/synth.py`, `neuromics_registration/detect.py`, `tests/test_detect.py`

**Interfaces:**
- Consumes: `Grid`, `Volume`, `from_array` (Task 2); `pose_to_affine`, `apply` (Task 1).
- Produces (synth):
  - `@dataclass SynthPair(iv_cells, ex_cells, truth: np.ndarray, truth_params: dict, iv_grid: Grid, ex_grid: Grid, ex_tissue: Volume, iv: Volume | None, ex: Volume | None)`.
  - `make_pair(*, seed=0, ex_extent_um=(300, 600, 600), iv_shape=(100, 300, 300), iv_voxel_um=(2.0, 1.0, 1.0), density_per_mm3=60000, keep=0.3, spurious_ratio=1.0, mirror=False, rot_deg=30.0, scale=0.8, f=0.9, tilt=(0.02, -0.01), ex_pia_side="z_max", centre_ex_yx=None, depth_top_um=40.0, jitter_um=(4.0, 2.0, 2.0), render=False, ex_voxel_um=(2.0, 2.0, 2.0), noise=0.05) -> SynthPair`
  - How the pair is built:
    - Ex cells are uniform in the ex extent.
    - The truth is the affine `pose_to_affine(..., depth_sign=±1 from ex_pia_side)` that puts in-vivo slice 0 at `depth_top_um` below the ex pia face. `centre_ex_yx` defaults to the ex lateral centre.
    - In-vivo true cells: a `keep` fraction of the ex cells whose inverse-mapped position lies inside the in-vivo grid, mapped back, plus Gaussian jitter. True cells come first in `iv_cells`, then the spurious ones (tests rely on this order).
    - Spurious cells: `spurious_ratio × n_true` points uniform in the in-vivo extent.
    - `keep=0` gives an unrelated (noise) pair.
    - `ex_tissue` is all-True at 10 µm voxels.
    - `render=True` splats cells as Gaussian blobs (ex σ (3, 2, 2) µm, in-vivo σ (4, 2, 2) µm) plus `noise`×N(0,1), into `ex` and `iv` volumes.
    - Document the ceiling: no axis drift, no anisotropy.
- Produces (detect):
  - `cells(vol: Volume, *, soma_um=8.0, thr_mad=5.0, mask=None) -> tuple[np.ndarray, np.ndarray]` returns (points_um (N,3), snr). Port `pvb_cells.flat`, `dog3` and `peaks` (`scripts/pvb_cells.py:11-30`) with the DoG σ = `soma_um / (2·1.414)`, which reproduces `S = 4/1.414` at 8 µm.
  - `tissue_mask(vol, *, smooth_px=(1, 12, 12), frac=0.4, erode_px=(1, 7, 7)) -> np.ndarray` (port `br_cells.ex_mask`).
  - `pia_surface(mask: Volume, ex_pia_side) -> np.ndarray`: (Y,X) z in µm. Port `br_search.ex_surface`, generalised to both pia sides.
  - `@dataclass Bands(images, mask, depth_um, px_um)` and `invivo_bands(vol, *, start_slice=0, stop_slice=None, band_slices=30, dog_um=(2.0, 15.0)) -> Bands`. Port `101_br_ncc.template` without the hard-coded padding; PatchNCC pads.
  - `@dataclass Planes(images, mask, depth_um, px_um, pia_z_um)` and `exvivo_planes(vol, tissue: Volume, pia_z_um, ex_pia_side, *, px_um=3.4, dz_um=4.0, band_um=27.0, dog_um=(2.0, 15.0), edge_um=50.0) -> Planes`. Port `101_br_ncc.target`. `pia_z_um` is given on `tissue`'s lateral grid; `tissue` may have a coarser voxel than `vol` and is resampled to `vol`; `pia_z_um` is resampled to the plane grid (`px_um`).
  - Each detect function writes no files. QC figures belong to Task 7.

- [ ] **Step 1: Write failing tests:**
```python
def test_synth_truth_maps_true_cells():
    s = make_pair(seed=1, keep=0.3)
    n_true = len(s.iv_cells) // 2
    d, _ = cKDTree(s.ex_cells).query(apply(s.truth, s.iv_cells[:n_true]))   # make_pair puts true cells first
    assert np.median(d) < 6.0
    assert np.all((s.iv_cells >= 0) & (s.iv_cells <= s.iv_grid.extent_um)) 

def test_detect_cells_recall():
    s = make_pair(seed=2, render=True, ex_extent_um=(200, 300, 300))
    pts, snr = cells(s.ex, soma_um=8.0, thr_mad=5.0)
    d, _ = cKDTree(pts).query(s.ex_cells)
    assert (d < 4.0).mean() > 0.8
```
- [ ] **Step 2:** Run `uv run pytest tests/test_detect.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `synth.py`, then `detect.py`.
- [ ] **Step 4:** Rerun. Expected: 2 passed. If recall is below 0.8, check the blob σ against `soma_um` before changing the thresholds. Note any change in the docstring.
- [ ] **Step 5: Commit** the three files: `"neuromics-registration: synthetic pairs + detection"`.

---

### Task 4: Vote, proposer base, CellFFT

**Files:**
- Create: `neuromics_registration/vote.py`, `neuromics_registration/propose/__init__.py`, `propose/base.py`, `propose/cellfft.py`, `tests/test_cellfft.py`

**Interfaces:**
- Consumes: `Prior` (Task 2); `Grid`; `pose_to_affine`, `apply`, `fit_affine` (Task 1); `make_pair` (Task 3).
- Produces (propose/base.py):
  - `@dataclass Hit(affine: np.ndarray, score: float, proposer: str, rank: int = 0, params: dict = field(default_factory=dict))`. `params` always has `mirror, rot_deg, scale, f, centre_ex_um, edge: list[str]`.
  - `class Proposer(Protocol): name: str; def propose(self, prior: Prior, top_k: int) -> list[Hit]`
  - `edge_flags(values: dict[str, float], grids: dict[str, np.ndarray], prior: Prior) -> list[str]` returns axis names whose value equals the grid's first or last value. Rotation is skipped when `prior.full_circle`.
- Produces (vote.py), all cupy in and out:
  - `pool_max(z, block=(2, 3, 3), footprint=3)` (`br_search.search.pool`)
  - `zscore_maxfilter(m, valid, size_px)` (`101_br_ncc.pose` per-patch block)
  - `combine(maps, how: Literal["sum", "mean"])`
  - `top_peaks(score, n=3, suppress=(2, 3, 3)) -> list[tuple[float, tuple[int, ...]]]`
  - `dedupe(hits, *, min_dist_um=60.0, min_rot_deg=15.0) -> list[Hit]`: a hit is new when its centre is > 60 µm away, its rotation differs by > 15°, or its mirror differs.
  - `rank_per_combo(hits, per: int) -> list[Hit]`: keeps the top `per` per (mirror, scale, f).
- Produces (cellfft.py):
  - `class CellFFT(iv_cells, iv_grid: Grid, ex_cells, ex_grid: Grid, *, voxel_um=6.0, sigma_match_um=(6, 4, 4), sigma_density_um=(6, 30, 30), occ=0.1, n_bands=3, tiles=(2, 2), min_cells=20, pool=(2, 3, 3), lm_window=(3, 5, 5), rot_step=2.0, scale_ratio=1.07, f_step=0.15, peaks_per_pose=3, per_combo=0, ex_pia_z_um: float | None = None)`, with `name = "cellfft"`.
  - Methods `propose(prior, top_k) -> list[Hit]` and `score_pose(mirror, rot_deg, scale, f, tilt=(0, 0)) -> cupy array`, the summed pooled vote map, kept public for parity and debugging.

Port `scripts/br_search.py`: `ex_volumes` (lines 79-89), `pieces` (94-103) and `search` (106-165), with these changes:
- In-vivo points arrive in µm and are centred on `iv_grid.centre_um`.
- The depth sign comes from `prior.depth_sign`.
- The pad sizes come from the max of the prior grids and the grid extents.
- `prior.depth_window_um` maps to ZPRIOR. It needs `ex_pia_z_um`; raise `ValueError` if the window is set but `ex_pia_z_um` is None. Ex z of slice 0 at the FOV centre lies in `ex_pia_z_um − sign·[lo, hi]`.
- `prior.tilts` replaces TILTS.
- ANISO, IVTILT and LPRIOR are not ported. Note each in the docstring as "not ported; add when needed".
- The score formula is verbatim: `z = (C − E) / sqrt((E + 0.25·ρ·n_piece)·Σg²)`.
- Every hit's affine comes from the per-piece landmarks → `fit_affine` (lines 154-160), re-expressed in the package convention.
- Raise `ValueError("no piece has ≥ min_cells …")` when every piece is too small.
- `top_k` limits the output after `dedupe` and the optional `rank_per_combo`. Ranks start at 0.

- [ ] **Step 1: Write failing tests:**
```python
def _near(h, s, lat=15.0, rot=3.0):
    p = s.truth_params; c = apply(h.affine, [s.iv_grid.centre_um])[0]; t = apply(s.truth, [s.iv_grid.centre_um])[0]
    return h.params["mirror"] == p["mirror"] and np.hypot(*(c[1:] - t[1:])) < lat and abs(c[0] - t[0]) < lat \
        and abs((h.params["rot_deg"] - p["rot_deg"] + 180) % 360 - 180) < rot

def _narrow(s, side, **kw):
    p = s.truth_params
    return Prior(ex_pia_side=side, iv_pia_side="first_slice", mirror=p["mirror"],
                 rotation_deg=(p["rot_deg"] - 8, p["rot_deg"] + 8), lateral_scale=kw.get("scale", (0.74, 0.86)),
                 axial_factor=(0.75, 1.05))

@pytest.mark.parametrize("side", ["z_max", "z_min"])
def test_cellfft_finds_truth(gpu, side):
    s = make_pair(seed=3, ex_pia_side=side, keep=0.3)
    hits = CellFFT(s.iv_cells, s.iv_grid, s.ex_cells, s.ex_grid).propose(_narrow(s, side), top_k=5)
    assert any(_near(h, s) for h in hits)
    assert [h.rank for h in hits] == list(range(len(hits)))

def test_cellfft_flags_grid_edge(gpu):
    s = make_pair(seed=3, scale=0.8)
    hits = CellFFT(s.iv_cells, s.iv_grid, s.ex_cells, s.ex_grid, scale_ratio=1.05).propose(
        _narrow(s, "z_max", scale=(0.70, 0.80)), top_k=5)
    best = next(h for h in hits if _near(h, s))
    assert "scale" in best.params["edge"]
```
- [ ] **Step 2:** Run `uv run pytest tests/test_cellfft.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `propose/base.py` and `vote.py`.
- [ ] **Step 4:** Implement `propose/cellfft.py` (port as described above).
- [ ] **Step 5:** Rerun. Expected: 3 passed in ≤ 3 min.
- [ ] **Step 6: Commit** the five files: `"neuromics-registration: vote + CellFFT proposer"`.

---

### Task 5: PatchNCC

**Files:**
- Create: `neuromics_registration/propose/_ncc.py`, `propose/patchncc.py`, `tests/test_patchncc.py`

**Interfaces:**
- Consumes: `Bands`, `Planes`, `invivo_bands`, `exvivo_planes`, `pia_surface` (Task 3); `Hit`, `edge_flags`, `vote.zscore_maxfilter`, `vote.combine`, `vote.dedupe` (Task 4); `fit_affine_robust`, `pose_to_affine` (Task 1).
- Produces:
  - `_ncc.MaskedNCC(planes: Planes, max_template_px: int, min_overlap=0.7)` with method `maps(band_imgs, mask, scale_px, rot_deg, mirror) -> tuple[dict[(band, plane), cupy array], int]`. Port `iaa2_search.Search.__init__`, `ncc`, `warp` and `unwrap` (`scripts/iaa2_search.py:42-95`), with the module globals turned into arguments.
  - `class PatchNCC(bands: Bands, planes: Planes, *, patch_frac=0.375, patch_centres_frac=(0.25, 0.5, 0.75), patch_centres_px: tuple[tuple[float, ...], tuple[float, ...]] | None = None, min_overlap=0.7, d0_um=(0.0, 160.0, 10.0), drift_um_per_um=0.05, drift_step=None, tol_um=15.0, rot_step=3.0, scale_ratio=1.04, f_step=0.1, lm_radius_um=30.0, lm_zmin=3.0)`, with `name = "patchncc"`.
  - Methods:
    - `propose(prior, top_k) -> list[Hit]`
    - `score_pose(mirror, rot_deg, scale, prior) -> tuple[float, np.ndarray, list[float]]` returns (score, centre_ex_yx_um, per-patch z). The f grid comes from `prior.axial_factors(f_step)` and d0 from `d0_um` clipped to `prior.depth_window_um`.
    - `landmark_affine(mirror, rot_deg, scale, centre_ex_yx_um, prior) -> tuple[np.ndarray, list[dict]]`

Port details:
- Bands are padded to a square template, as in `101` PAD. Patch side = `patch_frac × template side` (192 of 512). Patch centres sit at `patch_centres_frac` of the template side unless `patch_centres_px` (y centres, x centres in padded-template px) is given. 101 used `PCY=(128,256,384)`, `PCX=(150,256,362)`, which keeps patches inside the 452-wide data; parity passes these. A patch is skipped when its mask mean is < 0.5.
- **Depth units:** 101 passes band-centre *slice indices* to `Search`, so its `FS` (0.6–1.2) and `DRIFT` (0.1) are ex µm **per slice**. The package uses ex µm per in-vivo µm: f = f_slice / z-step, drift = drift_slice / z-step (697L, 2 µm slices: f 0.30–0.60, drift 0.05). `Bands.depth_um` is measured from slice 0 of the oriented stack, **not** from `start_slice`.
- `score_pose` is `101_br_ncc.pose` and `hit` (lines 69-89). The combine is the per-patch z-score → max-filter ±`tol_um` → `combine(how="mean")`. Drift grid: when `drift_step` is None, it is the 3×3 grid of ±drift.
- `prior.depth_window_um` restricts `d0`. `prior.axial_factors(f_step)` gives the f grid.
- `landmark_affine` ports `pvb_fit.landmarks` (lines 19-36), keeping the `in_stack` check (`pvb_search.py:74`), and then calls `fit_affine_robust`.
- Plane depth → ex z: `pia_z_um(y,x) + prior.depth_sign·depth`. Write it as a helper with a docstring.
- Ranking: hits are ranked on the `score_pose` score, then `dedupe`. `top_k` landmark affines are fitted only for the surviving hits.
- `params` are filled as in Task 4 (`mirror, rot_deg, scale, f, centre_ex_um, edge`), plus `d0_um` and `patch_z`. `f` and `d0_um` are the median over the patches' landmark choices, and `edge_flags` covers rotation, scale, f and d0.

- [ ] **Step 1: Write a failing test.** Reuse `_near` by copying it, since tests stay standalone.
```python
def test_patchncc_finds_mirrored_truth(gpu):
    s = make_pair(seed=4, render=True, mirror=True, rot_deg=200.0, keep=0.6, ex_extent_um=(260, 600, 600))
    planes = exvivo_planes(s.ex, s.ex_tissue, pia_surface(s.ex_tissue, "z_max"), "z_max", px_um=4.0)
    prior = Prior(ex_pia_side="z_max", iv_pia_side="first_slice", mirror=None,
                  rotation_deg=(190, 210), lateral_scale=(0.74, 0.86), axial_factor=(0.8, 1.0))
    hits = PatchNCC(invivo_bands(s.iv, band_slices=30), planes, d0_um=(20, 70, 10)).propose(prior, top_k=5)
    assert any(_near(h, s) for h in hits)
    assert hits[0].params["mirror"] is True
```
- [ ] **Step 2:** Run `uv run pytest tests/test_patchncc.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `_ncc.py`.
- [ ] **Step 4:** Implement `patchncc.py`.
- [ ] **Step 5:** Rerun. Expected: 1 passed in ≤ 3 min.
- [ ] **Step 6: Commit** the three files: `"neuromics-registration: PatchNCC proposer"`.

---

### Task 6: Validator

**Files:**
- Create: `neuromics_registration/validate/__init__.py`, `validate/base.py`, `validate/score.py`, `validate/refine.py`, `validate/nulls.py`, `validate/localscan.py`, `tests/test_verifier.py`

**Interfaces:**
- Consumes: `Hit` (Task 4); `Prior`, `Grid`, `Volume` (Task 2); `apply`, `fit_affine`, `rotate_about` (Task 1); `make_pair` (Task 3).
- Produces (base):
  - `@dataclass NullResult(group: Literal["near", "far"], seed_affine, refined_affine, score: float, end_lat_um: float, end_z_um: float, tissue_fraction: float, valid: bool)`
  - `@dataclass Verdict(hit: Hit, refined_affine, refined_score: float, status: Literal["pass", "fail", "undetermined"], nulls: list[NullResult], notes: list[str])`
  - `class Validator(Protocol): name: str; def verify(self, hits, prior) -> list[Verdict]`
- Produces (score):
  - `mutual_nn(P, E, r, w=(0.5, 1, 1), tree_e=None) -> (ok, j, d)` (port `30_fine_alignment.py:59-65`). `MatchScorer` builds the weighted ex KD-tree **once** and passes it in; rebuilding it per call (as the script does) makes the 2025-pose scan × 21 refines blow the test budget.
  - `class MatchScorer(ex_cells, *, match_um=5.0, density_um=15.0, w=(0.5, 1, 1))` with `__call__(A, iv_cells) -> tuple[float, float, float]` (port `br_search.Scorer`, lines 184-190, including `VOL` and the 15×15×30 ball).
- Produces (refine):
  - `local_scan(A, iv_cells, scorer, centre_iv_um, *, dxy=np.arange(-20, 21, 5.0), drot=np.arange(-3, 3.1, 1.5), dz=np.arange(-10, 11, 5.0)) -> tuple[float, np.ndarray]`
  - `icp(A, iv_cells, ex_cells, *, radii=(10, 7, 5), n_iter=8, min_pairs=20) -> np.ndarray`
  - `refine(A, iv_cells, scorer, centre_iv_um, *, use_icp=True) -> tuple[float, np.ndarray]`: the max of the scan score and the post-ICP score, with the matching affine.
- Produces (nulls):
  - `null_seeds(A, rng, n, r_range_um) -> list[np.ndarray]` (`br_search.shifted` with the range as an argument)
  - `end_distance(A_null, A_hit, centre_iv_um) -> tuple[float, float]`
  - `tissue_fraction(A, iv_grid, ex_tissue: Volume, n=5) -> float`: the share of an n³ lattice over the in-vivo extent that maps inside True tissue voxels.
- Produces (localscan):
  - `class LocalScanVerifier(iv_cells, iv_grid, ex_cells, ex_tissue: Volume, *, use_icp=True, n_near=30, near_um=(30, 150), n_far=30, far_um=(200, 600), reconverge_um=(20.0, 10.0), min_tissue=0.5, min_valid=10, seed=0)`, with `name = "localscan"`.
  - Method `verify(hits, prior) -> list[Verdict]`.
  - Rules from spec §5:
    - A null is valid when it has not reconverged and its tissue fraction is ≥ `min_tissue`.
    - "undetermined" when fewer than `min_valid` nulls are valid.
    - "pass" when the refined score is > the max of the valid nulls; otherwise "fail".
    - `notes` gets "truth may be close" when a near null's score is > 2× the far-null max.
  - Each hit's nulls are seeded from its *unrefined* affine (as in `br_search.verify`). Verdicts are returned in input order.

- [ ] **Step 1: Write failing tests:**
```python
def _perturbed(s):
    A = rotate_about(s.truth, 2.0, apply(s.truth, [s.iv_grid.centre_um])[0, 1:]); A[:3, 3] += (5.0, 7.0, -7.0); return A

def _hit(A): return Hit(affine=A, score=0.0, proposer="test")

def test_verifier_pass_and_fail():
    big = dict(ex_extent_um=(300, 1400, 1400))
    s = make_pair(seed=5, keep=0.3, **big); n = make_pair(seed=5, keep=0.0, **big)
    prior = Prior(ex_pia_side="z_max", iv_pia_side="first_slice")
    v = LocalScanVerifier(s.iv_cells, s.iv_grid, s.ex_cells, s.ex_tissue, n_near=10, n_far=10, min_valid=5)
    good = v.verify([_hit(_perturbed(s))], prior)[0]
    assert good.status == "pass" and good.refined_score > max(x.score for x in good.nulls if x.valid)
    vn = LocalScanVerifier(n.iv_cells, n.iv_grid, n.ex_cells, n.ex_tissue, n_near=10, n_far=10, min_valid=5)
    assert vn.verify([_hit(n.truth)], prior)[0].status == "fail"

def test_verifier_undetermined_on_small_ex():
    s = make_pair(seed=6, keep=0.3, ex_extent_um=(300, 400, 400))
    v = LocalScanVerifier(s.iv_cells, s.iv_grid, s.ex_cells, s.ex_tissue, n_near=0, n_far=10, min_valid=5)
    assert v.verify([_hit(_perturbed(s))], Prior(ex_pia_side="z_max", iv_pia_side="first_slice"))[0].status == "undetermined"
```
- [ ] **Step 2:** Run `uv run pytest tests/test_verifier.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `base.py`, `score.py`, `refine.py` and `nulls.py`.
- [ ] **Step 4:** Implement `localscan.py`.
- [ ] **Step 5:** Rerun. Expected: 2 passed in ≤ 3 min. If it is slower, vectorise `local_scan` over the 2025 poses before shrinking any grid.
- [ ] **Step 6: Commit** the seven files: `"neuromics-registration: local-scan verifier with near/far nulls"`.

---

### Task 7: QC, report, package exports

**Files:**
- Create: `neuromics_registration/qc.py`, `tests/test_qc.py`
- Modify: `neuromics_registration/__init__.py`

**Interfaces:**
- Consumes: `Verdict`, `NullResult` (Task 6); `Hit` (Task 4); `Volume`, `Prior` (Task 2); `apply` (Task 1).
- Produces:
  - `resample_ex_to_iv(ex: Volume, A, iv_grid: Grid, *, max_px=512) -> np.ndarray`: ex sampled at the in-vivo grid (downsampled laterally to ≤ `max_px`) through `A`, using linear interpolation with 0 outside.
  - `detections_figure(vol, pts_um, path, *, z_um=None, slab_um=15.0) -> Path`
  - `overlay_figure(iv: Volume, ex: Volume, A, path, *, n_bands=3, title="") -> Path`: rows = depth bands plus a full MIP; columns = in-vivo | ex | colour merge (in-vivo green, ex magenta).
  - `null_strip_figure(verdict, path) -> Path`: hit score vs near and far null scores. Invalid nulls are hollow, reconverged ones are marked.
  - `report(verdicts, iv, ex, out_dir, *, prior, hits_by_proposer: dict[str, list[Hit]], n_overlays=3) -> Path` writes:
    - `SUMMARY.md`: prior incl. notes; per-proposer top-K table with score, rot, scale, f, centre and edge flags; verdict table with status, refined score, null max/median/count per group, and notes; links to the figures.
    - `run.json`: everything as lists.
    - Numbered PNGs: `01_overlay_<proposer>_<rank>.png`, `02_nulls_…`.
    - Passed verdicts come first, then the highest-scoring failures.
  - All figures: 200 dpi, label fontsize ≥ 14, µm axes.
  - `__init__.py` exports `io, detect, propose, validate, qc, synth, Prior, Volume, Grid, Hit, Verdict`, and its docstring holds the spec §1 usage example.

- [ ] **Step 1: Write a failing test:**
```python
def test_report_writes_summary(tmp_path):
    s = make_pair(seed=7, render=True, ex_extent_um=(200, 400, 400))
    h = Hit(affine=s.truth, score=1.0, proposer="cellfft", params=dict(mirror=False, rot_deg=30.0, scale=0.8, f=0.9, centre_ex_um=[0, 0], edge=["scale"]))
    nulls = [NullResult("far", s.truth, s.truth, 1.0, 300.0, 0.0, 0.9, True)]
    v = Verdict(hit=h, refined_affine=s.truth, refined_score=9.0, status="pass", nulls=nulls, notes=[])
    p = report([v], s.iv, s.ex, tmp_path, prior=Prior(ex_pia_side="z_max", iv_pia_side="first_slice"), hits_by_proposer={"cellfft": [h]})
    text = p.read_text()
    assert "pass" in text and "scale" in text and (tmp_path / "run.json").exists()
    assert len(list(tmp_path.glob("0*_*.png"))) >= 2
```
- [ ] **Step 2:** Run `uv run pytest tests/test_qc.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `qc.py` and update `__init__.py`.
- [ ] **Step 4:** Rerun. Expected: 1 passed. Open one overlay PNG and check that the in-vivo and ex blobs coincide at the truth pose. This is the visual check of the convention.
- [ ] **Step 5:** Run the full suite with `uv run pytest -v`. Expected: all passed (GPU tests skipped only on a machine without a GPU).
- [ ] **Step 6: Commit:** `qc.py`, `__init__.py`, `tests/test_qc.py`: `"neuromics-registration: QC + report"`.

---

### Task 8: Parity on 697L

**Files:**
- Create: `scripts/parity_697L.py`, `derivatives/neuromics_parity/SUMMARY.md` (written by the script and committed; the PNGs are committed only if `.gitignore` allows)

**Interfaces:**
- Consumes: the whole package.
- Inputs: the 697L caches in `derivatives/alignment_697L/`.
  - `cache/iv.npy`: (2, 350, 512, 452), green = [0].
  - `cache/pts_iv_green.npy`: slice, y px, x px, snr.
  - `cache/pts_ex_ch1.npy`: z, y, x µm.
  - `cache/ex_b4.npy`: (5, Z, Y, X), 1.7036 µm px, 2 µm z.
  - `cache/ex_mask_b4.npy`.
  - `cache/ncc_target.npz`: T, mt, dep; 3.41 µm px.
- In-vivo frame: voxel (2.0, 1.0, 1.0). The nominal 1 µm/px means scale = ex µm per in-vivo px, as in the scripts. Slice 0 = pia (`first_slice`); ex pia `z_max`. Script affines are already in this frame (raw slice µm, px, px).
- Use cached script points and targets so that the parity check isolates the proposers and verifier from detection. Then run a separate package-detection CellFFT row and report it without gating on it.

- [ ] **Step 0: Record the reference runs' settings.** Read the `.log` files next to `slab/ncc_gate.json`, `v/search_green_ch1_fine.json` and `v/fit_search_green_ch1_flow_0.json`, plus `derivatives/alignment_697L/SUMMARY.md`. Write down any non-default env (EXFLAT, IVROI, PGRID, POOL, SIGS, D0, BAND, S0/S1, DRIFT, ICP) in a 'reference settings' section of the parity SUMMARY. Run the package with matching settings; a Δ cannot be attributed to the package otherwise.
- [ ] **Step 1: PatchNCC gate.**
  - Build `Bands` with `invivo_bands(green, start_slice=40, stop_slice=340, band_slices=30)`.
  - Build `Planes` from `ncc_target.npz`, with `pia_z_um` from `pia_surface` of the mask.
  - Use `PatchNCC(..., patch_centres_px=((128, 256, 384), (150, 256, 362)), f_step=0.05, drift_um_per_um=0.05)` and a Prior with `axial_factor=(0.30, 0.60)`. These are 101's per-slice FS 0.6–1.2 and DRIFT 0.1 converted at 2 µm/slice; take D0 from Step 0.
  - Call `score_pose(False, rot, 0.7714, prior)` for `rot = 191.73 % 3 + 3k` over the full circle.
  - Expected (`slab/ncc_gate.json`): the best is within 3° of 191.7, score ≈ 29.17 (±5%).
- [ ] **Step 2: CellFFT.**
  - Prior: `lateral_scale=(0.72, 0.84)`, `axial_factor=(0.30, 0.46)`, `mirror=False`, `rotation_deg=(178, 198)`. Use `CellFFT(..., scale_ratio=1.04, f_step=0.04)`. This approximates the grid in `v/search_green_ch1_fine.json` (um 0.72–0.84 *linear* step 0.03, f 0.30–0.46, rot step 2); the geometric scale grid gives 0.779 where the script had 0.78, so allow the ±5%.
  - Expected: the top hit is at rot 188, um 0.78, f 0.42, centre ≈ (534, 1236) µm, z(slice 0) ≈ 602, score ≈ 68.0 (±5%).
- [ ] **Step 3: Verifier.**
  - Seed: the hit affine stored in `v/fit_search_green_ch1_flow_0.json["hit"]["affine"]`.
  - With `use_icp=False` and nulls near only (`n_far=0`, `min_valid=10`), expect scan ≈ 41.67 (±5%) and status pass. The near-null max of 9.94 reproduces only if `null_seeds` draws θ then r from `default_rng(0)` in `br_search.shifted`'s order right after the hit refine. If it does not match, compare the null median and the pass margin instead of the max.
  - With the default chain, the result must be the same order as `v/fit_final.json` (ICP 50.0 vs ICP-null max 3.7): status pass, margin > 5×.
- [ ] **Step 4: Report.**
  - Call `qc.report` on the step 3 verdict into `derivatives/neuromics_parity/`.
  - Append a parity table to SUMMARY.md: quantity | script | package | Δ% | ok.
  - Explain any Δ > 5% in the SUMMARY before declaring v1 done. Do not tune defaults to close a gap without recording it as a deviation.
- [ ] **Step 5:** Run `uv run python scripts/parity_697L.py`. Expected: the SUMMARY table shows every row ok, or each failing row has a written explanation.
- [ ] **Step 6: Commit:** `git add scripts/parity_697L.py derivatives/neuromics_parity/SUMMARY.md && git commit -m "neuromics-registration: 697L parity"`.
