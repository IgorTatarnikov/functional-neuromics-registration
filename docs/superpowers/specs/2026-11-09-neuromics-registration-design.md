# neuromics-registration: design

Date: 2026-11-09. Branch `neuromics-registration`. Status: draft, waiting for the user's approval.

## 1. Intent

Thirteen in-vivo → ex-vivo datasets were registered with about 170 one-off scripts. Each dataset was solved with its own mix of
env-var-driven code. The lessons are now stable. They are written up in the deck
`reports/registration_techniques/index.qmd`, the synthesis report
`derivatives/registration_synthesis/SUMMARY.md` (branch `registration-synthesis`, §6) and the playbook memory.
This package turns that workflow into a small, modular Python API. Dataset #14 then becomes a short script
instead of a new research project.

The workflow (from the deck):

```
in-vivo stack + ex-vivo volume + Prior (what the user knows about mounting, orientation, scale)
   → interest points / image features (sized per dataset, with QC)
   → one or more proposers   (each: pose grid → its own ranked top-K hits, each hit a full affine)
   → one validator           (refine each hit locally; refine nulls the same way; pass = beats the nulls)
   → QC                      (overlay at the refined pose + null strip + markdown summary)
   → verified affine (in-vivo µm → ex µm)
```

Intended use (illustrative; names may change, the shape should not):

```python
import neuromics_registration as nr

iv = nr.io.read_tiff("green.tiff", voxel_um=(2.0, 0.75, 0.75))              # (z, y, x) in µm
ex = nr.io.read_nd2("20x.nd2", channel=1, bin_xy=4)
prior = nr.Prior(ex_pia_side="z_max", iv_pia_side="first_slice",
                 lateral_scale=(0.55, 0.97), axial_factor=(0.6, 1.05), mirror=None)

ex_tissue = nr.detect.tissue_mask(ex_background)
iv_cells = nr.detect.cells(iv, soma_um=8.0)
ex_cells = nr.detect.cells(ex, soma_um=8.0, mask=ex_tissue)

hits_cells = nr.propose.CellFFT(iv_cells, ex_cells, ex_tissue).propose(prior, top_k=20)
hits_ncc   = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), nr.detect.exvivo_planes(ex, ex_tissue, prior)).propose(prior, top_k=20)

verdicts = nr.validate.DescentVerifier(iv_cells, iv.grid, ex_cells, ex_tissue).verify(hits_cells + hits_ncc, prior)
nr.qc.report(verdicts, iv, ex, out_dir="derivatives/<dataset>/neuromics_run1")
```

## 2. Goals, non-goals, anti-goals

**Goals**
- A Python API (no GUI). Modules: io, interest-point detection, proposers, validators, QC, plus a few supporting modules (§4).
- Slab geometry only. Section data (coronal or horizontal) is turned into a slab-like volume by a separate preprocessing step
  (cut-face frame + stacking, scripts 131/133) and then enters through the same input.
- Two proposers in v1: **3D cell FFT** (`scripts/br_search.py` search, `scripts/pvb_cellfft.py`) and **patch-vote masked NCC**
  (`scripts/101_br_ncc.py` and `scripts/iaa2_search.py`, with landmark → affine from `scripts/pvb_fit.py`).
- One validator in v1: **local-scan cell-match verifier** with near and far nulls (`br_search.Scorer/local_scan/icp/verify`,
  `pvb_fit`).
- Proposers share one interface, and so do validators. Adding a method means adding one class.
- Every function is explicit: all parameters are keyword arguments with documented units, there are no env vars, no module-level
  mutable config (unlike `Q.D0 = ...` in the scripts), and each function does one job.
- Output: the verified 4×4 affine (in-vivo µm → ex µm) plus QC.

**Non-goals (v1)**
- Non-linear refinement (TPS etc.).
- The ROI correspondence table (spec Module 2's second output).
- Section geometry, cut-face framing, laminar or stack3d proposers, coordinate-descent refine (refine2; it was for sections).
- Vessel-map and per-plane (script 29) proposers. The interface must allow them later.
- Feasibility checks (swap test, containment, density check). A swap test is just a proposer run with another animal's ex volume.
  The API allows it, but there is no dedicated function.
- CPU fallback. GPU (cupy) only for now; CPU versions will be added later, function by function.
- Lab-specific config systems, a CLI, a GUI.

**Anti-goals (a failure even if it runs)**
- Silently changing a working recipe. Defaults must reproduce the scripts' numbers (§8). Any deliberate deviation is listed in the
  module docstring.
- Guessing frame facts. `Prior.ex_pia_side` and `Prior.iv_pia_side` are required and have no defaults. Pia side was wrong in three datasets.
- Ranking hits from different proposers against each other on proposer scores. Their scales differ, so one proposer would fill a pooled top-K.
- A verifier result that does not show its nulls, or nulls refined differently from the hit.
- Clipped or capped scores. Report raw scores.

## 3. Constraints

- `uv` package manager. `UV_PROJECT_ENVIRONMENT=~/.venvs/in-vivo-data` (the repo is on exFAT and cannot host a venv).
  `pyproject.toml` currently has no `[build-system]` or package entry. Add the package as `neuromics_registration/` at the repo root (no src layout; user 2026-11-09)
  (distribution name `neuromics-registration`) in this repo. The builder settles the pyproject mechanics.
- Available deps: numpy, scipy, cupy, scikit-image, tifffile, nd2, h5py, matplotlib. No new heavy deps without a reason.
- Commit on branch `neuromics-registration`. There is no remote, never push. Stage only package / test / doc files: the tree has
  unrelated modified scripts and untracked `.db` and derivatives files.
- Tests are minimal and use synthetic data. They need a GPU; skip cleanly if cupy cannot see a device.
- Per CLAUDE.md: keep downsampled images for visual inspection, and write large-run outputs to their own directory with a markdown summary.

## 4. Modules

```
neuromics_registration/        (repo root, flat layout)
  __init__.py
  io.py          Volume dataclass; read_tiff, read_nd2, read_bdv_h5, from_array; bin_xy
  prior.py       Prior dataclass + grid builders (rotations, scales, fs, mirrors) + validation
  transform.py   apply, fit_affine, fit_affine_robust, pose_to_affine, affine_to_params, rotate_about
  detect.py      cells (flat-field + 3D DoG + MAD peaks), tissue_mask, pia_surface,
                 invivo_bands, exvivo_planes (pia-flattened target planes)
  vote.py        shared piece-vote: pool_max, combine, top_peaks, dedupe, per_combo_rank
  propose/
    base.py      Hit dataclass, Proposer protocol
    cellfft.py   CellFFT
    patchncc.py  PatchNCC
  validate/
    base.py      Verdict dataclass, Validator protocol
    descent.py   DensityScore (133 direct z), descend (coordinate descent)
    nulls.py     null_seeds(near / far), reconvergence distance, tissue-overlap check
    verifier.py  DescentVerifier
  synth.py       synthetic pairs with a known affine (points and rendered volumes)
  qc.py          detection MIPs, overlay at a pose, null strip, report (markdown + numbered PNGs)
tests/           4 tests (§7)
scripts/parity_697L.py   (outside tests; §8)
```

### 4.1 Data model

- `Volume(data: np.ndarray (z, y, x), voxel_um: tuple[3], name: str)`. In-vivo slice order is normalised at load from
  `Prior.iv_pia_side`, so that z index 0 is nearest the pia. Ex volumes stay as stored; the depth sign comes from `Prior.ex_pia_side`.
- Points: `np.ndarray (N, 3)` in µm (z, y, x) of their own volume, plus an optional `(N,)` SNR array.
- **Coordinate convention** (one for the whole package): an affine `A` (4×4) maps in-vivo µm (z = depth below slice 0,
  y, x) to ex µm (z, y, x) of the ex array. In-vivo lateral µm are nominal when px size is unknown; the lateral-scale grid absorbs the
  error, so scale = ex µm per nominal in-vivo µm. The scripts use mixed conventions (`br_search` raw slice/px with a C0
  offset, `pvb_fit` in-vivo µm); ports must convert.
- `Prior` fields:
  `ex_pia_side: "z_min" | "z_max"` (required); `iv_pia_side: "first_slice" | "last_slice"` (required);
  `lateral_scale: (lo, hi)`, `axial_factor: (lo, hi)` (ex µm per in-vivo µm in depth, `f` in the scripts);
  `rotation_deg: (lo, hi)` default (0, 360); `mirror: bool | None` (None = try both);
  `depth_window_um: (lo, hi) | None` (ex depth below pia of in-vivo slice 0); `tilt` grid default (0, 0);
  free-text `notes` (channel pairing, mounting) that is copied into the report. Each range can be widened
  (the synthesis report's "release" rule). Grid steps are proposer parameters, not prior fields.
- `Hit(affine: 4×4, score: float, proposer: str, rank: int, params: dict)`. `params` holds the grid point (mirror, rot, scale, f,
  per-piece scores / landmarks), so the result can be inspected later.
- `Verdict(hit, refined_affine, refined_score, near_nulls, far_nulls, null_end_distances_um, null_tissue_fraction, passed, notes)`.

### 4.2 Interfaces (my call: features are bound at construction, so `propose`/`verify` signatures are identical)

```python
class Proposer(Protocol):
    name: str
    def propose(self, prior: Prior, top_k: int) -> list[Hit]: ...      # ranked within this proposer only

class Validator(Protocol):
    name: str
    def verify(self, hits: list[Hit], prior: Prior) -> list[Verdict]: ...
```

Each proposer is built from the features it needs (cells, bands, planes, masks), which are computed explicitly by `detect` beforehand.
A future vessel or per-plane proposer adds a class with its own constructor. The verifier sees concatenated per-proposer top-K lists.
The refined verifier score is the only number compared across methods.

### 4.3 Shared vote step (`vote.py`)

Both proposers split the in-vivo data into pieces, compute one score map per piece over all translations in a common frame
(the FOV centre in ex coordinates), apply a tolerance max-filter, combine and take peaks. The combine rule is an explicit argument,
because the recipes differ and must not be merged silently:
- CellFFT: max-pool by `POOL=(2,3,3)` blocks of 6 µm voxels (≈ ±18 µm z, ±27 µm lateral) plus a 3-cell max filter, then a raw **sum**.
- PatchNCC: per patch, z-score over valid translations, max-filter ±`TOL=15` µm, then the **mean** over patches.

Peak picking: top 3 per pose with suppression, then dedupe (60 µm, 15°, same mirror) and optional per-combination ranking
(`PER`: top-n per (mirror, scale, f)). PER stopped small-footprint corners filling the top-K on 695LR.

### 4.4 Per-piece landmarks → affine (shared, in `transform.py`)

Every hit leaves its proposer as a full affine:
- CellFFT already does this: for each piece, take the best offset in a window `LMWIN=(3,5,5)` voxels around the peak, place a landmark at the
  piece centroid, and fit by least squares (gives tilt + shear). See the `br_search.search` tail.
- PatchNCC hits carry only (mirror, rot, scale, centre). For each patch × band, find the best (d0, f) z-scored NCC peak within
  `RAD` of the predicted patch centre, place a landmark there, and fit robustly (iterative MAD rejection, 4·MAD, 5 iterations) as in
  `pvb_fit.landmarks` and `fit_lm`. Use `landmarks_core.fit_affine` for the depth-ill-conditioned fallback (< 30 µm z spread).

> **Amended 2026-11-09 (fix round 4).** The landmark search also sweeps the score's drift grid, z-scores each (d0, f, drift)
> map only where every drift-shifted band is valid, and places each band's landmark at the peak minus that band's drift shift.
> Without this, 697L's PatchNCC landmarks chose f 0.30–0.35 (truth 0.42) and the affine was 28 µm off, outside the verifier's capture.

## 5. Recipes to port (defaults = the 697L / IAA recipes)

**detect.cells**: `pvb_cells` v1 as used by `br_cells.py`: flat-field, 3D DoG at r≈4 µm, local maxima > THR·MAD
(THR 5–6). The size parameter is explicit; the playbook says to size it per dataset, and soma size is *not* a scale prior.
`tissue_mask`: background channel smoothed (1, 12, 12) px > 0.4 × tissue median, eroded (`br_cells.ex_mask`).
`pia_surface`: top tissue plane on the pia side, median 15 + gaussian 5 px (`br_search.ex_surface`).
`invivo_bands`: bands of `BAND=30` slices, DoG 2/15 µm of `log1p`, z-scored in the valid mask (`101.template`).
`exvivo_planes`: ex resampled every `DZ=4` µm below the flattened pia, running mean over ~one band thickness, same DoG,
z-scored in tissue minus a 50 µm edge (`101.target`).

**CellFFT** (`br_search.search`, `ex_volumes`, `pieces`): 6 µm voxels; C blur σ (6,4,4) µm, E blur σ (6,30,30) µm;
tissue-normalised density with OCC 0.1; `z = (C − E) / sqrt((E + 0.25·ρ·n)·Σg²)`; pieces = 3 depth bands × 2×2 lateral tiles, ≥ 20 cells each;
rotation step 2°; grids from the Prior. Options kept but off by default: TILTS, ANISO, IVTILT, ZPRIOR (= `Prior.depth_window_um`), LPRIOR.

**PatchNCC** (`101_br_ncc.py` + `iaa2_search.Search`): Padfield masked NCC by FFT; 3×3 overlapping patches of `PS=192` px;
`MIN_OV 0.7`; per patch the max over (d0, f, drift); D0 0–160 step 10 µm, FS from the Prior, DRIFT 0.1 ex µm per *slice* by default (= 0.05 per in-vivo µm at 2 µm slices; 101's FS are per slice too) (697L needed it;
whether it is necessary is unverified); rotation step 3°.

> **Superseded 2026-11-09 (user ruling after the final review):** the refine below (local scan + ICP, mutual-NN match_z) is replaced
> by `DescentVerifier`: coarse-to-fine coordinate descent on 133 refine2's direct density score (`validate/descent.py`), with
> drift and f added to the swept parameters. The local scan cost ~400 s per hit on 697L; the descent ~16 s. Nulls, validity and
> the pass rule below are unchanged, plus `min_valid_far` (fewer valid far nulls -> undetermined).

**LocalScanVerifier** (`br_search.Scorer/local_scan/icp/refine/verify`):
- `match_z`: mutual NN at 5 µm with metric weights W=(0.5,1,1); chance p_i from the ex density in a 15 µm ball;
  `z = (matched − Σp) / sqrt(Σp(1−p))`.
- Refine chain (default = the synthesis report's working form): `local_scan` (±20 µm lateral in 5 µm steps, ±10 µm depth in 5 µm steps,
  ±3° in 1.5° steps about the FOV centre, i.e. 2025 poses), **then** cell ICP (radii 10, 7, 5; ≥ 20 pairs; `br_search.icp`). The score is the
  max of the scan and post-ICP scores. ICP is on by default because landmark seeds carry grid-step tilt/scale/f errors that the scan alone does
  not fix (695R synthetic: scan 13.0 vs truth 34). `icp=False` reproduces the scan-only form. The hit and every null always use the same chain.
- Nulls: 30 near seeds (hit shifted 30–150 µm laterally, random direction) **and** 30 far seeds (200–600 µm). Both go through the identical refine.
  Report for each null where it converged and how far that is from the refined hit; a null ending within the hit's basin is flagged
  "reconverged" and is not a competitor. Report the fraction of each null FOV inside ex tissue, because far nulls on a small ex volume
  fall off the tissue and score falsely low.
- **Valid null**: did not reconverge (end point > 20 µm lateral / 10 µm z from the refined hit) and ≥ 50% of its mapped FOV lies in ex tissue.
- **Pass rule**: `Verdict.status` is one of `"pass" | "fail" | "undetermined"`. Pass = refined hit score > max over **all valid nulls,
  near and far**. Fail = some valid null scores at least as high. Undetermined = fewer than 10 valid nulls (e.g. a small ex volume where far
  seeds fall off the tissue). Report the hit, max, median and count for each null group separately. A near null far above the far nulls
  is flagged "truth may be close".
- **Grid-edge flag** (the release rule is not automated): any top-K hit whose scale, f, depth or rotation lies on the edge of its Prior range
  is flagged in the Hit, `SUMMARY.md` and QC as "widen this range and re-run". 697L only solved after f was extended below its 0.6 floor.

## 6. QC (`qc.py`)

The user's first look is **the overlay of in-vivo vs ex at the hit pose**. For each verdict (passed ones first, then the top failures):
- Ex resampled into the in-vivo frame at the *refined* affine. Shown at 3–4 depth bands plus a full MIP: in-vivo | ex | colour merge.
- A strip plot: refined hit score vs near nulls vs far nulls, with reconverged nulls marked.
- Detection QC: slab MIPs with detected cells circled, for both sides, written by `detect` helpers when asked.
- Figures at 200 dpi, large labels, µm axes, numbered files (`01_overlay_hit0.png`, ...). Downsample the volumes for figures.
- `report(...)` writes `SUMMARY.md` (prior, grids, per-proposer top-K table, verdicts, figure links) and `run.json`
  (all hits, verdicts and affines) into the run directory.
- GT rule (from TK179): GT is never used for estimation. If a GT is available it appears only in a separate post-hoc figure.

## 7. Tests (minimal, synthetic)

`synth.py` builds a pair with a known affine: an ex cell cloud at realistic density in a slab, a random affine (rotation, scale, f,
small tilt, optional mirror), in-vivo cells = 30% of the ex cells inside the mapped FOV mapped back with jitter (4 µm z, 2 µm lateral),
plus spurious cells; rendered Gaussian-blob volumes with noise for the image path. Four tests:
1. `transform`: affine round trip, and the robust fit recovers the truth with 30% outlier landmarks.
2. `CellFFT` puts a hit within (15 µm, 3°) of the truth in its top-5 on a synthetic pair, using a narrow prior so it is fast.
3. `PatchNCC`, same check on the rendered synthetic volumes.
4. `LocalScanVerifier` passes a perturbed-truth seed (7 µm, 2°, 5 µm z off) and fails a seed on a pair with no shared cells.

## 8. Parity (outside the tests, one script)

`scripts/parity_697L.py` runs the package on 697L (Brant, `derivatives/alignment_697L/`) and compares with the script results:
- PatchNCC gate at the known lateral pose (`slab/ncc_gate.json`: truth rot 191.7, um 0.771; best 29.17 vs runner-up rotations).
- CellFFT search top hits vs `v/search_green_ch1.json` / `v/search_green_ch1_fine.json`.
- Verifier, scan-only (`icp=False`) on that hit vs `v/fit_search_green_ch1_flow_0.json` (scan 41.67, near-null max 9.94). Default chain
  (scan + ICP) vs `v/fit_final.json` (ICP 50.0, ICP-null max 3.7; made by `br_fit.py` from fine-search hit #0, so compare the order of
  magnitude and the pass margin, not exact numbers).
- Optional second: IAA1145942 PatchNCC (8.12 vs 3.71, `alignment_IAA1145942/v2/patchvote_real_green.json`).
Results go to `derivatives/neuromics_parity/` with a SUMMARY.md. Numbers within a few percent count as parity; larger differences
must be explained before v1 is called done.

## 9. Left to the builder

- pyproject mechanics (build backend, flat-layout packaging, pytest config), and which `io` readers beyond tiff and nd2 make v1.
- Internal function boundaries within each module, GPU memory handling, batching over rotations.
- Exact synthetic sizes, as long as the tests run in about a minute each on the GPU.
- Whether `vote.py` and the landmark → affine helper are separate files or folded into `propose/base.py`, whichever reads better.

## 10. Calls made by Claude (not explicitly agreed by the user)

- Import name `neuromics_registration`, directory at the repo root (user: no src layout). The branch comes off `pvb062-v3`, not `main`, because `main` lacks the reference scripts.
- Features are bound at proposer/validator construction, so `propose(prior, top_k)` and `verify(hits, prior)` are uniform.
- Pass rule: beat all valid nulls (near + far, reconvergence and ≥ 50% tissue filters), with a third status "undetermined" if fewer than 10 are valid.
- Verifier refine = local scan then ICP by default (synthesis working form); `icp=False` gives the scan-only form.
- Grid-edge hits are flagged for the user to widen; nothing re-runs automatically.
- Parity on 697L for both proposers (one loader), and IAA1145942 optional.
