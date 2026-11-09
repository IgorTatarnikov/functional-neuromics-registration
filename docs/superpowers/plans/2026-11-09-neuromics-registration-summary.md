# neuromics-registration v1: execution summary

Date: 2026-11-09. Branch `neuromics-registration` (commits a457ccb..44b4431).
Spec: `2026-11-09-neuromics-registration-design.md`. Plan: `2026-11-09-neuromics-registration.md`.
The work was executed subagent-driven: each task had a fresh implementer, a task review, and fix rounds where needed. The final whole-branch review was **stopped by the user before it finished**, so it has not happened.

## What was built

Package `neuromics_registration/` (repo root, flat layout, GPU/cupy). There are 20 synthetic tests (`uv run pytest tests`).

| Module | Contents |
|---|---|
| `io.py` | `Grid`, `Volume`, `from_array`, `read_tiff`, `read_nd2` (plane-by-plane, chunked binning, safe for 45 GB nd2), `bin_xy`, `orient_invivo` |
| `prior.py` | `Prior` (required `ex_pia_side` / `iv_pia_side`, ranges, grids, `depth_sign`) |
| `transform.py` | `apply`, `fit_affine`, `fit_affine_robust`, `pose_to_affine` (package convention), `affine_to_params`, `rotate_about` |
| `detect.py` | `cells`, `tissue_mask`, `pia_surface`, `invivo_bands`, `exvivo_planes` (deviations from the scripts listed in the docstring) |
| `synth.py` | `make_pair`: synthetic pairs with a known affine, as points or rendered volumes |
| `vote.py` | shared piece-vote: `pool_max`, `zscore_maxfilter`, `combine`, `top_peaks`, `dedupe`, `rank_per_combo` |
| `propose/` | `Hit`, `Proposer`, `edge_flags`; `CellFFT` (port of br_search); `PatchNCC` + `_ncc.MaskedNCC` (port of 101 / iaa2_search / pvb_fit landmarks) |
| `validate/` | `MatchScorer`, `local_scan`, `icp`, `refine`, null seeds / reconvergence / tissue fraction, `LocalScanVerifier` → `Verdict` with status `pass` / `fail` / `undetermined` |
| `qc.py` | `resample_ex_to_iv`, overlay figure (refined pose, depth bands + MIP, merge), null-strip figure, `report` (`SUMMARY.md` + `run.json` + numbered PNGs) |

## 697L parity (`scripts/parity_697L.py`, `derivatives/neuromics_parity/SUMMARY.md`)

All 32 rows are ok and none fail. Every reference number is read from the reference JSONs.
- **PatchNCC gate:** 29.17 at rot 188.73, an exact match to 101.
- **CellFFT:** 67.965 at the script's top pose, exact.
- **Verifier, scan only:** 41.67, with all 30 near-null scores and the refined affine matching.
- **ICP:** 49.98 vs null max 3.716.
- **Default chain** (scan then ICP): 49.98, margin 8.7×, pass with 51 valid nulls.
- **Package detection:** the same 2478 in-vivo and 56294 ex cells as the scripts. This row is not gated.

Three gaps are explained rather than exact:
- The CellFFT top hit lands at scale 0.812 instead of 0.78. The geometric grid has 0.8118 where the script's grid had 0.81.
- Rotations were limited to 178–198°.
- The default chain is seeded from `fit_final`'s seed.

## Open items, to triage before merge

- **Defect:** `PatchNCC._engine`'s FFT size only grows, so a standalone `score_pose` result depends on which scales ran earlier. It moved 3 of 120 gate rotations by up to 0.117. `propose()` and the gated rows are unaffected. The `_ncc.py` docstring overstates FFT-size independence.
- Bare `uv run pytest` fails collecting `scripts/`. Add `[tool.pytest.ini_options] testpaths = ["tests"]` and filter the napari/npe2 warnings.
- The committed parity overlay PNGs are about 7 MB each (200 dpi). CLAUDE.md asks for downsampled inspection copies.
- `derivatives/neuromics_parity/steps/*.pkl` caches results. Delete it before re-running parity after any package change. The parity NOTES hold hard-coded numbers from this run.
- Minor items, listed in full in the SDD ledger (`.superpowers/sdd/2026-11-09-neuromics-registration/progress.md`):
  - `fit_affine_robust` last-iteration A/keep mismatch.
  - No `ex_pia_side` validation in `detect` / `synth`.
  - `edge_um < px_um` empties the mask.
  - `cells` has no signed-int offset.
  - Untested helpers (`tissue_mask`, `pia_surface`, `invivo_bands`, `exvivo_planes`, `detections_figure`, `read_nd2`).
  - `read_nd2` assumes Z is the only extra axis.
  - `lateral_scales` loops forever for ratio ≤ 1.
  - The CellFFT edge test passes with a 13.2 µm error against a 15 µm tolerance.
  - The "truth may be close" note fires when the far-null max is ≤ 0.
  - Verifier tunables are not exposed.
  - The ex volume is copied to float32 for each overlay.
  - Overlay filenames can collide.

## Rulings made during execution (decided without the user; with cost if wrong)

1. `make_pair` drops jittered true cells outside the in-vivo extent. Cost: slightly fewer true cells near slice 0.
2. Work was done in place on the branch, with no worktree. Cost: risk of staging unrelated files (only named files were staged).
3. A noise pair (`keep=0`) gets `0.3 × n_inside` spurious cells. Cost: its density differs from real pairs.
4. `exvivo_planes` downsamples by an integer block mean (reproduces 101 exactly). Cost: the plane pixel can differ from the requested `px_um`.
5. Detection stays on the CPU, like the reference scripts. Cost: slower on big volumes.
6. `cells(mask=)` accepts an array or a `Volume`. Cost: none.
7. CellFFT depth window = `pia + depth_sign·[lo, hi]`. The plan's sign was wrong. Cost: if wrong, the window excludes the truth.
8. `CellFFT.score_pose` takes an extra `prior=` argument. Cost: none.
9. The grid-edge flag includes depth. Cost: spurious flags near window bounds.
10. Single-valued (pinned) axes are never edge-flagged. Cost: a wrong pinned value goes unflagged.
11. `params["centre_ex_um"]` stays the pooled-peak centre (for parity); the pose centre comes from `Hit.affine`. Cost: about 20 µm off if read from params.
12. PatchNCC f and d0 come from the fitted affine snapped to the grid, not the medians. Cost: they can differ from the per-patch majority.
13. The PatchNCC landmark fit needs ≥ 3 non-collinear patches, else it falls back to A0 plus the mean offset. Cost: a weak 2-patch tilt estimate is lost.
14. Null seeds follow `br_search.shifted`'s RNG order. Cost: none beyond parity depending on it.
15. QC labels an invalid null with ≥ 50% tissue as "reconverged". Cost: mislabels if a non-default `min_tissue` is used.

## Next step options

- Re-run the final whole-branch review.
- Fix the `score_pose` defect and the pytest config first, then review.
- Leave the branch as is.

## Final review (2026-11-09, re-run): with fixes -> fix round 1 done

Verdict: ready to merge with fixes. Full findings in the SDD ledger. Fixed in round 1:
1. Far-null floor (user ruling): `LocalScanVerifier(min_valid_far=10)`. Fewer valid far nulls gives "undetermined"; `n_far=0` skips the check. The test now keeps near nulls on and asserts that the far floor alone blocks "pass". The 697L default chain had 24/30 valid far nulls, so it is unaffected.
2. `iv_pia_side` is applied by `orient_invivo` in the documented flow. The `Prior` docstring says no stage applies it.
3. The usage example in `__init__` now runs. `tissue_mask` returns a `Volume`. `tests/test_pipeline.py` runs the example on a synthetic stack stored last-slice-at-pia, and it fails if the flip is skipped.
4. `[tool.pytest.ini_options]` sets testpaths and the npe2/pydantic warning filters. Bare `uv run pytest`: 21 passed, no warnings.

Fix round 2:
- New `preprocess.py`: `positive` (br_cells' `v - v.min() + 1`) and `invivo_mask` (br_cells.iv_mask), now in the usage example, the pipeline test and the parity detection row. On 697L the package gives 2478/2478 in-vivo cells, max position difference 0.0.
- `qc` builds `matplotlib.figure.Figure` objects without pyplot, so the caller's backend is not switched. A test fails if `matplotlib.use` comes back.

Fix round 3:
- PatchNCC: the mask-overlap counts are rounded (`cp.rint`). `score_pose` no longer depends on the engine's FFT size; a test fails without the fix. 697L gate: 116/120 rotations match 101 to 1e-4 and the rest are within 0.047 (was 0.117). The top hit and margin are exact.
- Verifier (user ruling): `LocalScanVerifier` (grid scan + ICP + mutual-NN z) is replaced by `DescentVerifier`. It runs coordinate descent on the direct density score, ported from 133 refine2. Changes from 133:
  - lateral drift and f are added to the swept parameters;
  - three kernel levels, coarse to fine.
  - `refine.py` and `score.py` are deleted.
- 697L results:
  - about 16 s per hit, against 402 s for scan + ICP;
  - from fine #0: pass, pose within 2.3 µm of br_fit's verified pose;
  - from flow #0: pass, within 5.4 µm;
  - parity 29 rows, 0 failing.
- Measured limits:
  - Capture is about 30 µm (10 µm with the fine kernel alone).
  - From the PatchNCC landmark hit (f 0.333 vs 0.421, no drift) the result passes (z 12.3 vs null max 4.3), but the pose stays 26 µm (median) off. The old scan + ICP also stalled there.
  - On noise, the hit beats all nulls with chance 1/(valid nulls + 1).
- Overlay PNGs are committed as ÷3 downsampled copies (~1.2 MB each; 48c1eda).

Fix round 4 (PatchNCC landmark seed):
- Why the PatchNCC hit's affine was 28 µm off on 697L: not the descent. Re-seeding with f corrected alone did not converge either. Per-band free NCC depth slopes were 0.41–0.45 in all 9 patches (truth 0.421), so the NCC data was right and `landmark_affine` lost it. Two causes:
  - no drift axis: one shared lateral position per patch for all bands, which pushed every patch to f 0.30–0.35;
  - adding drift alone did not help: shifting the bands wraps their invalid (−1) borders into the area the per-combo z-score counts as valid (`Sm > -0.5`), which inflates the sd, so drift 0 kept winning.
- Fix: `landmark_affine` sweeps the score's drift grid, z-scores where every shifted band is valid, and places each band's landmark at the peak minus its shift. The drift roll sign now undoes the drift, so landmark `drift` is physical; the grid is symmetric, so scores are unchanged.
- 697L: seed 7.0 / 16.0 µm (median / max) from affine_icp, f 0.406; DescentVerifier then reaches 0.7 / 1.8 µm, z 36.46 (36.54 at the truth).
- `synth.make_pair(drift=...)` adds a linear axis drift. A new test recovers the drift column; it fails on the old landmarks (drift column ≈ 0, 14.9 µm median vs 8.3).
- The joint-step idea is dropped: the descent stall was a true local maximum caused by the seed, and `f_lim` was never reached.
