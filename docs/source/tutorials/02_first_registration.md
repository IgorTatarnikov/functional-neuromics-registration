# Your first registration

In this tutorial you register a synthetic in-vivo / ex-vivo pair. The true pose is known, so you can check the result.
The code follows `tests/test_integration/test_pipeline.py`, so it stays in step with the package.

## Make a synthetic pair

{func}`neuromics_registration.synth.make_pair` scatters cells in an ex-vivo box. It samples part of them, under a known
affine, into an in-vivo field of view, adds spurious cells, and renders both sides as volumes:

```python
import logging
import numpy as np
import neuromics_registration as nr

logging.basicConfig(level=logging.INFO)  # stage progress

s = nr.synth.make_pair(
    seed=4,
    render=True,
    rot_deg=200.0,
    keep=0.6,
    ex_extent_um=(260, 1400, 1400),
)
iv = nr.Volume(
    s.iv.data[::-1], s.iv.voxel_um
)  # as acquired: the pia is at the last slice
```

`s.truth` is the 4x4 affine from in-vivo um to ex um. `iv` is flipped so that it looks like an acquisition that ended at
the brain surface.

## Describe what you know: the prior

A {class}`~neuromics_registration.Prior` states the frame facts: which side of each stack faces the pia. It also sets the
ranges the search covers. Narrow ranges keep the run short:

```python
prior = nr.Prior(
    ex_pia_side="z_max",
    iv_pia_side="last_slice",
    mirror=False,
    rotation_deg=(190, 210),
    lateral_scale=(0.74, 0.86),
    axial_factor=(0.8, 1.0),
    depth_window_um=(20.0, 60.0),
)
```

## Register

{func}`neuromics_registration.register` runs the whole chain: orient, detect cells, propose, verify and report.

```python
run = nr.register(
    iv,
    s.ex,
    None,
    prior,
    "runs/synthetic",
    top_k=1,
    planes_kw=dict(px_um=4.0),
    verifier_kw=dict(n_near=10, n_far=10, min_valid=5, min_valid_far=5),
)
print(run)
for v in run.verdicts:  # passed first, best first
    print(v.summary())
```

Each proposer returns `top_k` candidates. Each candidate gets one {class}`~neuromics_registration.Verdict`: `pass`,
`fail` or `undetermined`. The null counts are lowered here because the synthetic ex volume is small.

## Check against the truth

```python
best = run.verdicts[0]
med, mx = nr.transform.pose_distance(best.refined_affine, s.truth, s.iv_grid)
print(f"{best.status}: median {med:.1f} um, max {mx:.1f} um from the truth")
```

A passing pose should land within a few micrometres of the truth.

## Look at the report

`runs/synthetic/` now holds `SUMMARY.md`, `run.json` and the figures: overlays of the in-vivo stack on the resampled ex
volume, and the null score strips. Open `SUMMARY.md` first.

## Next steps

- {doc}`../how_to/register_your_data` applies the same call to real stacks.
- {doc}`../explanation/propose_and_verify` explains what a verdict means.
