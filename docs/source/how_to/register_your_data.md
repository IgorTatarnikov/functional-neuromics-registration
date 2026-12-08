# Register your own data

## Load the volumes

Arrays are `(z, y, x)` and voxel sizes are micrometres `(vz, vy, vx)`. Declare the in-vivo voxel size when you read the
stack. Read the ex-vivo channels in one pass, binned laterally:

```python
import neuromics_registration as nr

iv = nr.io.read_tiff("green.tiff", voxel_um=(2.0, 0.75, 0.75))
ch = nr.io.read_nd2(
    "20x.nd2", channels=(0, 1), bin_xy=4
)  # e.g. DAPI 0, EGFP 1
```

## Set the prior

Two fields are required: the pia side of each stack. Everything else is a search range, and the defaults are wide
enough to take hours. Narrow them to what the setup allows:

```python
prior = nr.Prior(
    ex_pia_side="z_max",
    iv_pia_side="first_slice",
    mirror=False,
    rotation_deg=(170, 210),
    lateral_scale=(0.92, 1.15),
    axial_factor=(0.30, 0.55),
)
```

- `lateral_scale` is ex um per *declared* in-vivo um, so it also absorbs an uncertain in-vivo pixel size. See
  {doc}`../explanation/conventions`.
- Set `depth_window_um` when the in-vivo stack starts well below the pia.
- `mirror=None` searches both handednesses.

## Run

```python
run = nr.register(
    iv,
    ch[1],
    ch[0],
    prior,
    "derivatives/<dataset>/run1",
    cache_dir="derivatives/<dataset>/cache",
    verifier_kw=dict(min_margin=1.5),
)
```

- The third argument is the volume used to make the ex tissue mask, such as DAPI or autofluorescence. Pass `None` to use
  the ex volume itself.
- `cache_dir` stores the ex cell detections, so a rerun with a different prior skips that step.
- `min_margin` raises the bar for a pass: the refined hit must score at least that many times the best valid null.

## Without an ex tissue mask

`tissue_mask=False` uses the entire ex stack. Only the `cellfft` proposer works then, because PatchNCC needs the pia
surface, which comes from the mask:

```python
run = nr.register(
    iv, ch[1], None, prior, out_dir, proposers=("cellfft",), tissue_mask=False
)
```

If you know the pia position, pass `planes_kw=dict(pia_z_um=...)` to keep PatchNCC.

## Read the result

`run.verdicts` is sorted with passes first, best first. `run.verdicts[0].refined_affine` is the pose.
`run.summary_path` points to the report's `SUMMARY.md`.
