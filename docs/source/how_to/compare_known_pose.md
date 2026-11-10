# Compare with a known pose

Use {func}`neuromics_registration.transform.pose_distance` to measure how far a result is from a reference affine, such
as a manual landmark fit. It maps a lattice spanning the in-vivo grid through both affines and returns the median and
maximum distance in ex um:

```python
med, mx = nr.transform.pose_distance(run.verdicts[0].refined_affine, A_ref, iv.grid)
```

Both affines must use the same in-vivo frame. If the reference was made with another declared voxel size, or on a
cropped stack, convert it first with {func}`neuromics_registration.transform.reframe`:

```python
A_ref = nr.transform.reframe(A_old, iv_voxel=((2.0, 1.0, 1.0), (2.0, 0.75, 0.75)),  # (old, new) declared voxel
                             iv_origin_um=(40 * 2.0, 0.0, 0.0))                        # new stack starts at slice 40
```
