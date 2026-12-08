# Review the time-course cell matches

The cells recorded as time courses are the ones analysed downstream, so each needs a checked ex-vivo partner (or a
checked "no partner") before cell types are assigned from the ex-vivo data. {func}`neuromics_registration.review`
opens a napari window that presents the automatic matches on the time-course planes as candidates to accept or
reject, lets you set partners by hand, and lets you add cells the detector missed. Every decision is saved to a CSV.

## Straight after registering

Pass the time-course planes to `register` (name, mean image of the time course, slice index in the in-vivo stack as
acquired). The run keeps them, with the cells detected on each mean image, and is saved to `out_dir`:

```python
run = nr.register(
    iv,
    gfp,
    dapi,
    prior,
    "derivatives/<dataset>/run1",
    timecourse=[("plane 6", mean6, 6), ("plane 7", mean7, 7)],
)
rows = nr.review(
    run, [gfp, rfp]
)  # ex channels on the grid the run was made on
```

## Later, from the saved run

The export (`run_export.json` + `run_export.npz`) holds the poses, cells and time-course planes but not the image
volumes. Read the ex channels again and pass them in:

```python
run = nr.load_run("derivatives/<dataset>/run1")
rows = nr.review(run, [gfp, rfp])
```

The ex channels may be any array that supports slicing (numpy, an h5py dataset, dask): only the box around the
displayed plane is read. They must be on the run's ex grid (`run.ex_grid`, same shape and voxel). Another pyramid level
or binning raises `ValueError` instead of giving wrong coordinates. The best verdict is reviewed when it passed;
otherwise name one with `verdict=`.

## The window

Three tiles, all in the in-vivo plane's frame, so a cell sits at the same place in each:

1. the time-course mean image with its cells: white candidate, red unmatched, lime accepted, grey rejected;
2. the ex channels resampled onto the plane at the pose, with the ex detections within the slab (yellow; lime = an
   accepted partner; cyan = the current cell's partner);
3. the maximum projection of a slab of +-10 um around the plane (adjustable in the dock), for partners just above or
   below the plane.

Clicking a row of the cell table centres every tile on that cell.

| key | action |
|---|---|
| `y` | accept the current cell's partner |
| `x` | reject: the cell has no usable partner |
| `p` | set partner: click in tile 2 or 3. Snaps to an ex detection within 4 um of the click; otherwise the clicked point at the slab depth where the projection is brightest |
| `a` | add a cell: click in tile 1 |
| `n` / `b` | next unreviewed / previous |

If the partner you pick or accept is already the accepted partner of another cell, the window asks first. If you go
ahead, every row holding that ex cell is flagged `shared_partner` (the flag is recomputed on every save, so it clears
when one of them is reassigned or rejected).

## The CSV

`timecourse_review.csv` next to the run's `SUMMARY.md` (or `csv_path=`), rewritten atomically after every decision, with
a sidecar `timecourse_review.csv.json` naming the run, verdict, affine and ex grid. Reopening resumes it. A CSV made at
another pose, with other matching parameters (`radius_um`, `z_weight`, `soma_um`) or for other detections raises
instead of mixing them. One row per cell, reviewed or not:

| column | meaning |
|---|---|
| `plane`, `slice_index`, `cell_id`, `source` | the plane, its slice in the in-vivo stack as acquired, the cell's id (frozen detections; added cells after them), `detected` or `added` |
| `iv_y_px`, `iv_x_px` | the cell in the time-course image as acquired, for linking to the functional ROIs |
| `iv_z_um`, `iv_y_um`, `iv_x_um` | the cell in the oriented in-vivo frame (the affine's input) |
| `status` | `candidate`, `unmatched`, `accepted` or `rejected` |
| `partner_source`, `shared_partner` | `auto` (the automatic match), `snapped`, `manual` or empty; True when two cells share the partner |
| `ex_z_um` ... `ex_x_vox` | the partner in the ex volume, in um and in voxels |
| `ex_cell_index`, `dist_um` | index into `run.ex_cells` (empty for a manual point); distance from the mapped cell (z weighted by 0.5) |
| `reviewed_at` | ISO time of the last decision |

Only `accepted` rows have a confirmed partner. A `rejected` row keeps its automatic partner columns for the record.
