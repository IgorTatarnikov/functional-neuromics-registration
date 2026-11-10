# Coordinates and the prior

## Coordinate convention

Every array is `(z, y, x)` and every coordinate is in micrometres. A pose is a 4x4 affine that maps **in-vivo um** to
**ex um** of the ex array as stored:

- in-vivo `z` is depth below slice 0 of the *oriented* stack. Slice 0 is the slice nearest the pia.
- in-vivo `y, x` are lateral um in the declared voxel size.
- ex `(z, y, x)` are the ex array's indices times its voxel size, with no flips applied.

`nr.register` orients the in-vivo stack from `Prior.iv_pia_side`. In a custom chain, call
{func}`~neuromics_registration.io.orient_invivo` yourself.

## Frame facts and search ranges

A {class}`~neuromics_registration.Prior` holds two kinds of information.

Frame facts
: `ex_pia_side` (`"z_min"` or `"z_max"`) and `iv_pia_side` (`"first_slice"` or `"last_slice"`). These are required. A
  wrong pia side cannot be recovered by the search.

Search ranges
: `rotation_deg`, `lateral_scale`, `axial_factor`, `mirror`, `depth_window_um` and `tilts`. The proposers search these
  on a grid. Wide ranges are safe but slow.

## Declared voxel size and lateral scale

`lateral_scale` is ex um per *declared* in-vivo um, meaning the `voxel_um` the in-vivo volume was loaded with. An
uncertain in-vivo pixel size is therefore searched through the scale range: the true in-vivo pixel is the declared pixel
times the scale. `axial_factor` is the axial scale divided by the lateral scale, which absorbs tissue shrinkage.

Cell sizes (`soma_um`) and the verifier kernels are also in declared in-vivo um. Verifier scores can only be compared
between runs that declared the same voxel size.
