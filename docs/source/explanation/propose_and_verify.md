# Propose, then verify

Registration is split into two roles that share small interfaces.

## Proposers

A proposer has its features bound when it is constructed and returns ranked candidate poses
({class}`~neuromics_registration.Hit`) from `propose(prior, top_k)`. Hit scores are internal to each proposer and are
never compared across proposers.

- {class}`~neuromics_registration.propose.cellfft.CellFFT` matches 3D cell constellations. It splats in-vivo cell pieces at
  each grid pose and cross-correlates them with the blurred ex cells over all translations.
- {class}`~neuromics_registration.propose.patchncc.PatchNCC` matches image patches: in-vivo depth bands against ex planes below
  the pia, by normalised cross-correlation. It then fits an affine to the per-patch landmarks.

The two fail in different ways, so running both and verifying every hit is safer than trusting either one's top score.

## Band refinement of the depth axis (optional)

PatchNCC's lateral pose is usually right, but its depth axis (axial factor `f` and offset `d0`) is weakly determined:
the band-versus-plane score barely changes when `f` and `d0` trade off. A wrong ex pia estimate then pulls it off.
On one dark-soma GCaMP dataset the detected pia sat 71 um too deep and the hit came out at `f` 0.62 instead of 0.95. The verifier only
repairs depth when bright cells pair up, so on dark-soma GCaMP the error survived.

{class}`~neuromics_registration.validate.bandrefine.BandRefiner` (`register(band_refine=True)`) works without cells.
For every in-vivo depth band and lateral tile, it searches an ex-z offset and a lateral shift by image NCC at the
current pose, then fits an affine to the best offsets. It runs in rounds with a shrinking depth range, and rejects any
round that lowers the pose score or flips the depth axis.

Capture, measured on solved data:

- **Depth:** errors of +-30 um with `f` off by 30% are recovered.
- **Lateral:** 20 um plus 3 deg is recovered on that dataset, but not on a thin, sparse 20x stack. There the
  guard leaves the pose unchanged.

## The verifier

{class}`~neuromics_registration.validate.verifier.DescentVerifier` refines each hit by coordinate descent on a cell-density score,
from a coarse kernel to a fine one. It then builds **nulls**: copies of the hit shifted 30-150 um (near) and 200-600 um
(far) laterally, refined in exactly the same way. A null is a competitor only when it is valid: it did not reconverge
onto the hit and it stays mostly inside the ex tissue.

The {class}`~neuromics_registration.Verdict` status is:

`pass`
: the refined hit beats every valid null, by at least `min_margin` times the best one.

`fail`
: there are enough valid nulls, but the hit does not clear the best one by `min_margin`.

`undetermined`
: too few valid nulls, overall or among the far ones, to decide.

`Verdict.margin` is the refined score divided by the best valid null score. A pass is a claim relative to the nulls: it
means that no other nearby placement of the same stack fits as well.
