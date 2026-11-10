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
