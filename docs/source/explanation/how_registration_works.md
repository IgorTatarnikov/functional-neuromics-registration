# How a registration is found and scored

This page walks through one call to {func}`neuromics_registration.register`, stage by stage, and explains what each
stage computes and why it is built that way. It is meant for someone new to the project. It gives no instructions: for
those see {doc}`../tutorials/02_first_registration` and {doc}`../how_to/register_your_data`.

## The problem

One piece of cortex is imaged twice. First in the living animal, as a two-photon z-stack a few hundred micrometres
wide. Later, after the tissue has been fixed, cleared and stained, as a confocal volume several millimetres wide. The
goal is the transform that carries every in-vivo point to its place in the ex-vivo volume, so that a cell recorded in
vivo can be given its ex-vivo identity.

Three things make this hard:

- **The search space is large and the answer is small.** The in-vivo field of view covers a few percent of the ex-vivo
  volume. Rotation, handedness (mirror), lateral scale, axial scale and three translations are all unknown.
- **The two images do not look alike.** Brightness is not preserved between the modalities, and typically only
  20-50% of the cells seen on one side have a visible partner on the other.
- **A wrong answer can look plausible.** Dense cells mean that *some* cells line up at any pose. A score that is high
  in absolute terms tells you nothing; only a score that is high *compared with wrong poses of the same data* does.

The third point shapes the whole design. Every score in the package is a comparison against chance, and nothing is
accepted until it has beaten deliberately wrong placements.

## The pipeline at a glance

```{image} ../_static/img/ill_pipeline.png
:alt: Pipeline: frame facts, features, two proposers, pooled top-K, verifier, confirm, refine
:width: 100%
```

The package covers the stages from *frame facts* to *verifier*, and reports the quality checks of the *confirm* stage.
The last box (a non-linear refinement of the affine) is not in the package yet.

| Stage | What goes in | What comes out |
|---|---|---|
| 1. Frame facts | what you know about the two stacks | a {class}`~neuromics_registration.Prior` |
| 2. Features | the two volumes | cell positions on both sides; image bands and planes |
| 3. Propose | features and the prior | a short ranked list of candidate poses ({class}`~neuromics_registration.Hit`) |
| 4. Verify | every candidate | refined pose and a pass / fail / undetermined {class}`~neuromics_registration.Verdict` |
| 5. Report | verdicts | overlays, null plots, percentage of recorded cells matched |

Some vocabulary used below:

pose
: A 4x4 affine from in-vivo micrometres to ex-vivo micrometres. See {doc}`conventions`.

`scale`
: Lateral scale, ex um per declared in-vivo um.

`f`
: Axial factor: how many ex um one in-vivo um of depth corresponds to, relative to the lateral scale. Tissue
  shrinkage and refractive index make it differ from 1.

`d0`
: Depth below the ex pia at which in-vivo slice 0 sits.

drift
: Lateral shift per unit of depth. The in-vivo optical axis is rarely exactly perpendicular to the ex planes.

hit
: A candidate pose from a proposer.

null
: A deliberately wrong pose, treated exactly like a hit, used as the yardstick for chance.

## Stage 1: frame facts

Two facts cannot be searched for and must be stated: which side of the ex stack is the pia, and which end of the
in-vivo stack is the pia. They fix the direction of depth. If one is wrong, every later stage looks at the wrong
tissue and returns confident noise. In the project's history a wrong pia side was the most common cause of a failed
registration, and no algorithm recovered from it.

Everything else in the {class}`~neuromics_registration.Prior` is a *range*: rotation, lateral scale, axial factor,
mirror, depth window. The search is exhaustive inside these ranges, so narrow ranges cost minutes and the wide
defaults cost hours. A candidate that lands on the edge of a range is flagged (`Hit.params["edge"]`), because the
truth may then lie just outside it.

## Stage 2: features

The two proposers use two different descriptions of the same tissue.

**Cells.** {func}`neuromics_registration.detect.cells` finds somata as blobs of a given diameter (`soma_um`) on both
sides, and returns their positions in micrometres. From here on a volume is just a cloud of points: brightness is
discarded on purpose, because it does not carry across the modalities.

**Image bands and planes.** {func}`neuromics_registration.detect.invivo_bands` averages the in-vivo stack over
consecutive depth bands (30 slices each by default). {func}`neuromics_registration.detect.exvivo_planes` resamples the
ex volume into planes that follow the pia surface, one every 4 um of depth. Both are passed through the same
band-pass filter (a difference of Gaussians on the log image) and z-scored, which keeps soma-sized texture and removes
illumination gradients.

The ex tissue mask ({func}`neuromics_registration.detect.tissue_mask`) says where there is tissue at all. It is used
to find the pia surface and to keep comparisons inside the tissue.

## Stage 3: proposing candidates

A proposer answers one question: *at which poses is the agreement between the two sides higher than chance?* It does
not have to be right at rank 1. It has to put the truth somewhere in its top few candidates.

Both proposers have the same structure:

1. Loop over a grid of the pose parameters that change the *shape* of the in-vivo data: mirror, rotation, lateral
   scale (and for cells, axial factor).
2. At each grid pose, score **every translation at once** with a fast Fourier transform. This is the trick that makes
   the search feasible: a cross-correlation computed with FFTs gives the score for all possible shifts in one step, so
   translation never has to be searched point by point.
3. Split the in-vivo data into pieces, score each piece separately, **normalise each piece's map**, and only then
   combine them. This is the *vote*.
4. Keep the best few peaks, drop near-duplicates, and fit a full affine to each survivor.

Step 3 is where the two proposers earn their keep, so each is described in detail.

### CellFFT: matching cell constellations

{class}`~neuromics_registration.propose.cellfft.CellFFT` works on the detected cells only.

**The score.** Take the ex cells and blur each into a small Gaussian blob about 4 um wide. Place the in-vivo cells on
top at some pose. The *match mass* $C$ is the total blob value under the in-vivo cells: roughly, the number of in-vivo
cells that have an ex cell within a few micrometres.

$C$ alone is a bad score, because it is largest wherever the ex cells are densest. So the same quantity is computed a
second time with a wide blur (30 um), which erases individual cells and leaves only local density. This gives $E$,
the match mass you would *expect by chance* at that location. The score is the excess over chance, in units of its
own noise:

$$
z = \frac{C - E}{\sqrt{(E + 0.25\,\rho\,n)\;\textstyle\sum g^2}}
$$

where $\rho$ is the median ex density, $n$ the number of in-vivo cells in the piece and $g$ the narrow blur kernel.
The denominator is the standard deviation $C$ would have if the cells were placed at random, so $z$ reads as "how many
standard deviations above chance".

```{image} ../_static/img/ill_softcount.png
:alt: Raw match count peaks in a dense clump; the chance-corrected z peaks at the true pose
:width: 100%
```

In the illustration the raw count $C$ is highest in a dense clump that has nothing to do with the true position. The
expected count $E$ is high there too, so the difference removes the clump and the true position is what remains.

**The vote.** The in-vivo cells are divided into 12 pieces (3 depth bands x 2 x 2 lateral tiles). Each piece gets its
own $z$ map over all 3D translations. Before the maps are added, each one is max-pooled over a small neighbourhood
(about 12 x 18 x 18 um). The pooling is a tolerance: it lets every piece sit a few micrometres away from where a
perfectly rigid pose would put it. Real tissue is tilted and slightly warped, so a rigid pose never fits all pieces
exactly, and without the tolerance their peaks would miss each other and the sum would stay flat.

The pooled maps are **summed**. At the true pose all 12 pieces have a peak in the same place and the sum is large. At
a wrong pose each piece has its own unrelated noise peaks, which do not coincide.

```{image} ../_static/img/ill_cellfft.png
:alt: Ex cells, in-vivo cells, the correlation map at the right rotation, and the score across rotations
:width: 100%
```

**From peak to pose.** The grid pose is only approximate. For each surviving peak, every piece reports its own best
offset near the peak. That gives 12 point pairs (piece centre in vivo, matched position ex vivo), and a least-squares
affine through them picks up tilt and shear that were not on the grid.

### PatchNCC: the patch vote

{class}`~neuromics_registration.propose.patchncc.PatchNCC` uses no detections. It compares image texture directly,
which makes it independent of the cell detector and therefore a useful second opinion. Its score is built in six
steps, and the order matters.

**1. Cut the field of view into patches.** Each in-vivo band is cut into a 3 x 3 arrangement of overlapping patches.

**2. Correlate each patch with the ex planes, at every translation.** For one lateral pose (mirror, rotation, scale)
the patch is warped and its *masked normalised cross-correlation* with an ex plane is computed for all translations
by FFT. "Normalised" means the local mean and contrast are removed on both sides at every shift, so bright regions do
not win by being bright. "Masked" means pixels outside the tissue or outside the patch are left out of those
statistics, and translations where less than 70% of the patch overlaps tissue are marked invalid.

**3. Let each patch choose its own depth.** A patch does not know at which ex depth it belongs. For each hypothesis
(`d0`, `f`, drift), band $b$ at in-vivo depth $d_b$ is compared with the ex plane at depth $d_0 + f\,d_b$, shifted
sideways by the drift, and the correlation maps of the bands are averaged. The patch then keeps, at every translation,
the **maximum over all hypotheses**.

This freedom is what lets the method survive tilt. If the in-vivo plane is tilted against the ex planes, the left
side of the field of view lies shallower than the right. A single depth for the whole field would fit neither side.
With one depth per patch, each patch finds its own.

**4. Z-score each patch map.** The patch map is converted to z-scores over its valid translations: subtract the mean
of the map, divide by its standard deviation. After this step every patch speaks in the same unit, "standard
deviations above my own background". This is the most important step in the proposer. Without it a single patch
containing something high-contrast (a large vessel, the tissue edge) produces correlation values several times larger
than the others and decides the result alone.

**5. Allow a tolerance, then move every map to a common origin.** Each z map is max-filtered over +-15 um, the same
tolerance idea as in CellFFT. Then the map is shifted by the patch's offset from the centre of the field of view
(rotated and scaled by the current pose). After the shift, a position in *any* patch map means the same thing: "the
centre of the field of view is here".

**6. Average the patch maps.** The mean over patches is the vote map, and its maximum is the score of this lateral
pose.

```{image} ../_static/img/patchvote.png
:alt: Per-patch z maps and their mean at the true lateral pose and at a wrong rotation
:width: 100%
```

The figure was made with the package's own code on a synthetic pair. In the top
row, at the true lateral pose, every patch map has its bright spot at the same position, so the mean keeps it: all
nine patches vote for the same place with z between 6 and 11, and the vote is 9.0. In the bottom row the rotation is
wrong. Each patch still has bright spots, because the maximum of thousands of noise values is always a few standard
deviations high, but they are in different places. Averaging nine maps that disagree pulls every position down
towards zero, and the best remaining value is 3.5. The small squares are the +-15 um tolerance of step 5.

Two properties follow from this construction, and they are the reason it is called a vote:

- **No patch can win alone.** With nine patches a single patch at z = 12 contributes 1.3 to the mean. A high vote
  needs most patches to agree. The bar chart on the right of the figure ("who voted for the peak") is the first thing
  to look at for any hit: a real hit is carried by all patches, a spurious one by one or two. The per-patch values
  are stored in `Hit.params["patch_z"]`.
- **The score has a predictable noise floor.** Because every map is z-scored, the vote at a wrong pose is always
  around 3-4 whatever the data. This is not zero, because the score is a maximum over many translations. A score is
  therefore read against that floor, never against zero.

**From peak to pose.** For the best poses, each patch reports where and at which depth it matched. Every patch and
band gives one landmark (in-vivo position, ex position), and a robust affine fit through the landmarks, with outlying
landmarks rejected, becomes the candidate pose. The per-patch depths turn into tilt, and the per-band shifts into
drift.

### Why two proposers

They fail in different ways. CellFFT depends on the detector finding the same cells on both sides and suffers when
tilt is large across a big field of view. PatchNCC needs the ex planes to follow the pia and needs shared image
texture. Across the datasets solved so far, each was the one that found the pose on at least one dataset where the
other was weak. Their scores are on different scales and are **never compared with each other**. Each contributes its
top few candidates and the verifier judges them all with one common score.

### Why an exhaustive grid

The score as a function of rotation and scale is flat noise almost everywhere, with one narrow peak at the truth.
On a synthetic pair with a 500 um field of view the CellFFT peak (141 against a wrong-pose level of 43-46) is about
5 degrees wide in rotation and 10% wide in lateral scale, which is a fraction of a percent of the search area. Away
from the peak the score carries no hint of where the peak is.

A search method that learns from earlier evaluations where to look next therefore has nothing to learn from until an
evaluation happens to fall inside the peak. A regular grid whose step is smaller than the peak width is guaranteed to
hit it, and translation, where the peak is narrowest, is covered exactly by the FFT. Smarter optimisation enters only
after a candidate is inside the peak, in the verifier's refinement.

## Stage 4: verifying candidates

A proposer score says "this is the best pose I found". It cannot say "this is a real match", for a simple reason: the
best of a hundred thousand wrong poses also has a high score. The verifier,
{class}`~neuromics_registration.validate.verifier.DescentVerifier`, exists to tell the two apart.

### Refinement

The candidate is first improved by small adjustments. The score is the same chance-corrected idea as in CellFFT,
evaluated directly on the points rather than on a grid:

$$
z = \frac{C - E}{\sqrt{E + 1}}
$$

Here the ex cells are carried into the in-vivo frame by the inverse of the pose. $C$ sums a narrow Gaussian around
each in-vivo cell at those positions (how many ex cells land on an in-vivo cell) and $E$ sums a wide one (how many
would land there by chance, given the local in-vivo density).

The refinement is a *coordinate descent*: it tries small 3D shifts, then small changes of tilt, drift, rotation,
lateral scale and axial factor one at a time, keeps whatever raises the score, and shrinks its step when nothing
helps. It runs three times with successively narrower Gaussians. The wide ones give a smooth score that can pull in a
candidate that is tens of micrometres off. The narrow ones give the final precision. A candidate more than roughly
30 um from the truth is outside its reach; providing candidates that close is the proposers' job.

### Nulls: the yardstick

Refinement always raises the score, even on pure noise, because it climbs to the best nearby noise peak.

```{image} ../_static/img/ill_inflate.png
:alt: Noise scores before and after a local refinement; the refined distribution is shifted up
:width: 70%
```

So the refined score of a hit cannot be compared with the score of an unrefined wrong pose. It has to be compared
with wrong poses that received **the same refinement**. These are the nulls: copies of the hit shifted sideways by a
random amount and then refined in exactly the same way. Whatever the refinement gains on noise, the nulls gain too.

There are two groups of nulls, for a reason learned the hard way:

- **Near nulls** (shifted 30-150 um) test whether the hit is better than its immediate surroundings.
- **Far nulls** (shifted 200-600 um) are needed because for a large field of view the region of attraction of the
  true pose is wide. A near null can slide back into the true pose during refinement and end with the same score as
  the hit, which would wrongly read as "the hit is no better than a null".

```{image} ../_static/img/ill_nulls.png
:alt: Near null seeds converge back onto the hit; far null seeds stay in the noise
:width: 100%
```

A null only counts as a competitor when it is **valid**: it did not end up back at the hit, and it still lies mostly
inside ex tissue. (A null that slid off the tissue has no cells to match and would be too easy to beat.)

### The verdict

`pass`
: The refined hit scores higher than every valid null, by at least the factor `min_margin`.

`fail`
: There were enough valid nulls and the hit did not clear the best of them.

`undetermined`
: Too few valid nulls to judge, for example a small ex volume where the far nulls fall outside the tissue. This is
  deliberately not a pass.

`Verdict.margin` is the refined score divided by the best valid null. On the datasets solved so far, true poses had
margins between 2.3 and 13, and one noise hit passed with a margin of 1.08. That is why a margin close to 1 should be
read as "not established", and why `min_margin=1.5` or higher is a sensible setting.

A pass is a relative statement. It says that no other nearby placement of this in-vivo stack fits this ex volume as
well. It does not say the data are good, and it cannot detect a wrong frame fact that makes the true pose
unreachable.

## Stage 5: the report

{func}`neuromics_registration.qc.report` writes, for each verdict, an overlay of the in-vivo stack on the resampled ex
volume, the null plot, and a summary table. If time-course planes were given, it also reports the percentage of the
cells in each recorded plane that have an ex partner at the pose. That number is the one that matters downstream,
because the purpose of the registration is to give recorded cells an ex identity.

The overlays are part of the method and should always be looked at. A pass with a margin of 5 and an overlay in which
cells visibly coincide across depth is a result. A pass with a margin of 1.2 is a lead to check.

## Reading the numbers

| Number | Where | How to read it |
|---|---|---|
| CellFFT score | `Hit.score` | Sum of 12 pooled z values. Only meaningful next to the other candidates of the same run. |
| PatchNCC score | `Hit.score` | Mean patch z at the vote peak. Wrong poses give about 3-4. Check `patch_z`: all patches should carry it. |
| Refined score | `Verdict.refined_score` | Chance-corrected z of the cell match after refinement. Depends on the declared voxel size, so compare only within a run. |
| Margin | `Verdict.margin` | Refined score over the best valid null. This is the number to judge by. |
| Edge flags | `Hit.params["edge"]` | The candidate sits on a boundary of the prior; widen that range and rerun. |
| % matched | report | Share of recorded cells with an ex partner at the pose. |

## What the package does not do

- It handles one geometry: an in-vivo stack and a thick ex slab that share the optical axis up to a tilt. Thin
  sections cut in other planes need the sections to be stacked into a volume first.
- It assumes that the pia-side face of the ex stack is the pia. If the tissue was cut below the pia, the superficial
  in-vivo slices are simply not in the ex volume, and the search has to be restricted to the deep ones.
- It stops at an affine. Tissue deformation beyond tilt, shear and drift is left to a later non-linear step.
- It cannot tell you that the imaged site is missing from the ex volume. A run in which nothing passes means "not
  found", which is weaker than "not there".
