from neuromics_registration.prior import Prior
from neuromics_registration.propose.base import Hit
from neuromics_registration.synth import make_pair
from neuromics_registration.transform import apply, rotate_about
from neuromics_registration.validate import DescentVerifier


def _perturbed(s):
    A = rotate_about(
        s.truth, 2.0, apply(s.truth, [s.iv_grid.centre_um])[0, 1:]
    )
    A[:3, 3] += (5.0, 7.0, -7.0)
    return A


def _hit(A):
    return Hit(affine=A, score=0.0, proposer="test")


def test_verifier_pass_and_fail(gpu):
    big = dict(ex_extent_um=(300, 1400, 1400))
    s = make_pair(seed=5, keep=0.3, **big)
    n = make_pair(seed=5, keep=0.0, **big)
    prior = Prior(ex_pia_side="z_max", iv_pia_side="first_slice")
    v = DescentVerifier(
        s.iv_cells,
        s.iv_grid,
        s.ex_cells,
        s.ex_tissue,
        n_near=10,
        n_far=10,
        min_valid=5,
        min_valid_far=5,
    )
    good = v.verify([_hit(_perturbed(s))], prior)[0]
    assert good.status == "pass" and good.refined_score > max(
        x.score for x in good.nulls if x.valid
    )
    kw = dict(
        n_near=10,
        n_far=10,
        min_valid=5,
        min_valid_far=5,
        min_margin=good.margin * 1.01,
    )
    strict = DescentVerifier(
        s.iv_cells, s.iv_grid, s.ex_cells, s.ex_tissue, **kw
    ).verify([_hit(_perturbed(s))], prior)[0]
    assert (
        good.margin > 1
        and strict.status == "fail"
        and any("min_margin" in n for n in strict.notes)
    )
    vn = DescentVerifier(
        n.iv_cells, n.iv_grid, n.ex_cells, n.ex_tissue
    )  # default 30 + 30 nulls: a noise hit beats them all ~1/61 of the time
    assert vn.verify([_hit(n.truth)], prior)[0].status == "fail"


def test_verifier_undetermined_on_small_ex(gpu):
    """Near nulls alone clear min_valid, but the far nulls fall off the small
    ex volume -> undetermined, never pass."""
    s = make_pair(seed=6, keep=0.3, ex_extent_um=(300, 400, 400))
    v = DescentVerifier(
        s.iv_cells,
        s.iv_grid,
        s.ex_cells,
        s.ex_tissue,
        n_near=10,
        n_far=10,
        min_valid=5,
        min_valid_far=5,
    )
    r = v.verify(
        [_hit(_perturbed(s))],
        Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
    )[0]
    assert sum(x.valid for x in r.nulls if x.group == "near") >= 5
    assert r.status == "undetermined" and "far" in r.notes[0]
