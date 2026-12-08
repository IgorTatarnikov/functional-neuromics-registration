import numpy as np

from neuromics_registration.prior import Prior
from neuromics_registration.propose.base import Hit
from neuromics_registration.qc import report
from neuromics_registration.synth import make_pair
from neuromics_registration.validate.base import NullResult, Verdict


def test_report_writes_summary(tmp_path):
    s = make_pair(seed=7, render=True, ex_extent_um=(200, 400, 400))
    h = Hit(
        affine=s.truth,
        score=1.0,
        proposer="cellfft",
        params=dict(
            mirror=False,
            rot_deg=30.0,
            scale=0.8,
            f=0.9,
            centre_ex_um=[0, 0],
            edge=["scale"],
        ),
    )
    nulls = [NullResult("far", s.truth, s.truth, 1.0, 300.0, 0.0, 0.9, True)]
    v = Verdict(
        hit=h,
        refined_affine=s.truth,
        refined_score=9.0,
        status="pass",
        nulls=nulls,
        notes=[],
    )
    p = report(
        [v],
        s.iv,
        s.ex,
        tmp_path,
        prior=Prior(ex_pia_side="z_max", iv_pia_side="first_slice"),
        hits_by_proposer={"cellfft": [h]},
    )
    text = p.read_text()
    assert (
        "pass" in text and "scale" in text and (tmp_path / "run.json").exists()
    )
    assert len(list(tmp_path.glob("0*_*.png"))) >= 2


def test_resample_ex_to_iv_convention():
    from neuromics_registration.io import Grid, from_array
    from neuromics_registration.qc import resample_ex_to_iv
    from neuromics_registration.transform import apply, pose_to_affine

    g = Grid((20, 40, 50), (2.0, 1.0, 1.0))
    A = pose_to_affine(
        mirror=True,
        rot_deg=40.0,
        scale=0.8,
        f=0.9,
        depth_sign=-1,
        centre_iv_um=g.centre_um,
        centre_ex_um=np.array([90.0, 60.0, 70.0]),
    )
    idx = np.array([7, 12, 31])
    p_iv = idx * np.asarray(g.voxel_um)
    exv = (2.0, 1.5, 1.5)
    e = np.zeros((80, 100, 120), np.float32)
    e[tuple(np.rint(apply(A, [p_iv])[0] / exv).astype(int))] = 1.0
    out = resample_ex_to_iv(from_array(e, exv), A, g, max_px=512)
    assert out.shape == g.shape
    assert (
        np.abs(np.array(np.unravel_index(out.argmax(), out.shape)) - idx).max()
        <= 1
    )
