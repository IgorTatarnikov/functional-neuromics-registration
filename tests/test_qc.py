import numpy as np

from neuromics_registration.prior import Prior
from neuromics_registration.propose.base import Hit
from neuromics_registration.qc import report
from neuromics_registration.synth import make_pair
from neuromics_registration.validate.base import NullResult, Verdict


def test_report_writes_summary(tmp_path):
    s = make_pair(seed=7, render=True, ex_extent_um=(200, 400, 400))
    h = Hit(affine=s.truth, score=1.0, proposer="cellfft", params=dict(mirror=False, rot_deg=30.0, scale=0.8, f=0.9, centre_ex_um=[0, 0], edge=["scale"]))
    nulls = [NullResult("far", s.truth, s.truth, 1.0, 300.0, 0.0, 0.9, True)]
    v = Verdict(hit=h, refined_affine=s.truth, refined_score=9.0, status="pass", nulls=nulls, notes=[])
    p = report([v], s.iv, s.ex, tmp_path, prior=Prior(ex_pia_side="z_max", iv_pia_side="first_slice"), hits_by_proposer={"cellfft": [h]})
    text = p.read_text()
    assert "pass" in text and "scale" in text and (tmp_path / "run.json").exists()
    assert len(list(tmp_path.glob("0*_*.png"))) >= 2
