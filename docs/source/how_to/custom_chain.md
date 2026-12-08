# Build a custom chain

{func}`neuromics_registration.register` only wires public stages together (see `neuromics_registration/pipeline.py`).
Call the stages yourself to swap in different detections, drop a proposer or add one:

```python
import neuromics_registration as nr

iv = nr.io.orient_invivo(iv, prior)  # slice 0 nearest the pia
iv_valid = nr.preprocess.invivo_mask(iv)
iv = nr.preprocess.positive(iv)
ex_tissue = nr.detect.tissue_mask(ex_background)

iv_cells, _ = nr.detect.cells(iv, mask=iv_valid)
ex_cells, _ = nr.detect.cells(ex, mask=ex_tissue)

hits_cells = nr.propose.CellFFT(iv_cells, iv.grid, ex_cells, ex.grid).propose(
    prior, top_k=5
)
planes = nr.detect.exvivo_planes(ex, ex_tissue, prior)
hits_ncc = nr.propose.PatchNCC(nr.detect.invivo_bands(iv), planes).propose(
    prior, top_k=5
)

verifier = nr.validate.DescentVerifier(iv_cells, iv.grid, ex_cells, ex_tissue)
verdicts = verifier.verify(hits_cells + hits_ncc, prior)

nr.qc.report(
    verdicts,
    iv,
    ex,
    out_dir,
    prior=prior,
    hits_by_proposer={"cellfft": hits_cells, "patchncc": hits_ncc},
)
```

A new proposer only needs a `propose(prior, top_k) -> list[Hit]` method. A new validator only needs
`verify(hits, prior) -> list[Verdict]`. See {doc}`../explanation/propose_and_verify`.
