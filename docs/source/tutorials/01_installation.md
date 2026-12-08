# Installation

## Requirements

- Python 3.13 or newer.
- An NVIDIA GPU with CUDA 12. The proposers and the verifier run on the GPU through [CuPy](https://cupy.dev). There
  is no CPU fallback yet: without the `gpu` extra the package imports and the CPU parts (I/O, detection,
  transforms, QC) work, but `nr.register` does not.

## Install from the repository

With [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/IgorTatarnikov/functional-neuromics-registration
cd functional-neuromics-registration
uv sync --extra gpu --extra napari --extra dev
```

or with pip in an existing environment:

```sh
pip install -e ".[gpu,napari,dev]"
```

The extras: `gpu` (cupy, needed for registration), `napari` (the review and curation windows), `dev` (pytest, ruff,
pre-commit, tox). The Sphinx docs dependencies are the `docs` dependency group (`pip install . --group docs`).

## Check the install

The test suite runs a small synthetic registration end to end on the GPU:

```sh
uv run pytest tests/test_integration/test_pipeline.py
```

When it passes, continue with {doc}`02_first_registration`.
