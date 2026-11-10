# Installation

## Requirements

- Python 3.13 or newer.
- An NVIDIA GPU with CUDA 12. The proposers and the verifier run on the GPU through [CuPy](https://cupy.dev). There
  is no CPU fallback yet.
- [uv](https://docs.astral.sh/uv/) as the package manager.

## Install from the repository

```sh
git clone <repository-url> neuromics-registration
cd neuromics-registration
uv sync
```

`uv sync` creates the environment and installs the package with its `dev` group (pytest).

## Check the install

The test suite runs a small synthetic registration end to end on the GPU:

```sh
uv run pytest tests/test_pipeline.py
```

When it passes, continue with {doc}`02_first_registration`.
