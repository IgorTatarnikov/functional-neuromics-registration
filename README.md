# functional-neuromics-registration

In-vivo two-photon -> ex-vivo confocal volume registration (`import neuromics_registration as nr`).

Documentation: https://IgorTatarnikov.github.io/functional-neuromics-registration (sources in `docs/`).

## Install

Registration needs an NVIDIA GPU with CUDA 12 (cupy):

```sh
pip install -e ".[gpu,napari]"
```

or `uv sync --extra gpu --extra napari --extra dev`. See the installation tutorial in the docs.

## Development

```sh
pip install -e ".[dev]"
pre-commit install
pytest                      # GPU tests skip themselves without CUDA
```

Build the docs locally (the same command CI runs; warnings are errors):

```sh
pip install -r docs/requirements.txt
sphinx-build docs/source docs/build -b html -W --keep-going
```

CI: `.github/workflows/test_and_deploy.yml` (lint + tests on pushes and PRs, PyPI upload on tags) and
`.github/workflows/docs_build_and_deploy.yml` (docs build on pushes and PRs, deploy to `gh-pages` on tags).

## License

BSD-3-Clause, see `LICENSE`.
