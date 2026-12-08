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

Build the docs locally with Sphinx and make, as the NIU packages and CI do:

```sh
pip install -e . --group docs   # or: uv sync --group docs
cd docs
make html          # -> docs/build/html (warnings are errors)
make linkcheck     # CI runs this too
make clean         # remove build/ and the generated API pages
```

CI: `.github/workflows/test_and_deploy.yml` (lint + tests on pushes and PRs, PyPI upload on tags) and
`.github/workflows/docs_build_and_deploy.yml` (docs build on pushes and PRs, deploy to `gh-pages` on tags).

## License

BSD-3-Clause, see `LICENSE`.
