# neuromics-registration

In-vivo two-photon -> ex-vivo confocal volume registration. Documentation: `docs/` (Sphinx, Diátaxis layout).

Build the docs locally (the same command CI runs; warnings are errors):

```sh
uv run --group docs sphinx-build docs/source docs/build -b html -W --keep-going
```

CI (`.github/workflows/docs_build_and_deploy.yml`) builds on pushes to main and on PRs, and deploys to the
`gh-pages` branch when a tag is pushed.
