# Configuration file for the Sphinx documentation builder.
# Adapted from neuroinformatics-unit/python-cookiecutter.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as get_version

# cupy is imported lazily inside functions; mock it so the API pages build on machines without CUDA.
autodoc_mock_imports = ["cupy", "cupyx"]

sys.path.insert(0, os.path.abspath("../.."))

project = "neuromics-registration"
copyright = "2026, Igor Tatarnikov"
author = "Igor Tatarnikov"
try:
    release = get_version(project).split("+", 1)[0]  # drop the commit hash
except PackageNotFoundError:
    release = "0.0.0"  # allow a local build without the package installed

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx_autodoc_typehints",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "sphinx_design",
    "myst_parser",
]

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "linkify",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

templates_path = ["_templates"]

autosummary_generate = True
autodoc_default_options = {"members": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

exclude_patterns = ["**.ipynb_checkpoints", "**/includes/**"]

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "neuromics-registration"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

html_theme_options = {
    "navbar_align": "left",
    "header_links_before_dropdown": 5,
    "logo": {"text": f"{project} v{release}"},
    # "icon_links": [{"name": "GitHub", "url": "https://github.com/<github-org>/neuromics-registration",
    #                 "icon": "fa-brands fa-github", "type": "fontawesome"}],  # add once the repo has a remote
}
html_sidebars = {"index": []}  # no left sidebar on the landing page

# GitHub Pages URL, used by sphinx-sitemap. Placeholder: set the org once the repo has a GitHub remote.
github_user = "<github-org>"
html_baseurl = f"https://{github_user}.github.io/{project}"
sitemap_url_scheme = "{link}"
