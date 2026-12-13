"""Sphinx configuration of the wmles_wrap manuals. Build: python docs/serve.py (see developer/documentation.rst)."""

import os
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))
sys.path.insert(0, str(DOCS.parent / "src"))

from wmles_wrap import __version__  # noqa: E402

project = "wmles_wrap"
author = "Eduardo Molina"
version = release = __version__

extensions = ["sphinx.ext.mathjax", "sphinxcontrib.bibtex", "live"]
exclude_patterns = ["_build"]
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"
numfig = True  # equations are numbered by chapter of the theory manual
numfig_secnum_depth = 1
math_numfig = True
math_eqref_format = "({number})"

# MathJax comes from the CDN; MATHJAX_PATH may point to a local copy (offline machines)
if os.environ.get("MATHJAX_PATH"):
    mathjax_path = os.environ["MATHJAX_PATH"]
mathjax3_config = {"tex": {"macros": {
    "vc": [r"\boldsymbol{#1}", 1],
    "dd": r"\mathrm{d}",
    "pd": [r"\frac{\partial #1}{\partial #2}", 2],
    "nut": r"\tilde\nu",
    "half": r"\tfrac{1}{2}",
}}}

html_theme = "pydata_sphinx_theme"
html_title = "wmles_wrap"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["charts.js"]
html_show_sourcelink = False
html_theme_options = {
    "icon_links": [{"name": "GitHub", "url": "https://github.com/EduardoMolina/wmles-warp", "icon": "fa-brands fa-github"}],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["last-updated"],
    "footer_end": [],
    "header_links_before_dropdown": 6,
}
html_last_updated_fmt = "%Y-%m-%d %H:%M"
