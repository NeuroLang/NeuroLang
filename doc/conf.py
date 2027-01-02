#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# NeuroLang documentation configuration.

import os
import sys
import subprocess
from datetime import datetime

# -- Path setup ---------------------------------------------------------------
currentdir = os.path.abspath(os.path.dirname(__file__))
for package in ("nl_expr", "nl_core", "neurolang", "neurolang_apps"):
    sys.path.insert(0, os.path.abspath(f"../packages/{package}"))
sys.path.append(os.path.join(currentdir, "tools"))
sys.path.append(os.path.abspath("sphinxext"))

# -- Project information ------------------------------------------------------
project = "NeuroLang"
copyright = "2017–2026, Demian Wassermann and the NeuroLang contributors"
author = "Demian Wassermann et al."

try:
    from importlib.metadata import version as get_version
    release = get_version("neurolang")
except Exception:
    release = "0.0.1"
source_version = ".".join(release.split(".")[:2])
version = source_version

# -- General configuration ----------------------------------------------------
needs_sphinx = "7.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "numpydoc.numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
    "neurolang_lexer",
    "nl_repl",
]

templates_path = ["_templates"]
source_suffix = ".rst"
master_doc = "index"
# The REPL page the buttons *Run in the browser REPL* open.
repl_page = "https://neurolang.inria.fr/_static/repl/index.html"
exclude_patterns = ["_build"]
pygments_style = "friendly"

# -- Sphinx Gallery -----------------------------------------------------------
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "doc_module": ("neurolang",),
    "backreferences_dir": "gen_api",
    # Only execute the examples that are fast and need small downloads;
    # the NeuroSynth examples download several hundred MB of data.
    "plot_gallery": True,
    "filename_pattern": r"plot_load_destrieux",
    "abort_on_example_error": False,
}

# -- Autosummary / Autodoc ----------------------------------------------------
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    # Document members inherited from NeuroLang classes, but not those of
    # builtin bases (e.g. str.maketrans, int.to_bytes).
    "inherited-members": "str,int,float,tuple,frozenset,set,dict,list,object",
}

# Import the real package so autodoc documents actual signatures and
# docstrings (neurolang supports Python >= 3.12).
autodoc_typehints = "description"
numpydoc_show_class_members = False

# -- Intersphinx --------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "nibabel": ("https://nipy.org/nibabel/", None),
    "nilearn": ("https://nilearn.github.io/stable/", None),
}

# -- HTML output --------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_logo = "_static/logo/svg/neurolang-lockup.svg"
html_favicon = "_static/logo/favicon/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["neurolang.css"]

html_theme_options = {
    "logo": {
        "alt_text": "NeuroLang",
        "image_light": "_static/logo/svg/neurolang-lockup.svg",
        "image_dark": "_static/logo/svg/neurolang-lockup-dark.svg",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/NeuroLang/NeuroLang",
            "icon": "fa-brands fa-github",
        }
    ],
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button"],
    "navigation_with_keys": True,
    "show_toc_level": 2,
    "header_links_before_dropdown": 5,
    "secondary_sidebar_items": ["edit-this-page"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}

# No sidebar on the landing page; standard sidebar everywhere else.
html_sidebars = {
    "index": [],
    "**": ["sidebar-nav-bs.html", "page-toc.html"],
}

html_domain_indices = True

# -- LaTeX output (kept minimal) ----------------------------------------------
latex_documents = [
    (
        "index",
        "neurolang.tex",
        "NeuroLang Documentation",
        "Demian Wassermann",
        "manual",
    ),
]
