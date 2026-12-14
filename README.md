<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NeuroLang/NeuroLang/master/doc/_static/logo/svg/neurolang-lockup-dark.svg">
    <img alt="NeuroLang" src="https://raw.githubusercontent.com/NeuroLang/NeuroLang/master/doc/_static/logo/svg/neurolang-lockup.svg" width="420">
  </picture>
</h1>

[![Tests](https://github.com/NeuroLang/NeuroLang/actions/workflows/tests.yml/badge.svg)](https://github.com/NeuroLang/NeuroLang/actions/workflows/tests.yml)
[![Coverage](https://raw.githubusercontent.com/NeuroLang/NeuroLang/badges/coverage.svg)](https://github.com/NeuroLang/NeuroLang/actions/workflows/tests.yml)
[![Documentation](https://github.com/NeuroLang/NeuroLang/actions/workflows/docs.yml/badge.svg)](https://neurolang.github.io)
[![Spelling](https://github.com/NeuroLang/NeuroLang/actions/workflows/codespell.yml/badge.svg)](https://github.com/NeuroLang/NeuroLang/actions/workflows/codespell.yml)
[![PyPI](https://img.shields.io/pypi/v/neurolang.svg?color=brightgreen)](https://pypi.org/project/neurolang/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FNeuroLang%2FNeuroLang%2Fmaster%2Fpyproject.toml&color=brightgreen)](https://github.com/NeuroLang/NeuroLang/blob/master/pyproject.toml)


Neuroimaging studies are analysed with questions that cross images, databases and ontologies, such as which regions are active in the studies that mention pain. Each source has its own format and tools, and the answers carry an uncertainty that scripts rarely track. NeuroLang states such a question as a probabilistic logic program, which one engine evaluates over all the sources.


Getting started
===============
To try NeuroLang, nothing needs to be installed:

- Ask in English: on https://neurolang.inria.fr press *Continue as a guest* and type `Which studies mention pain?` in *Ask in English*. The ReAct agent writes the query, checks it, runs it and shows both.
- Write the query yourself: open the REPL at https://neurolang.github.io/_static/repl/index.html, type `ans(s) :- mentions(s, "pain")` and Run. It runs in your browser and downloads about 100 MB.

To use NeuroLang on your machine, with Python 3.12 or later:

- In a terminal: `pip install "neurolang[apps]"`, then `neurolang-query -i --engine neurosynth --resolution 2`. At its prompt, `.ask Which studies mention pain?` asks in English once a model is configured, with one exported key: see [Installing NeuroLang](https://neurolang.github.io/install.html#the-query-assistant).
- In Python, as a library: [NeuroLang in Python](https://neurolang.github.io/tutorial_python.html).

Documentation
=============
The documentation, built from `master`, is at https://neurolang.github.io/. To use NeuroLang, start from [Using NeuroLang](https://neurolang.github.io/users.html), which begins with asking the agent. To change it, start from [Developing NeuroLang](https://neurolang.github.io/developers.html), which holds the architecture, the expression system and the rules every change follows.

Links
=====
- Official source code repo: https://github.com/NeuroLang/NeuroLang/
- The REPL page can run another version of NeuroLang: add `?ref=BRANCH` (a branch, tag or commit; `&repo=OWNER/NAME` for a fork) to its address. To serve the page from a checkout, `uv run --extra apps neurolang-repl-serve`, and with `--pr NUMBER` that of a pull request, which its CI builds; see [Running the page of a checkout](https://neurolang.github.io/repl_server.html#running-the-page-of-a-checkout).
- In-development interactive gallery of examples (best viewed with Chrome): http://neurolang-u18.saclay.inria.fr/hub/gallery

Citing
======
G. E. Zanitti, Y. Soto, V. Iovene, M. V. Martinez, R. O. Rodriguez, G. I. Simari, D. Wassermann. *Scalable Query Answering Under Uncertainty to Neuroscientific Ontological Knowledge: The NeuroLang Approach*. Neuroinformatics, 21(2), 407-425, 2023.

