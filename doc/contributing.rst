.. _contributing:

Contributing to NeuroLang
=========================

Thank you for considering a contribution! This page explains how to set up
a development environment and submit changes.


Prerequisites
-------------

* **Python ≥ 3.12**
* **git**
* **uv** (fast Python package manager) — install with:

  .. code-block:: bash

     curl -LsSf https://astral.sh/uv/install.sh | sh

  Or on Windows (PowerShell):

  .. code-block:: powershell

     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"


Development Install
-------------------

.. code-block:: bash

   git clone https://github.com/NeuroLang/NeuroLang.git
   cd NeuroLang
   uv sync --all-packages --all-extras --no-extra embeddings

This installs NeuroLang's four packages in *editable* mode, in the
environment ``.venv`` of the clone, together with all development
(``pytest``, ``pytest-cov``) and documentation (Sphinx) dependencies. To
install them in another environment, ``uv pip install -e ".[apps,dev,doc]"``
does the same from the root of the clone, whose ``pyproject.toml`` is a
project, never published, depending on the four.


The Packages
------------

The repository is a uv workspace of four packages, each importing only the ones
before it. :doc:`architecture` describes them, and the checks that CI runs on
the layers (``uv run lint-imports``).


Running the Tests
-----------------

.. code-block:: bash

   uv run pytest packages/

or those of one package, e.g. ``uv run pytest packages/nl_core``. To run
with coverage:

.. code-block:: bash

   uv run pytest --cov=nl_expr --cov=nl_core --cov=neurolang \
       --cov=neurolang_apps packages/

The test suite should pass fully before you submit a pull request.

Budgets of the query plans
~~~~~~~~~~~~~~~~~~~~~~~~~~

A change to the rewrites or the solvers can keep every answer right and
still make a query far more expensive: #1391 made ``uf(x, "left")`` take
more than 12 GB where it took 0.6 GB. ``test_plan_cost.py``
(``packages/neurolang_apps/neurolang_apps/utils/tests``) catches such
changes. It runs representative queries on the engine
``neurosynth_disconnectome7t``, built on synthetic data: forward
inference, decoding by Bayes factor, co-activation, a ``similar_study``
bound by a rule, negation with aggregation, resampling and the bundles
``uf``, ``ilf``, ``af``, ``ec``, ``slf_i`` and ``cst``. For each query it
counts:

- ``max_rows``, the rows of the largest relation the solvers compute,
  intermediate ones included;
- ``magic_rows``, the rows of the magic predicates;
- ``similarity_calls``, the calls to ``query_similarity``.

These counts do not depend on the speed or the load of the machine. A
query fails when one of them is more than ``factor`` times its baseline
in ``plan_cost.yaml``, next to the test, plus ``slack`` rows. When a
change makes a query cost more on purpose, rewrite the baselines:

.. code-block:: bash

   NEUROLANG_UPDATE_PLAN_COST=1 uv run pytest \
       packages/neurolang_apps/neurolang_apps/utils/tests/test_plan_cost.py

Then commit ``plan_cost.yaml``. The pull request shows the change of its
baselines, for the reviewers to accept or refuse. Run it without ``-n``
(pytest-xdist): each test rewrites the file.


Building the Documentation
--------------------------

.. code-block:: bash

   make -C doc html

This will build the HTML docs into ``doc/_build/html/``. Open
``doc/_build/html/index.html`` in your browser to preview.

.. note::

   The documentation build executes only the gallery examples whose file
   name matches ``plot_load_destrieux`` (``filename_pattern`` in
   :file:`doc/conf.py`); the other examples are rendered without being run.
   Running them requires the neuroimaging packages (nibabel, nilearn) and
   downloads data.  To skip running the gallery entirely during a quick doc
   build, disable ``plot_gallery``:

   .. code-block:: bash

      make -C doc html SPHINXOPTS="-D plot_gallery=0"


Running the REPL of a Checkout
------------------------------

``uv run --extra apps --extra tui --extra llm neurolang-repl-serve --engine neurosynth`` runs the REPL page of your
checkout in the browser. Its options, and how to serve it to a group of
users, are in :ref:`repl-checkout`.


Submitting a Pull Request
--------------------------

1. Fork the repository on GitHub.
2. Create a feature branch: ``git checkout -b my-feature``
3. Make your changes.
4. Ensure all tests pass: ``uv run pytest packages/``
5. Add a changelog entry under *Unreleased* in ``doc/changelog.rst``.
6. Update docstrings for any changed public API.
7. Push your branch and open a pull request against ``master``.

CI runs on every pull request, also one whose base is the branch of another
pull request (a stacked pull request): the tests are those of the packages
it changes with respect to its base.  Its documentation is the artifact
``docs-pr-NUMBER``; the REPL of a branch is run locally
(see `Running the REPL of a Checkout`_).

**PR checklist:**

* [ ] Tests pass (``uv run pytest packages/``)
* [ ] New code has docstrings (NumPy format)
* [ ] Changelog entry added to ``doc/changelog.rst``
* [ ] No new Sphinx build warnings (``make -C doc html``)


Code Style
----------

NeuroLang follows `PEP 8 <https://peps.python.org/pep-0008/>`_ with
NumPy-style docstrings. Run ``flake8`` before committing:

.. code-block:: bash

   uvx flake8 packages/


Code Rules
----------

Every change to the code base follows these rules. Reviews check them.

**Smallest change.** Make the smallest, most succinct change that does the
job. Before writing a helper, look for an existing function, method or
pattern and build on it; extend an existing code path rather than adding a
parallel one. Drop guards a correctness argument does not need. New tests
are welcome.

**Reuse.** Do not duplicate logic. If a function already does part of the
work, call it, giving it what it reads, rather than copying its traversal.
Lists kept in several places (keywords, completions, highlighting) are
updated together.

**Walkers for logic transformations.** A rewrite of formulas or a planner
over formulas is an ``ExpressionWalker`` or ``PatternWalker`` with
``@add_match`` rules, composed from the existing mixins
(``nl_expr/logic/transformations.py``,
``nl_core/datalog/expression_processing.py``,
``nl_core/probabilistic/transforms.py``), not a recursive function over
``isinstance`` checks. Each rewrite is a logical equivalence, and is
documented as one.

**Minimal patterns.** An ``@add_match`` pattern and its guard match the
smallest expression shape the rule rewrites, not a broad node type with a
large guard or case analysis in the method. Prefer several small rules. A
``PatternWalker`` mixin has no catch-all ``@add_match(Expression)`` rule; a
walker that must visit every node subclasses ``ExpressionWalker``.

**Keep relational algebra patterns.** Rewrite and optimiser classes of the
relational algebra are kept even when nothing uses them yet: they are the
toolkit optimisers are composed from.

**No private imports.** No name starting with ``_`` is imported from another
module. If a helper is needed elsewhere, make it public (rename it at its
definition and every use).

**Fix the bugs you find.** An engine bug met during a change (a crash or a
wrong result) is fixed in that work, with a test against brute force (the
enumeration of the possible worlds for a probabilistic query), not worked
around in guidance or examples.

**Document lifting.** A new lifting rule, a rewrite applied before lifting,
or a change to the conditions of a rule updates
:doc:`probabilistic_lifting` in the same pull request: the strategy, and its
correctness argument with the check of each hypothesis.

**Defaults in configuration, not in code.** Tunable values are read from one
place: the assistant's ``llm/defaults.yaml``, an engine's ``engines.yaml``,
or ``nl_expr/config/config.ini`` for the engine internals. No new
module-level tuning constant; docs that quote a default are checked against
it by a test.

**Commits.** Add files by path (``git add path``), never ``git add -A``:
test runs can leave directories behind. Pull requests are squash-merged, so
keep each one independent on ``master``, or in a stack (see
`Submitting a Pull Request`_).


Adding a New Dataset Engine
----------------------------

The ``neurolang-query`` CLI uses a declarative engine registry to manage
dataset backends.  To add a new engine:

1. Write a YAML entry in ``packages/neurolang_apps/neurolang_apps/utils/engines/engines.yaml``:

   .. code-block:: yaml

      my_dataset:
        description: "Short description of the dataset"
        requires_mni_mask: false
        python_init: "neurolang_apps.utils.engines.my_dataset.init"
        datalog_init: |
          derived_pred(X) :- base_pred(X)
        relations:
          base_pred: "my_dataset/base_data.csv"
        predicates:
          my_predicate:
            arity: 2
            columns: [name, value]
            description: "What this predicate represents"

   The optional fields ``datalog_init`` (inline Datalog rules) and
   ``relations`` (CSV/TSV files loaded as predicates) run after the
   Python init.  See :ref:`concepts` for details.  Example queries
   (``examples``, ``assistant_examples``) and the query assistant's
   ``assistant_guidance`` go in ``engines/my_dataset/examples.yaml`` and
   ``engines/my_dataset/guidance.yaml``, merged into the entry (see
   :ref:`neurolang-engine-registry`).

2. If your engine needs custom Python logic (data downloads, non-trivial
   processing), create the init module at
   ``packages/neurolang_apps/neurolang_apps/utils/engines/my_dataset/init.py`` that defines:

   .. code-block:: python

      from pathlib import Path
      import nibabel as nib
      from neurolang.frontend import NeurolangPDL

      def init_engine(
          nl: NeurolangPDL,
          mask: nib.Nifti1Image | None,
          data_dir: Path
      ) -> None:
          """Register symbols and load data into *nl*."""
          # Register predicates with nl.add_tuple_set, etc.

   If your engine needs the common neuroimaging symbols (``agg_count``,
   ``agg_create_region``, ``agg_create_region_overlay``,
   ``principal_direction``, ``region_union``), set
   ``use_base_symbols: true`` in the YAML entry instead of calling
   ``init_base_engine()`` from Python::

       my_dataset:
         description: "..."
         requires_mni_mask: true
         use_base_symbols: true
         builtins: [exp, log, startswith]
         ...

   This replaces the need for a Python init script when your engine
   only needs the standard neuroimaging symbols plus declarative YAML
   fields (``atlases``, ``relations``, ``datalog_init``, etc.).  See the
   ``destrieux`` engine entry for a complete example of a YAML-only engine.

   For engines that require custom data processing (like NeuroSynth's
   peak coordinate conversion), you still write a Python init module.
   In that case, import and call ``init_base_engine`` if you need the
   base symbols::

       from neurolang.utils.engines.base import init_base_engine

       def init_engine(nl, mask, data_dir):
           init_base_engine(nl, mask)
           # ... custom logic ...

   If using ``use_base_symbols: true`` in the YAML, do **not** also call
   ``init_base_engine`` from Python — the registry handles it for you.

3. Add unit tests in ``packages/neurolang_apps/neurolang_apps/utils/tests/test_cli.py``, specifically
   in the ``TestEngineRegistry`` class to verify that your engine is
   discoverable and its config loads correctly.

4. Run ``uv run pytest packages/neurolang_apps/neurolang_apps/utils/tests/test_cli.py`` to confirm everything
   passes.


Reporting Bugs
--------------

Open an issue on the
`GitHub issue tracker <https://github.com/NeuroLang/NeuroLang/issues>`_.
Include:

* NeuroLang version (``python -c "import neurolang; print(neurolang.__version__)"`` if available)
* Python version
* Operating system
* Minimal reproducible example
