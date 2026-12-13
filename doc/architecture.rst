.. _architecture:

Architecture
============

A query to NeuroLang crosses four packages, and each hands the next the
expressions it can work on. This page says what each package holds and what
happens to a query between its text and its answer. The rules that every
change follows are in :doc:`contributing`, and the expressions and walkers
that every rewrite is written in are in :doc:`expression_system`.

.. contents:: On this page
   :local:
   :depth: 1


The packages
------------

The repository is a `uv workspace
<https://docs.astral.sh/uv/concepts/projects/workspaces/>`_ of four
packages, each of which imports only the ones before it:

=============================  ==============================================
``packages/nl_expr``           the expression engine: expressions, walkers,
                               types, logic, configuration
``packages/nl_core``           relational algebra and its sets, Datalog,
                               probabilistic Datalog
``packages/neurolang``         the languages and frontends, brain regions
``packages/neurolang_apps``    the command line, its interactive mode, the
                               query assistant, the engines
=============================  ==============================================

``.importlinter`` states these layers, which CI checks with
``uv run lint-imports``. A module put in the wrong package, or importing
one above it, fails that check. The modules keep their former names under
``neurolang``: ``neurolang.datalog`` is ``nl_core.datalog``, and
``neurolang.utils.cli`` is ``neurolang_apps.utils.cli``. Code inside the
packages imports the new names.

The tests of a package are in it, beside the modules they test, and use
only that package and the ones before it. CI runs the tests of the
packages a pull request changes and of those built on them.


The path of a query
-------------------

To answer a query, NeuroLang rewrites it into expressions that a solver can
evaluate, and it chooses the solver by what the query needs. The frontend
turns the text into expressions, walkers rewrite them, the chase evaluates the
deterministic rules and the probabilistic solvers evaluate the rest.

::

   ┌─────────────────────────────────────────────────────────┐
   │                    User / Python                        │
   │     NeurolangDL  /  NeurolangPDL  frontend              │
   │           (packages/neurolang: neurolang.frontend)      │
   └───────────────────────┬─────────────────────────────────┘
                           │  Datalog/probabilistic program
                           ▼
   ┌─────────────────────────────────────────────────────────┐
   │          Intermediate Representation (IR)               │
   │   Expressions, symbol table, type system                │
   │   (packages/nl_expr: nl_expr.expressions, .logic)       │
   └───────────────────────┬─────────────────────────────────┘
                           │  Relational algebra plan
                           ▼
   ┌─────────────────────────────────────────────────────────┐
   │                     Solver                              │
   │   Chase algorithm, relational algebra, SDD/WMC          │
   │   (packages/nl_core: nl_core.datalog, .probabilistic)   │
   └─────────────────────────────────────────────────────────┘

A query, for ``NeurolangPDL``, goes through these steps:

#. **Parse.** The frontend reads Datalog text with a Lark grammar, in
   ``frontend/datalog/standard_syntax.py``, or the syntax embedded in Python
   that :doc:`tutorial_python` describes, into
   :doc:`expressions <expression_system>`.
#. **Rewrite.** Walkers check and transform the program. They are the logic
   transformations of ``nl_expr/logic/transformations.py``, the processing of
   Datalog programs of ``nl_core/datalog/expression_processing.py``, the
   restriction of the query to the rules it needs by magic sets, which is
   ``magic_rewrite`` in ``nl_core/datalog/magic_sets.py`` adapted to
   probabilistic programs by ``nl_core/probabilistic/magic_sets_processing.py``,
   and the split of the program into its deterministic, probabilistic and
   post-probabilistic strata by ``stratify_program`` in
   ``nl_core/probabilistic/stratification.py``.
#. **Chase.** The chase of ``nl_core/datalog/chase`` evaluates the
   deterministic rules to their fixpoint, on the relational algebra plans of
   ``nl_core/relational_algebra`` that
   ``nl_core/datalog/translate_to_named_ra.py`` builds from the rules. It
   stratifies negation itself.
#. **Solve the probabilistic rules.** The probabilistic stratum, with
   ``PROB`` and ``MARG``, goes to the solvers of ``probabilistic_solvers`` in
   this order: the solver of the small dichotomy theorem, the lifted plans of
   Dalvi and Suciu that :doc:`probabilistic_lifting` describes, and weighted
   model counting. The next solver takes over when one raises
   ``UnsupportedSolverError``, and weighted model counting is the general
   fallback, which compiles the lineage of each answer to a sentential
   decision diagram and counts its models.
#. **Chase the rules over the probabilities.** The rules of the
   post-probabilistic stratum, which use the probabilities, are chased again.

Hence a rewrite belongs to the layer that owns the expressions it changes, and
a new solver is a new entry of ``probabilistic_solvers``, tried after those
before it.

The engines of :mod:`neurolang_apps` sit on top of this path. An entry of
``engines.yaml``, described in :doc:`engine_configuration`, builds a frontend
and loads its data, and the command line and the REPL of :doc:`repl` drive it.
