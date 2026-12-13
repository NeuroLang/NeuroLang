.. _architecture:

Architecture
============

How NeuroLang is built: the packages and the layers between them, and the
path of a query from its text to its answer. The rules that every change to
the code follows are in :doc:`contributing`; how expressions and walkers
work is in :doc:`expression_system`.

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

#. **Parse.** The frontend (``neurolang.frontend``) reads Datalog text with a
   Lark grammar (``frontend/datalog/standard_syntax.py``), or the syntax
   embedded in Python (:doc:`tutorial_python`), into
   :doc:`expressions <expression_system>`.
#. **Rewrite.** Walkers check and transform the program: logic
   transformations (``nl_expr/logic/transformations.py``), the processing of
   Datalog programs (``nl_core/datalog/expression_processing.py``), the
   restriction of the query to the rules it needs by magic sets
   (``nl_core/probabilistic/magic_sets_processing.py``), and the
   stratification of negation and probabilistic rules
   (``stratify_program`` in ``nl_core/probabilistic/stratification.py``).
#. **Chase.** The deterministic rules are evaluated to their fixpoint by the
   chase (``nl_core/datalog/chase``) on relational algebra plans
   (``nl_core/relational_algebra``), translated from the rules by
   ``nl_core/datalog/translate_to_named_ra.py``.
#. **Solve the probabilistic rules.** The probabilistic stratum (``PROB``,
   ``MARG``...) is given to the solvers of ``probabilistic_solvers`` in this
   order, the next one taking over when one raises ``UnsupportedSolverError``:
   the solver of the small dichotomy theorem, the lifted plans of Dalvi and
   Suciu (:doc:`probabilistic_lifting`), then weighted model counting, the
   general fallback, which compiles the
   lineage of each answer to a sentential decision diagram and counts its
   models.
#. **Chase the rules over the probabilities.** The rules of the
   post-probabilistic stratum, which use the probabilities, are chased again.

The engines of :mod:`neurolang_apps` sit on top: an entry of
``engines.yaml`` (:doc:`engine_configuration`) builds a frontend, loads its
data, and the command line and the REPL (:doc:`repl`) drive it.
