.. _developers:

Developing NeuroLang
====================

NeuroLang is four packages whose rewrites are walkers over expressions, and
this track says how they fit together and how to change them. It is for those
who change NeuroLang and for those who serve its REPL to a group. To use
NeuroLang, see :doc:`users`.

.. toctree::
   :caption: Get started
   :maxdepth: 1
   :hidden:

   contributing
   architecture
   expression_system

.. toctree::
   :caption: Internals
   :maxdepth: 1
   :hidden:

   probabilistic_lifting
   inclusion_exclusion
   sparql_pushdown
   similarity_calibration

.. toctree::
   :caption: Operating
   :maxdepth: 1
   :hidden:

   repl_server

.. toctree::
   :caption: Project
   :maxdepth: 1
   :hidden:

   benchmarks
   authors

Get started
   :doc:`contributing`: the development install, the tests, the rules every
   change follows and how to add an engine; :doc:`architecture`: the
   packages and the path of a query; :doc:`expression_system`: expressions,
   patterns and walkers, which every rewrite is written in.

Internals
   The exact probabilistic solvers (:doc:`probabilistic_lifting`,
   :doc:`inclusion_exclusion`), how a rule body, its templates and a
   transitive closure become a SPARQL query (:doc:`sparql_pushdown`) and how the similarity gate is calibrated
   (:doc:`similarity_calibration`).

Operating
   :doc:`repl_server`: serving the REPL to a group of users, with accounts,
   HTTPS and the AI assistant.

Project
   The :doc:`benchmarks` of ``master``; the :doc:`authors`; the :doc:`changelog`
   is in the top bar.
