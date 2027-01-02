.. _benchmarks:

Benchmarks
==========

To tell whether a change makes NeuroLang faster or slower, the timings of
successive commits have to sit side by side. After a push to ``master``, a
GitHub Actions workflow times the newest commit with `airspeed velocity
<https://asv.readthedocs.io/>`_ and adds it to the history below. Hence, a
regression shows as a step in a curve.

.. raw:: html

   <iframe src="https://neurolang.github.io/NeuroLang/" title="Benchmark history"
           loading="lazy" style="width: 100%; height: 80vh; border: 0;"></iframe>

The dashboard also opens `on its own page
<https://neurolang.github.io/NeuroLang/>`_. It covers the chase, queries
through the Datalog frontend, relational algebra operations and two of the exact
probabilistic solvers, :doc:`lifted inference <probabilistic_lifting>` and
weighted model counting, each timed alone.

The dashboard draws one series per machine. Select the machine
``github-actions`` for the current series. The other names are the runners of
older commits.

To confirm a step, both commits have to be timed on one machine, since the
workflow runs on shared runners of varying speed. From a checkout,
``asv continuous <before> <after>`` times the two and reports what changed.
The benchmarks themselves are in the ``benchmarks`` directory.
