"""Side probe, not part of the benchmark: does SDD minimisation rescue
NeuroLang's model counting on U1?

    python wmc_minimize_probe.py DATA_DIR QUERY [MINIMIZE]

``nl_core.probabilistic.weighted_model_counting`` builds its SDD manager with
``auto_gc_and_minimize=False`` (ProbLog's manager minimises).  This runs the
unchanged ``run_one.run_neurolang`` once with the manager forced to
``auto_gc_and_minimize=True`` when MINIMIZE is 1, and prints the answer and the
times.  Nothing of NeuroLang is modified on disk.
"""

import sys

from nl_core.probabilistic import weighted_model_counting as wmc

import run_one

directory, query = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3 and sys.argv[3] == "1":
    original = wmc.sdd.SddManager

    class Minimizing(original):
        def __init__(self, *args, **kwargs):
            kwargs["auto_gc_and_minimize"] = True
            super().__init__(*args, **kwargs)

    wmc.sdd.SddManager = Minimizing
answers, times, info = run_one.run_neurolang(query, directory)
print(answers, times, info)
