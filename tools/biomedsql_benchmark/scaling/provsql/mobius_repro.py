"""Amendment 3: S1 on micro12 with ProvSQL, default and provenance=boolean,
60 fresh servers each: the Moebius route is nondeterministically wrong.

    python provsql/mobius_repro.py   (data at /scratch/dwasserm/nl_provsql/data)
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import run_one
from collections import Counter
c = Counter()
for k in range(60):
    for cfg in ({}, {"provenance": "boolean"}):
        a, _, info = run_one.run_provsql("S1", "/scratch/dwasserm/nl_provsql/data/micro12", cfg)
        key = (str(cfg), tuple(sorted((k[0], round(v, 9)) for k, v in a.items())), tuple(info["methods"]))
        c[key] += 1
for k, v in c.items(): print(v, k)
