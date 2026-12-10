"""Chains of the timed grid from the tuning choice.

    python make_chains.py tuning.json OUT.txt

One line ``system|options json|query`` per chain: for NeuroLang, ProbLog and
Scallop exact the default and, when the chosen option set differs, the chosen
one; Scallop top-3 once.
"""

import json
import sys

from queries import QUERIES

report = json.load(open(sys.argv[1]))
chosen = {(r["system"], r["query"]): r["chosen_options"] for r in report
          if r["chosen"] != "default"}
lines = []
for system in ("neurolang", "problog", "scallop-exact", "scallop-topk"):
    for q in QUERIES:
        lines.append(f"{system}|{{}}|{q}")
        c = chosen.get((system, q))
        if c:
            lines.append(f"{system}|{json.dumps(c)}|{q}")
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
print(len(lines), "chains")
