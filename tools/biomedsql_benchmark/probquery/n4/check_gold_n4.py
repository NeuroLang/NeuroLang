"""Draft amendment 25, no model: every reference answer of questions_n4.json recomputed by the reference NeuroLang program
on the agents' tables, with the two lifted solvers.    PQ_N3_TABLES=T python check_gold_n4.py  (writes ../results/amend25_gold_checks.txt)"""
import json
import time

import programs_n4 as g
import n3_harness as h

nl, gold = h.build(), json.load(open(h.HERE / "gold_n4.json"))
d, slow = [], 0
for i, k in gold.items():
    t = time.time()
    d.append((abs(g.answer(nl, g.program(k["kind"], k["concept"], k["A"], k["B"], k["D"], k["concept2"])) - k["gold"]), i))
    slow = max(slow, time.time() - t)
text = f"{len(gold)} reference answers, closed form against the reference NeuroLang program: largest absolute difference {max(d)[0]:.1e} ({max(d)[1]}), slowest {slow:.1f} s\n"
(h.HERE / "results/amend25_gold_checks.txt").write_text(text)
print(text)
