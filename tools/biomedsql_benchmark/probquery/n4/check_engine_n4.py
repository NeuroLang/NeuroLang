"""Draft amendment 25, no model: the reference program and the closed form of the twelve types against the enumeration of
the possible worlds, on small random tables.    python check_engine_n4.py [N]"""
import sys

import numpy as np
import pandas as pd

import programs_n4 as g
from check_engine_n3 import worlds

rng, bad, done, worst = np.random.default_rng(25), 0, 0, 0.0
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
    studies = [f"s{k}" for k in range(rng.integers(2, 5))]
    cells = [(s, r) for s in studies for r in range(1, 7)]
    pick = rng.choice(len(cells), size=min(len(cells), 10), replace=False)
    facts = [(float(rng.uniform(.05, .95)), *cells[k]) for k in pick]
    con = {(s, c) for s in studies for c in ("c1", "c2") if rng.random() < .6} | {(studies[0], "c1"), (studies[0], "c2")}
    df, dc = pd.DataFrame(facts, columns=["prob", "study", "region"]), pd.DataFrame(sorted(con), columns=["study", "concept"])
    nl = g.engine(df, studies, dc)
    ws = list(worlds(facts, studies))
    for kind in g.KINDS:
        A, B, D = ([1] if kind == "one" else [1, 2]), [3, 4], [5, 6]
        num = den = 0.0
        for w, s, act in ws:
            n = [sum((s, r) in act for r in R) for R in (A, B, D)]
            ok, v = g.event(kind, *n, (s, "c1") in con, (s, "c2") in con)
            den, num = den + w * ok, num + w * ok * v
        if not den:
            continue
        want, got = num / den, g.answer(nl, g.program(kind, "c1", A, B, D, "c2"))
        closed = g.closed_form(kind, df, studies, dc, "c1", A, B, D, "c2")
        e = max(abs(got - want), abs(closed - want))
        done, bad, worst = done + 1, bad + (e > 1e-9), max(worst, e)
        if e > 1e-9:
            print(i, kind, "enumeration", want, "engine", got, "closed form", closed)
print(f"{done} checks on {i + 1} random tables, {bad} wrong, largest difference {worst:.1e}")
