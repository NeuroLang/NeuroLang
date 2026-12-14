"""Build check, not part of any arm (Amendment 16): possible-worlds enumeration
of the MeSH questions with plain Python sets, independent of ``gold.py``'s event
trees and of ``mesh_ancestor.parquet`` (the ancestors are walked on
``mesh_parent.parquet`` with networkx here).

    uv run --no-sync --with networkx python check_gold_mesh.py

Every question whose lineage is at most 16 rows is enumerated; M3 and M4 are
computed unit by unit as in the protocol.
"""

import itertools
import json
from collections import defaultdict

import networkx as nx
import pandas as pd

from build_tables import DATA

LIMIT = 16


def main():
    rd = lambda n: pd.read_parquet(DATA / f"{n}.parquet")
    par = rd("mesh_parent")
    g = nx.DiGraph(list(par.itertuples(index=False)))
    up = lambda m: ({m} | nx.descendants(g, m)) if m in g else {m}
    ind = {(x, m): p for x, m, p in rd("indication_success").itertuples(index=False)}
    ev = {(d, gene, dis): p for d, gene, dis, p in rd("test_evidence").itertuples(index=False)}
    rel = dict(rd("dataset_reliable").itertuples(index=False))
    tgt = defaultdict(set)
    for x, gene in rd("drug_target").itertuples(index=False):
        tgt[x].add(gene)
    approved = set(rd("drug_approved").drug)
    Q = json.load(open("questions_mesh.json"))
    gold = json.load(open("gold_mesh.json"))
    done = bad = 0
    for q in Q:
        t, p = q["template"], q["params"]
        under = lambda X: {k for k in ind if X in up(k[1])}
        if t == "M1":
            units = [(under(p["X"]) & {k for k in ind if k[0] == p["x"]},
                      None)]
        elif t == "M3":
            drugs = sorted({k[0] for k in under(p["X"])})
            units = [({k for k in under(p["X"]) if k[0] == x}, None)
                     for x in drugs]
        elif t == "M4":
            mine = {k for k in ind if k[0] == p["x"]}
            units = [(mine & under(p["X"]), mine & under(p["Y"]))]
        else:  # M2: events are (drug rows under X) and (G reliable AD evidence)
            G = p["G"]
            ds = {x for (x, m) in under(p["X"]) if x in approved
                  and G in tgt[x]}
            rows = {k for k in under(p["X"]) if k[0] in ds}
            evr = {k for k in ev if k[1] == G and k[2] == "AD"}
            rr = {("R", k[0]) for k in evr}
            units = [(rows, evr, rr)]
        total = 0.0
        ok = True
        for u in units:
            if t == "M2":
                rows, evr, rr = u
                keys = ([("I",) + k for k in sorted(rows)]
                        + [("E",) + k for k in sorted(evr)]
                        + sorted(rr))
                pr = {}
                for k in keys:
                    pr[k] = (ind[k[1:]] if k[0] == "I" else
                             ev[k[1:]] if k[0] == "E" else rel[k[1]])
                if len(keys) > LIMIT:
                    ok = False
                    break
                num = 0.0
                for w in itertools.product([0, 1], repeat=len(keys)):
                    on = {k for k, b in zip(keys, w) if b}
                    wt = 1.0
                    for k, b in zip(keys, w):
                        wt *= pr[k] if b else 1 - pr[k]
                    a = any(k[0] == "I" for k in on)
                    b2 = any(("E", d, G, "AD") in on and ("R", d) in on
                             for d in {k[0] for k in evr})
                    num += wt * (a and b2)
                total += num
                continue
            A, B = u
            keys = sorted(A | (B or set()))
            if len(keys) > LIMIT:
                ok = False
                break
            num = den = 0.0
            for w in itertools.product([0, 1], repeat=len(keys)):
                on = {k for k, b in zip(keys, w) if b}
                wt = 1.0
                for k, b in zip(keys, w):
                    wt *= ind[k] if b else 1 - ind[k]
                if B is None:
                    num += wt * bool(on & A)
                    den = 1.0
                elif on & B:
                    den += wt
                    num += wt * bool(on & A)
            total += num / den
        if not ok:
            continue
        done += 1
        good = abs(total - gold[q["id"]]["gold"]) < 1e-9
        bad += not good
        if not good:
            print(q["id"], total, gold[q["id"]]["gold"])
    print(f"{done} of {len(Q)} questions enumerated, {bad} disagree")


if __name__ == "__main__":
    main()
