"""The shim (provsql_n2.py) against numpy gold on five query shapes, as the read-only agent role.

    python provsql_n2_checks.py --tables n2_tables --template agentdb_n2 --out provsql_n2_checks.json

Shapes (uniform choice over the training analyses, ``selected_analysis``):
 S  support          P(R | about C)                          probability_evaluate(n | d)
 X  existence        P(some region of K | about C)           ... DISTINCT over a join with region_network
 J  joint            P(R1 and R2 | about C)
 N  negation         P(R | about C1 and not C2)
 E  expected count   E[# regions of K reported by the selected analysis, about C]  expected(COUNT(*))
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/scratch/dwasserm/nl_provsql/code/tools/biomedsql_benchmark/scaling")
import provsql_server  # noqa: E402

JOIN = "region_in ri JOIN selected_analysis s USING (analysis) JOIN concept_of c USING (analysis)"
SQL = {
    "S": f"""SELECT probability_evaluate(n | d) FROM
 (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 FROM {JOIN} WHERE c.concept='{{c}}' AND ri.region={{r}}) x) AS n,
  (SELECT provenance() FROM (SELECT DISTINCT 1 FROM selected_analysis s JOIN concept_of c USING (analysis) WHERE c.concept='{{c}}') y) AS d) e""",
    "X": f"""SELECT probability_evaluate(n | d) FROM
 (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 FROM {JOIN} JOIN region_network rn ON rn.region=ri.region WHERE c.concept='{{c}}' AND rn.network='{{k}}') x) AS n,
  (SELECT provenance() FROM (SELECT DISTINCT 1 FROM selected_analysis s JOIN concept_of c USING (analysis) WHERE c.concept='{{c}}') y) AS d) e""",
    "J": f"""SELECT probability_evaluate(n | d) FROM
 (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 FROM region_in a1 JOIN region_in a2 ON a1.analysis=a2.analysis JOIN selected_analysis s ON s.analysis=a1.analysis JOIN concept_of c ON c.analysis=a1.analysis WHERE c.concept='{{c}}' AND a1.region={{r}} AND a2.region={{r2}}) x) AS n,
  (SELECT provenance() FROM (SELECT DISTINCT 1 FROM selected_analysis s JOIN concept_of c USING (analysis) WHERE c.concept='{{c}}') y) AS d) e""",
    "N": f"""SELECT probability_evaluate(n | d) FROM
 (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 FROM {JOIN} WHERE c.concept='{{c}}' AND ri.region={{r}} AND NOT EXISTS (SELECT 1 FROM concept_of c2 WHERE c2.analysis=ri.analysis AND c2.concept='{{c2}}')) x) AS n,
  (SELECT provenance() FROM (SELECT DISTINCT 1 FROM selected_analysis s JOIN concept_of c USING (analysis) WHERE c.concept='{{c}}' AND NOT EXISTS (SELECT 1 FROM concept_of c2 WHERE c2.analysis=s.analysis AND c2.concept='{{c2}}')) y) AS d) e""",
    "E": f"""SELECT expected(COUNT(*)) FROM (SELECT DISTINCT ri.region FROM {JOIN} JOIN region_network rn ON rn.region=ri.region WHERE c.concept='{{c}}' AND rn.network='{{k}}') z""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    T = a.tables
    ri = pd.read_parquet(T / "region_in.parquet")
    co = pd.read_parquet(T / "concept_of.parquet")
    rn = pd.read_parquet(T / "region_network.parquet")
    N = pd.read_parquet(T / "selected_analysis.parquet").analysis.nunique()
    n = co.groupby("concept").analysis.nunique().sort_values()
    rng = np.random.default_rng(7)
    res = []
    server = provsql_server.Server.from_data(a.template)
    import psycopg
    try:
        with psycopg.connect(server.conninfo.replace("user=postgres", "user=agent"),
                             autocommit=True) as conn:
            for trial in range(6):
                c = n.index[int(rng.integers(len(n) // 4, 3 * len(n) // 4))] if trial else n.index[len(n) // 2]
                c2 = n.index[int(rng.integers(0, len(n)))]
                an = co[co.concept == c].analysis.unique()
                sub = ri[ri.analysis.isin(an)]
                top = sub.groupby("region").prob.sum().sort_values(ascending=False)
                r, r2 = int(top.index[0]), int(top.index[1])
                K = ["ContA", "DefaultB", "SalVentAttnA", "DorsAttnA", "subcortex", "VisCent"][trial]
                inK = set(rn[rn.network == K].region)
                P = sub.pivot_table(index="analysis", columns="region", values="prob", fill_value=0.0)
                gold = {
                    "S": P[r].sum() / len(an),
                    "X": (1 - (1 - P[[x for x in P.columns if x in inK]]).prod(axis=1)).sum() / len(an),
                    "J": (P[r] * P[r2]).sum() / len(an),
                    "E": P[[x for x in P.columns if x in inK]].sum().sum() / N,
                }
                an2 = set(co[co.concept == c2].analysis)
                keep = [x for x in an if x not in an2]
                P2 = P.loc[[x for x in P.index if x not in an2]]
                gold["N"] = P2[r].sum() / len(keep) if keep else float("nan")
                for shape, q in SQL.items():
                    if shape == "N" and not keep:
                        continue
                    t = time.time()
                    try:
                        v = float(conn.execute(q.format(c=c, r=r, r2=r2, k=K, c2=c2)).fetchone()[0])
                        err = None
                    except Exception as e:  # noqa: BLE001
                        v, err = None, str(e)[:150]
                    res.append({"shape": shape, "concept": c, "n_analyses": int(len(an)),
                                "provsql": v, "gold": float(gold[shape]), "error": err,
                                "abs_diff": None if v is None else abs(v - gold[shape]),
                                "seconds": round(time.time() - t, 2)})
                    print(res[-1], flush=True)
    finally:
        server.stop()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
