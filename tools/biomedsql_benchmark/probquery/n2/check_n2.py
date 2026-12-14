"""Part 1 checks of the N2 amendment: sizes, the support of 20 random concept-region pairs
(NeuroLang, lifted only, against E[k]/n to 1e-9, and DuckDB), and the time of one support
query in each. Writes check_n2.json.

    python check_n2.py --tables n2_tables --out check_n2.json
"""

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import n2_engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("check_n2.json"))
    a = ap.parse_args()
    T = a.tables
    res = {"rows": {p.stem: int(len(pd.read_parquet(p))) for p in sorted(T.glob("*.parquet"))}}
    ri = pd.read_parquet(T / "region_in.parquet")
    co = pd.read_parquet(T / "concept_of.parquet")
    # closed form E[k]/n for every (concept, region)
    n = co.groupby("concept").analysis.nunique()
    k = co.merge(ri, on="analysis").groupby(["concept", "region"]).prob.sum()
    cf = (k / n.reindex(k.index.get_level_values(0)).to_numpy())
    rng = np.random.default_rng(5)
    pairs = [cf.index[i] for i in rng.choice(len(cf), 20, replace=False)]
    res["closed_form_pairs"] = len(cf)

    t = time.time()
    nl = n2_engine.build(T, only={"concept_of"})
    res["neurolang_load_seconds"] = round(time.time() - t, 1)
    out, times = [], []
    for c, r in pairs:
        prog = (f"ans(PROB) :- (region_in(a, {int(r)}) & selected_analysis(a) & concept_of(a, '{c}'))"
                f" // (selected_analysis(a) & concept_of(a, '{c}'))")
        t = time.time()
        with nl.scope:
            rows = [tuple(x) for x in nl.execute_datalog_program(prog)]
        times.append(time.time() - t)
        v = float(rows[0][-1]) if rows else 0.0
        out.append((c, int(r), v, float(cf[(c, r)])))
    d = [abs(v - g) for _, _, v, g in out]
    res["neurolang_pairs"] = [{"concept": c, "region": r, "neurolang": v, "closed_form": g}
                              for c, r, v, g in out]
    res["neurolang_max_abs_diff"] = max(d)
    res["neurolang_query_seconds_median"] = round(float(np.median(times)), 2)
    res["neurolang_query_seconds_max"] = round(float(np.max(times)), 2)

    con = duckdb.connect()
    for p in T.glob("*.parquet"):
        con.execute(f"create view {p.stem} as select * from read_parquet('{p}')")
    dt, dd = [], []
    for c, r, _, g in out:
        t = time.time()
        v = con.execute(
            "select sum(ri.prob) / (select count(distinct analysis) from concept_of "
            f"where concept='{c}') from region_in ri join concept_of co using (analysis) "
            f"where co.concept='{c}' and ri.region={r}").fetchone()[0]
        dt.append(time.time() - t)
        dd.append(abs(v - g))
    res["duckdb_max_abs_diff"] = max(dd)
    res["duckdb_query_seconds_median"] = round(float(np.median(dt)), 3)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("neurolang_pairs", "rows")}, indent=1))


if __name__ == "__main__":
    main()
