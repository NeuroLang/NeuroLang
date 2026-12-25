"""Amendment 23: the reference answer of every question recomputed by the reference NeuroLang program on the
agents' tables and by a SQL query written by hand (DuckDB). No model.
    PQ_N3_TABLES=T python check_gold_n3.py    (writes ../results/amend23_gold_checks.txt)"""
import json
import time

import duckdb

import n3_harness as h
import programs_n3 as g

ACT = "(select study, 1 - product(1 - prob) p, sum(prob) e from region_active where region in ({}) group by study)"


def sql(k):
    A, B = (",".join(map(str, k[x])) for x in ("A", "B"))
    c = k["concept"]
    base = (f"with s as (select study, (study in (select study from concept_of where concept = '{c}'))::int about from selected_study), "
            f"t as (select about, coalesce(a.p, 0) a, coalesce(a.e, 0) e, coalesce(b.p, 0) b, study from s "
            f"left join {ACT.format(A)} a using (study) left join {ACT.format(B or -1)} b using (study)) ")
    if k["kind"] == "twoplus":      # 1 - P(none) - P(exactly one)
        f = f"(select * from region_active where region in ({A}))"
        one = (f"(select study, sum(q) x from (select i.study, i.region, any_value(i.prob) * coalesce(product(1 - j.prob), 1) q from {f} i "
               f"left join {f} j on i.study = j.study and i.region <> j.region group by all) group by study)")
        return base + f"select avg(a - coalesce(x, 0)) from t left join {one} using (study) where about = 1"
    return base + {
        "one": "select avg(a) from t where about = 1", "any": "select avg(a) from t where about = 1",
        "both": "select avg(a * b) from t where about = 1", "onlyfirst": "select avg(a * (1 - b)) from t where about = 1",
        "expected": "select avg(e) from t where about = 1", "given": "select sum(a * b) / sum(a) from t where about = 1",
        "reverse": "select sum(a * about) / sum(a) from t"}[k["kind"]]


con = duckdb.connect()
for n, p in h.arms.table_files().items():
    con.execute(f"create view {n} as select * from '{p}'")
nl = h.build()
gold = json.load(open(h.HERE / "gold_n3.json"))
dn, ds, tmax = [], [], 0
for i, k in gold.items():
    t0 = time.time()
    dn.append(abs(g.answer(nl, g.program(k["kind"], k["concept"], k["A"], k["B"])) - k["gold"]))
    tmax = max(tmax, time.time() - t0)
    ds.append(abs(con.execute(sql(k)).fetchone()[0] - k["gold"]))
text = (f"{len(gold)} reference answers. Largest absolute difference: NeuroLang reference program {max(dn):.1e} "
        f"(slowest {tmax:.1f} s), SQL written by hand {max(ds):.1e}\n")
(h.HERE / "results/amend23_gold_checks.txt").write_text(text)
print(text)
