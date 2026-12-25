"""Draft amendment 24: can ProvSQL answer the N3 question types? No model call.

    python provsql_n3.py build --tables AGENT_TABLES --template DIR
    python provsql_n3.py check --template DIR --gold gold_n3.json --out OUT.json

Loads the agents' tables as n2/provsql_n2.py does: region_active tracked with probability prob, selected_study one
uniform block (repair_key), the rest untracked. ``check`` writes each of the 80 questions of Amendment 23 as one query
with no arithmetic on probabilities, and compares with the reference answers, by the default method, by tree
decomposition, by the ratio P(n and d) / P(d) of two default evaluations, and by P(n) / P(d), the
same here because every event n of these questions implies what is known, d. ``expected counts`` leaves the choice out: see ``counts``.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent / "n2"), str(H.parent.parent / "scaling")]
import provsql_server  # noqa: E402
from provsql_n2 import copy_table  # noqa: E402

TABLES = ["region_active", "selected_study", "concept_of", "region_label", "region_network"]
S = "selected_study s JOIN concept_of c USING (study)"
ACT = "region_active {x} ON {x}.study = s.study AND {x}.region IN ({r})"


def token(frm, where="true"):
    return f"(SELECT provenance() FROM (SELECT DISTINCT 1 FROM {frm} WHERE {where}) q{abs(hash((frm, where)))})"


def query(k):
    c = f"c.concept = '{k['concept']}'"
    A, B = (",".join(map(str, k[x])) for x in "AB")
    a, b = ACT.format(x="a", r=A), ACT.format(x="b", r=B or -1)
    about = token(S, c)
    kind = k["kind"]
    if kind == "expected":      # over the studies about c, by the expectation of the count divided by nothing: E[N ; about]
        return (f"SELECT expected(COUNT(*)) FROM (SELECT DISTINCT a.region FROM {S} JOIN {a} WHERE {c}) z")
    if kind == "twoplus":
        n = token(f"{S} JOIN {a} JOIN {ACT.format(x='b', r=A)} AND a.region < b.region", c)
        return f"SELECT probability_evaluate(n | d) FROM (SELECT {n} n, {about} d) e"
    if kind == "onlyfirst":
        n = (f"(SELECT provenance() FROM (SELECT DISTINCT 1 FROM (SELECT DISTINCT s.study FROM {S} JOIN {a} WHERE {c} "
             f"EXCEPT SELECT DISTINCT b.study FROM region_active b WHERE b.region IN ({B})) w) v)")
        return f"SELECT probability_evaluate(n | d) FROM (SELECT {n} n, {about} d) e"
    n, d = {"one": (token(f"{S} JOIN {a}", c), about), "any": (token(f"{S} JOIN {a}", c), about),
            "both": (token(f"{S} JOIN {a} JOIN {b}", c), about),
            "given": (token(f"{S} JOIN {a} JOIN {b}", c), token(f"{S} JOIN {a}", c)),
            "reverse": (token(f"{S} JOIN {a}", c), token(f"selected_study s JOIN {a}"))}[kind]
    return f"SELECT probability_evaluate(n | d) FROM (SELECT {n} n, {d} d) e"


def counts(k):
    """The same question without the random choice: expected numbers of studies over the population the question
    names, E[# studies about c where the event holds] / # studies about c (given, reverse: over an expected number)."""
    A, B = (",".join(map(str, k[x])) for x in "AB")
    C, W = "concept_of c", f"c.concept = '{k['concept']}'"
    j = "JOIN region_active {x} ON {x}.study = c.study AND {x}.region IN ({r})"
    a, b = j.format(x="a", r=A), j.format(x="b", r=B or -1)
    num = lambda frm, where, col="c.study": f"(SELECT expected(COUNT(*)) v FROM (SELECT DISTINCT {col} FROM {frm} WHERE {where}) z)"
    all_ = f"(SELECT count(*)::float v FROM concept_of c WHERE {W})"
    kind = k["kind"]
    if kind == "onlyfirst":
        n = (f"(SELECT expected(COUNT(*)) v FROM (SELECT DISTINCT c.study FROM {C} {a} WHERE {W} EXCEPT "
             f"SELECT DISTINCT b.study FROM region_active b WHERE b.region IN ({B})) z)")
        return f"SELECT n.v / d.v FROM {n} n, {all_} d"
    n, d = {"one": (num(f"{C} {a}", W), all_), "any": (num(f"{C} {a}", W), all_), "both": (num(f"{C} {a} {b}", W), all_),
            "twoplus": (num(f"{C} {a} {j.format(x='b', r=A)} AND a.region < b.region", W), all_),
            "expected": (num(f"{C} {a}", W, "c.study, a.region"), all_),
            "given": (num(f"{C} {a} {b}", W), num(f"{C} {a}", W)),
            "reverse": (num(f"{C} {a}", W), f"(SELECT expected(COUNT(*)) v FROM (SELECT DISTINCT study FROM region_active WHERE region IN ({A})) z)")}[kind]
    return f"SELECT n.v / d.v FROM {n} n, {d} d"


def build(a):
    server = provsql_server.Server()
    try:
        with server.connect() as conn:
            for name in TABLES:
                df = pd.read_parquet(a.tables / f"{name}.parquet")
                copy_table(conn, name, df)
                if name == "region_active":
                    conn.execute("SELECT add_provenance('region_active')")
                    conn.execute("DO $$BEGIN PERFORM set_prob(provenance(), prob) FROM region_active; END$$")
                elif name == "selected_study":
                    conn.execute("SELECT repair_key('selected_study', '')")
                print(name, len(df), flush=True)
            for t, c in (("region_active", "study"), ("region_active", "region"), ("concept_of", "concept"),
                         ("concept_of", "study"), ("selected_study", "study"), ("region_label", "name")):
                conn.execute(f"CREATE INDEX ON {t} ({c})")
            for name in TABLES:
                conn.execute(f"ANALYZE {name}")
        server.proc.send_signal(2)
        server.proc.wait()
        shutil.rmtree(a.template, ignore_errors=True)
        shutil.copytree(server.data, a.template, symlinks=True)
    finally:
        server.stop()


def check(a):
    gold = json.load(open(a.gold))
    server, res = provsql_server.Server.from_data(a.template), []
    try:
        with server.connect() as conn:
            conn.execute("SET statement_timeout = '300s'")
            for i, k in gold.items():
                q = query(k)
                g = k["gold"] * (k["n_train"] / a.n if k["kind"] == "expected" else 1)
                ways = {"default": q}
                if "n | d" in q:
                    ways["tree-decomposition"] = q.replace("(n | d)", "(n | d, 'tree-decomposition')")
                    ways["ratio"] = q.replace("probability_evaluate(n | d)", "probability_evaluate(provenance_times(n, d)) / probability_evaluate(d)")
                    ways["parts"] = q.replace("probability_evaluate(n | d)", "probability_evaluate(n) / probability_evaluate(d)")
                ways["expected counts"] = counts(k)
                for w, qq in ways.items():
                    if a.ways and w not in a.ways.split(","):
                        continue
                    t = time.time()
                    try:
                        v = conn.execute(qq).fetchone()[0]
                        r = {"value": float(str(v).split()[0]) if v is not None else None, "error": None}
                    except Exception as e:  # noqa: BLE001
                        conn.rollback()
                        r = {"value": None, "error": str(e)[:160]}
                    ref = k["gold"] if w == "expected counts" else g
                    r |= {"id": i, "kind": k["kind"], "way": w, "gold": ref, "n": k["n_train"], "seconds": round(time.time() - t, 2)}
                    res.append(r)
                    print(r, flush=True)
    finally:
        server.stop()
    json.dump(res, open(a.out, "w"), indent=1)
    d = pd.DataFrame(res)
    d["ok"] = (d.value - d.gold).abs() <= 1e-9
    print(d.groupby(["kind", "way"]).agg(right=("ok", "sum"), n=("ok", "size"), errors=("error", "count"), slowest=("seconds", "max")).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check"])
    ap.add_argument("--tables", type=Path)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--n", type=int, default=14281)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--ways", help="only these, separated by commas")
    a = ap.parse_args()
    globals()[a.what](a)
