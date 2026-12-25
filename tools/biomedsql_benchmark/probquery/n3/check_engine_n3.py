"""Amendment 23, engine check, no model and no score: the reference program of each question
type against (1) enumeration of the possible worlds on small random tables, and (2) the closed
form at full size on the training studies.

    python check_engine_n3.py small [N]
    python check_engine_n3.py full TABLES_DIR [half|integrated]
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

import programs_n3 as g


def worlds(facts, studies):
    """(probability, chosen study, set of active (study, region)) of every possible world."""
    for on in itertools.product((0, 1), repeat=len(facts)):
        w = np.prod([p if b else 1 - p for b, (p, _, _) in zip(on, facts)])
        act = {(s, r) for b, (_, s, r) in zip(on, facts) if b}
        for s in studies:
            yield w / len(studies), s, act


def enumerate_answer(kind, facts, studies, con, c, A, B):
    num = den = 0.0
    for w, s, act in worlds(facts, studies):
        a = sum((s, r) in act for r in A)
        b = sum((s, r) in act for r in B)
        about = (s, c) in con
        given, value = g.event(kind, a, b, about)
        den += w * given
        num += w * given * value
    return num / den if den else None


def small(n):
    bad = done = 0
    rng = np.random.default_rng(23)
    for i in range(n):
        studies = [f"s{k}" for k in range(rng.integers(2, 5))]
        cells = [(s, r) for s in studies for r in range(1, 6)]
        pick = rng.choice(len(cells), size=min(len(cells), 9), replace=False)
        facts = [(float(rng.uniform(.05, .95)), *cells[k]) for k in pick]
        con = {(s, c) for s in studies for c in ("c1", "c2") if rng.random() < .6} | {(studies[0], "c1")}
        A, B = [1, 2, 3], [4, 5]
        nl = g.engine(pd.DataFrame(facts, columns=["prob", "study", "region"]), studies,
                      pd.DataFrame(sorted(con), columns=["study", "concept"]))
        df = pd.DataFrame(facts, columns=["prob", "study", "region"])
        for kind in g.KINDS:
            want = enumerate_answer(kind, facts, studies, con, "c1", A[:1] if kind == "one" else A, B)
            args = ("c1", A[:1] if kind == "one" else A, B)
            closed = g.closed_form(kind, df, studies, pd.DataFrame(sorted(con), columns=["study", "concept"]), *args)
            try:
                got = g.answer(nl, g.program(kind, *args))
            except Exception as e:  # noqa: BLE001
                got = f"{type(e).__name__}: {str(e)[:150]}"
            ok = want is None or (isinstance(got, float) and abs(got - want) < 1e-9)
            okc = want is None or abs(closed - want) < 1e-9
            done += 1
            bad += not (ok and okc)
            if not (ok and okc):
                print(i, kind, "enumeration", want, "engine", got, "closed", closed, flush=True)
    print(f"small tables: {done - bad}/{done} answers equal enumeration (engine and closed form, 1e-9)")


def full(tables, column):
    t = pd.read_parquet(f"{tables}/tuples.parquet")
    st = pd.read_parquet(f"{tables}/studies.parquet")
    con = pd.read_parquet(f"{tables}/concept_of.parquet")
    tr = sorted(st[~st.held].study)
    t = t[t.study.isin(set(tr)) & (t[column] > 0)].rename(columns={column: "prob"})[["prob", "study", "region"]]
    con = con[con.study.isin(set(tr))]
    t0 = time.time()
    nl = g.engine(t, tr, con)
    print(f"engine: {len(t)} facts, {len(tr)} studies, built in {time.time() - t0:.1f} s", flush=True)
    c = con.concept.value_counts().index[5]
    A, B = list(range(1, 13)), list(range(100, 109))
    for kind in g.KINDS:
        args = (c, A[:1] if kind == "one" else A, B)
        want = g.closed_form(kind, t, tr, con, *args)
        t0 = time.time()
        try:
            got = g.answer(nl, g.program(kind, *args))
            res = f"difference from closed form {abs(got - want):.1e}"
        except Exception as e:  # noqa: BLE001
            res = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"{kind:10s} {time.time() - t0:6.1f} s  {res}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "small":
        small(int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        full(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "half")
