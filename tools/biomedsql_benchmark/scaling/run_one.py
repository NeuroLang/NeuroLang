"""One run: one system, one query, one data directory, in this process.

    python run_one.py SYSTEM QUERY DATA_DIR OUT.json

SYSTEM is ``neurolang``, ``problog``, ``scallop-exact`` (topkproofs with k
larger than any number of proofs: no proof is dropped) or ``scallop-topk``
(topkproofs, k = 3, the default, approximate).  Writes ``OUT.json`` with the
answers and the phase times; ``driver.py`` adds the process wall time and the
peak memory.

Phases (seconds, ``time.perf_counter``, library imports excluded):

* ``load``: the data into the system, from the CSV files (NeuroLang, Scallop:
  pandas then the system's loading call) or the ProbLog program text
  (``problog.program.PrologString`` parse and ``DefaultEngine.prepare``);
* ProbLog also ``ground``, ``compile`` (the SDD) and ``evaluate``;
* ``infer``: everything after loading (for ProbLog the three phases above).
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

from queries import QUERIES, RELATIONS, UNCERTAIN

EXACT_K = 10**9


def facts_of(name, df):
    """Rows of a table as (probability or None, tuple)."""
    cols = RELATIONS[name][0]
    values = df[cols].itertuples(index=False, name=None)
    if name in UNCERTAIN:
        return list(zip(df["prob"].tolist(), values))
    return [(None, v) for v in values]


def read(directory, query):
    return {
        n: pd.read_csv(Path(directory) / f"{n}.csv", keep_default_na=False)
        for n in QUERIES[query]["tables"]
    }


# ------------------------------------------------------------------ NeuroLang
def run_neurolang(query, directory):
    from neurolang.frontend import NeurolangPDL
    from nl_core.probabilistic import (
        dalvi_suciu_lift as lift,
        small_dichotomy_theorem_based_solver as small,
        weighted_model_counting as wmc,
    )

    q = QUERIES[query]
    used = []

    def tracked(name, f):
        def solver(*a, **k):
            r = f(*a, **k)
            used.append(name)
            return r
        return solver

    stack = [("small_dichotomy", small), ("dalvi_suciu_lift", lift)]
    if q["kind"] == "unsafe":
        stack.append(("weighted_model_counting", wmc))
    t0 = time.perf_counter()
    nl = NeurolangPDL(
        probabilistic_solvers=tuple(
            tracked(n, m.solve_succ_query) for n, m in stack
        ),
        probabilistic_marg_solvers=tuple(
            tracked(n, m.solve_marg_query) for n, m in stack
        ),
    )
    tables = read(directory, query)
    for name, df in tables.items():
        cols = RELATIONS[name][0]
        if name in UNCERTAIN:
            df = df[["prob"] + cols]
            nl.add_probabilistic_facts_from_tuples(
                df.itertuples(index=False, name=None), name=name
            )
        else:
            nl.add_tuple_set(
                df[cols].itertuples(index=False, name=None), name=name
            )
    t1 = time.perf_counter()
    with nl.scope:
        rows = [tuple(r) for r in nl.execute_datalog_program(q["nl"])]
    t2 = time.perf_counter()
    answers = {tuple(r[:-1]): float(r[-1]) for r in rows}
    return answers, {"load": t1 - t0, "infer": t2 - t1}, {
        "solver": sorted(set(used)) if used else None
    }


# -------------------------------------------------------------------- ProbLog
def problog_file(query, directory):
    """The ProbLog program of the query's data, written once (not timed)."""
    path = Path(directory) / f"problog_{query}.pl"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(problog_program(query, directory))
        tmp.rename(path)
    return path


def problog_program(query, directory):
    out = []
    for name, df in read(directory, query).items():
        short = RELATIONS[name][1]
        for p, vals in facts_of(name, df):
            args = ",".join(json.dumps(str(v)) for v in vals)
            out.append(f"{p!r}::{short}({args})." if p is not None
                       else f"{short}({args}).")
    out.append(QUERIES[query]["problog"])
    return "\n".join(out)


def run_problog(query, directory):
    from problog import get_evaluatable
    from problog.engine import DefaultEngine
    from problog.program import PrologString

    path = problog_file(query, directory)
    t0 = time.perf_counter()
    program = PrologString(path.read_text())
    engine = DefaultEngine()
    database = engine.prepare(program)
    t1 = time.perf_counter()
    ground = engine.ground_all(database)
    t2 = time.perf_counter()
    evaluatable = get_evaluatable()
    compiled = evaluatable.create_from(ground)
    t3 = time.perf_counter()
    result = compiled.evaluate()
    t4 = time.perf_counter()
    answers = {}
    for term, p in result.items():
        key = tuple(str(a).strip('"') for a in term.args)
        answers[key] = float(p)
    if QUERIES[query]["scallop_post"] == "sum":
        answers = {(): float(sum(answers.values()))}
    return answers, {
        "load": t1 - t0, "ground": t2 - t1, "compile": t3 - t2,
        "evaluate": t4 - t3, "infer": t4 - t1,
    }, {"knowledge_compilation": type(compiled).__name__}


# -------------------------------------------------------------------- Scallop
def run_scallop(query, directory, k):
    import scallopy

    q = QUERIES[query]
    t0 = time.perf_counter()
    ctx = scallopy.ScallopContext(provenance="topkproofs", k=k)
    for name, df in read(directory, query).items():
        short, cols = RELATIONS[name][1], RELATIONS[name][0]
        ctx.add_relation(
            short, tuple(str for _ in cols),
            non_probabilistic=name not in UNCERTAIN,
        )
        facts = facts_of(name, df)
        if name in UNCERTAIN:
            ctx.add_facts(short, [(p, tuple(v)) for p, v in facts])
        else:
            ctx.add_facts(short, [tuple(v) for _, v in facts])
    t1 = time.perf_counter()
    for rule in q["scallop"].split("\n"):
        ctx.add_rule(rule)
    ctx.run()
    post = q["scallop_post"]
    if post == "ratio":
        ab = list(ctx.relation("a_and_b"))
        b = list(ctx.relation("b"))
        answers = {(): (ab[0][0] / b[0][0]) if ab and b else 0.0}
    else:
        rows = list(ctx.relation("ans"))
        if post == "sum":
            answers = {(): float(sum(p for p, _ in rows))}
        else:
            answers = {tuple(v): float(p) for p, v in rows}
    t2 = time.perf_counter()
    return answers, {"load": t1 - t0, "infer": t2 - t1}, {
        "provenance": f"topkproofs(k={k})"
    }


def main(system, query, directory, out):
    if system == "neurolang":
        answers, times, info = run_neurolang(query, directory)
    elif system == "problog":
        answers, times, info = run_problog(query, directory)
    elif system == "scallop-exact":
        answers, times, info = run_scallop(query, directory, EXACT_K)
    elif system == "scallop-topk":
        answers, times, info = run_scallop(query, directory, 3)
    else:
        raise SystemExit(f"unknown system {system}")
    json.dump(
        {
            "system": system, "query": query, "data": str(directory),
            "answers": [[list(k), v] for k, v in sorted(answers.items())],
            "n_answers": len(answers), "times": times, "info": info,
        },
        open(out, "w"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
