"""One run: one system, one query, one data directory, in this process.

    python run_one.py SYSTEM QUERY DATA_DIR OUT.json [CONFIG_JSON]

CONFIG_JSON is one option set of the tuning menu of PROTOCOL.md (amendment 1):
ProbLog ``{"kc": "sdd"|"fsdd"|"ddnnf", "per_answer": bool,
"propagate_evidence": bool}``, Scallop exact ``{"k": int}``, NeuroLang
``{"backend": "pandas"|"polars", "contractions": bool}``, ProvSQL (amendment 3)
``{"method": "default"|"compilation", "provenance": "semiring"|"boolean"}``;
omitted keys are the defaults (``DEFAULTS``).  ``config_id`` names an option set.

SYSTEM is ``neurolang``, ``problog``, ``scallop-exact`` (topkproofs with k
larger than any number of proofs: no proof is dropped) or ``scallop-topk``
(topkproofs, k = 3, the default, approximate) or ``provsql`` (PostgreSQL +
ProvSQL, amendment 3; ``provsql_server.py``).  Writes ``OUT.json`` with the
answers and the phase times; ``driver.py`` adds the process wall time and the
peak memory.

Phases (seconds, ``time.perf_counter``, library imports excluded):

* ``load``: the data into the system, from the CSV files (NeuroLang, Scallop:
  pandas then the system's loading call) or the ProbLog program text
  (``problog.program.PrologString`` parse and ``DefaultEngine.prepare``);
* ProbLog also ``ground``, ``compile`` (the SDD) and ``evaluate``;
* ``infer``: everything after loading (for ProbLog the three phases above);
* ProvSQL: ``load`` (tables created, CSV copied in, provenance added and
  ``set_prob`` from the column ``prob`` on the uncertain tables, ANALYZE),
  ``provenance`` (the query building each answer's provenance token) and
  ``probability`` (``probability_evaluate`` on the tokens), ``infer`` their
  sum; the server's start and stop are not timed.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from queries import QUERIES, RELATIONS, UNCERTAIN

EXACT_K = 10**9
DEFAULTS = {
    "neurolang": {"backend": "pandas", "contractions": True},
    "problog": {"kc": "sdd", "per_answer": False, "propagate_evidence": False},
    "scallop-exact": {"k": EXACT_K},
    "scallop-topk": {"k": 3},
    "provsql": {"method": "default", "provenance": "semiring"},
}


def config_id(system, cfg):
    """Name of an option set: the options that differ from the defaults."""
    diff = [f"{k}={v}" for k, v in sorted(cfg.items())
            if DEFAULTS[system].get(k) != v]
    return "default" if not diff else ",".join(diff)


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
def run_neurolang(query, directory, cfg=None):
    cfg = {**DEFAULTS["neurolang"], **(cfg or {})}
    from neurolang.config import config

    if cfg["backend"] != DEFAULTS["neurolang"]["backend"]:
        config.set_query_backend(cfg["backend"])
    config.set("PROBABILISTIC_SOLVER", "contractions", str(cfg["contractions"]))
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
        tmp = path.with_suffix(f".tmp{os.getpid()}")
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


def run_problog(query, directory, cfg=None):
    from problog import get_evaluatable
    from problog.engine import DefaultEngine
    from problog.program import PrologString
    from problog.logic import Constant, Term

    cfg = {**DEFAULTS["problog"], **(cfg or {})}
    q = QUERIES[query]
    path = problog_file(query, directory)
    candidates = None
    t0 = time.perf_counter()
    program = PrologString(path.read_text())
    engine = DefaultEngine()
    database = engine.prepare(program)
    if cfg["per_answer"]:
        # one query per answer: the candidate answers are the values of the
        # answer column in the data (read here, counted in ``load``)
        table, column = q["answer_column"]
        values = read(directory, query)[table][column]
        candidates = sorted(set(values))
    t1 = time.perf_counter()
    evaluatable = get_evaluatable(cfg["kc"])
    answers = {}
    if candidates is None:
        ground = engine.ground_all(
            database, propagate_evidence=cfg["propagate_evidence"])
        t2 = time.perf_counter()
        compiled = evaluatable.create_from(ground)
        t3 = time.perf_counter()
        result = compiled.evaluate()
        t4 = time.perf_counter()
        for term, p in result.items():
            key = tuple(str(a).strip('"') for a in term.args)
            answers[key] = float(p)
    else:
        tg = tc = te = 0.0
        for c in candidates:
            a = time.perf_counter()
            term = Term("ans", Constant(json.dumps(str(c))))
            ground = engine.ground_all(database, queries=[term])
            b = time.perf_counter()
            compiled = evaluatable.create_from(ground)
            d = time.perf_counter()
            result = compiled.evaluate()
            e = time.perf_counter()
            tg, tc, te = tg + b - a, tc + d - b, te + e - d
            for _, p in result.items():
                answers[(str(c),)] = float(p)
        t2, t3, t4 = t1 + tg, t1 + tg + tc, t1 + tg + tc + te
    if q["scallop_post"] == "sum":
        answers = {(): float(sum(answers.values()))}
    return answers, {
        "load": t1 - t0, "ground": t2 - t1, "compile": t3 - t2,
        "evaluate": t4 - t3, "infer": t4 - t1,
    }, {"knowledge_compilation": cfg["kc"], "options": cfg}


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


# -------------------------------------------------------------------- ProvSQL
SQL_TYPES = {"prob": "double precision"}


def provsql_load(conn, directory, query):
    """The query's tables into PostgreSQL: CSV copied in; the uncertain ones
    with provenance and set_prob from their column prob; ANALYZE."""
    for name in QUERIES[query]["tables"]:
        path = Path(directory) / f"{name}.csv"
        header = path.open().readline().strip().split(",")
        cols = ", ".join(f"{c} {SQL_TYPES.get(c, 'text')}" for c in header)
        conn.execute(f"CREATE TABLE {name} ({cols})")
        conn.execute(f"COPY {name} FROM '{path.resolve()}' (FORMAT csv, HEADER true)")
        if name in UNCERTAIN:
            conn.execute(f"SELECT add_provenance('{name}')")
            conn.execute(
                f"DO $$BEGIN PERFORM set_prob(provenance(), prob) FROM {name}; END$$")
        conn.execute(f"ANALYZE {name}")


def provsql_tokens(conn, statements):
    """The provenance phase: (key..., token) rows; the token columns are
    named ``tok...`` (ProvSQL's own appended ``provsql`` column is dropped).
    A list of statements, one row each, gives one row of their tokens."""
    if isinstance(statements, list):
        # an empty result is an impossible event: no token (None)
        return [tuple(t for s in statements
                      for t in (provsql_tokens(conn, s) or [(None,)])[0])]
    cur = conn.execute(statements)
    names = [d.name for d in cur.description]
    keys = [i for i, c in enumerate(names)
            if not c.startswith("tok") and c != "provsql"]
    toks = [i for i, c in enumerate(names) if c.startswith("tok")]
    rows = [tuple(r[i] for i in keys + toks) for r in cur.fetchall()]
    return [r for r in rows if r[-1] is not None]


def provsql_probability(conn, rows, how, cfg):
    """The probability phase on the token rows of the provenance phase."""
    method = ("" if cfg["method"] == "default"
              else ", 'compilation', 'd4'")
    if how == "ratio":
        (ab, b), = rows
        if b is None:              # P(B) = 0: undefined
            return {(): float("nan")}
        if ab is None:
            return {(): 0.0}
        r = conn.execute(f"SELECT probability_evaluate(%s::uuid{method}) / "
                         f"probability_evaluate(%s::uuid{method})", (ab, b))
        return {(): float(r.fetchone()[0])}
    keys = ["|".join(map(str, r[:-1])) for r in rows]
    tokens = [r[-1] for r in rows]
    out = conn.execute(
        f"SELECT k, probability_evaluate(t{method}) FROM "
        f"unnest(%s::text[], %s::uuid[]) AS x(k, t)", (keys, tokens)).fetchall()
    answers = {tuple(k.split("|")) if k else (): float(p) for k, p in out}
    if how == "sum":
        return {(): float(sum(answers.values()))}
    return answers


def run_provsql(query, directory, cfg=None):
    from provsql_server import Server, backend_peak_mb

    cfg = {**DEFAULTS["provsql"], **(cfg or {})}
    q = QUERIES[query]["provsql"]
    server = Server()
    try:
        with server.connect() as conn:
            conn.execute("SET provsql.rv_mc_samples = 0")   # exact or error
            if cfg["provenance"] != "semiring":
                conn.execute(f"SET provsql.provenance = '{cfg['provenance']}'")
            t0 = time.perf_counter()
            provsql_load(conn, directory, query)
            t1 = time.perf_counter()
            rows = provsql_tokens(conn, q["tokens"]) if q["tokens"] else None
            t2 = time.perf_counter()
            conn.execute("SET provsql.last_eval_method = ''")
            if q["eval"] == "expected":     # S6: one statement, all in probability
                value = conn.execute(q["expected"]).fetchone()[0]
                answers = {(): float(value)}
            else:
                answers = provsql_probability(conn, rows, q["eval"], cfg)
            t3 = time.perf_counter()
            methods = conn.execute("SHOW provsql.last_eval_method").fetchone()[0]
            info = {
                "methods": sorted(set(filter(None, methods.split(",")))),
                "options": cfg,
                "backend_peak_mb": backend_peak_mb(conn),
                "server": conn.execute("SELECT version()").fetchone()[0],
                "provsql_build": conn.execute(
                    "SELECT provsql.build_id()").fetchone()[0],
            }
    except Exception:
        sys.stderr.write("server log:\n" + server.log_tail() + "\n")
        raise
    finally:
        server.stop()
    return answers, {"load": t1 - t0, "provenance": t2 - t1,
                     "probability": t3 - t2, "infer": t3 - t1}, info


def main(system, query, directory, out, cfg=None):
    cfg = json.loads(cfg) if cfg else {}
    if system == "neurolang":
        answers, times, info = run_neurolang(query, directory, cfg)
    elif system == "problog":
        answers, times, info = run_problog(query, directory, cfg)
    elif system == "provsql":
        answers, times, info = run_provsql(query, directory, cfg)
    elif system in ("scallop-exact", "scallop-topk"):
        k = cfg.get("k", DEFAULTS[system]["k"])
        answers, times, info = run_scallop(query, directory, k)
    else:
        raise SystemExit(f"unknown system {system}")
    json.dump(
        {
            "system": system, "query": query, "data": str(directory),
            "config": config_id(system, cfg), "options": cfg,
            "answers": [[list(k), v] for k, v in sorted(answers.items())],
            "n_answers": len(answers), "times": times, "info": info,
        },
        open(out, "w"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:6])
