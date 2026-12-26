"""Run programs on one database directory and write their values. No model call.

    python h2/label.py LANG ITEMS.json DBDIR OUT.jsonl     # LANG: sql | provsql | neurolang | gold

ITEMS is a list of {"key", "lang", "text"}; for ``gold`` it is candidates.json (values by enumeration of the possible
worlds, through a BDD, which no engine under test computes). The value of a program is the last cell of its one row;
no row, or an empty last cell, is 0 (the event has no supporting row), and anything else is an error.
"""
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
LIMIT = int(os.environ.get("H2_LIMIT", 60))


class Alarm(Exception):
    pass


def value(rows):
    if not rows:
        return {"value": 0.0, "empty": True}
    if len(rows) > 1:
        return {"error": f"{len(rows)} rows"}
    v = rows[0][-1]
    if isinstance(v, str) and v.endswith(" (*)"):
        v = v[:-4]
    try:
        v = float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return {"error": f"not a number: {v!r:.60}"}
    return {"value": 0.0, "empty": True} if math.isnan(v) else {"value": v}


def sql_backend(db):
    import duckdb

    con = duckdb.connect(":memory:", config={"threads": 2})
    for f in Path(db).glob("*.parquet"):
        con.execute(f"CREATE TABLE {f.stem} AS SELECT * FROM read_parquet('{f}')")
    con.execute("SET enable_external_access = false")

    def run(text):
        import threading

        timer = threading.Timer(LIMIT, con.interrupt)
        timer.start()
        try:
            return con.execute(text).fetchall()
        finally:
            timer.cancel()
    return run


def provsql_backend(db):
    sys.path.insert(0, str(H.parents[1] / "scaling"))
    import atexit

    import psycopg
    import provsql_server
    from build_tables import UNCERTAIN
    from provsql_agent import _copy_table

    state = {}

    def start():
        """A new server; also after a program that crashed the last one."""
        if state:
            state["server"].stop()
        server = state["server"] = provsql_server.Server()
        with server.connect() as conn:
            for f in sorted(Path(db).glob("*.parquet")):
                _copy_table(conn, f.stem, f, ())
                if f.stem in UNCERTAIN:
                    conn.execute(f"SELECT add_provenance('{f.stem}')")
                    conn.execute(f"DO $$BEGIN PERFORM set_prob(provenance(), prob) FROM {f.stem}; END$$")
                conn.execute(f"ANALYZE {f.stem}")

    start()
    atexit.register(lambda: state["server"].stop())

    def run(text):
        try:
            return query(text)
        except psycopg.OperationalError as e:
            if not isinstance(e, psycopg.errors.QueryCanceled):
                start()
            raise

    def query(text):
        with psycopg.connect(state["server"].conninfo, autocommit=True) as c:
            c.execute(f"SET statement_timeout = '{LIMIT}s'")
            c.execute("SET provsql.rv_mc_samples = 0")
            cur = c.execute(text.strip().rstrip(";"), prepare=False)
            n = len(cur.description) - (cur.description[-1].name == "provsql")
            return [r[:n] for r in cur.fetchmany(3)]
    return run


def neurolang_backend(db):
    import engine

    engine.DATA = Path(db)
    nl = engine.build(with_biomedsql=False, mesh="E")

    def run(text):
        with nl.scope:
            out = nl.execute_datalog_program(text)
        return [tuple(r) for r in out]
    return run


def gold_backend(db):
    import gold
    import hard_algebra
    from gold_hard import TEMPLATES, HardDB
    from hard_algebra import exact_bdd

    lineage = hard_algebra.lineage_of

    def by_dataset(unit):
        """The rows of a dataset side by side, its reliability first: the BDD stays small when genes share datasets."""
        ks = lineage(unit)
        return sorted(ks, key=lambda k: (k[1], k[0] != "R", k)) if any(k[0] == "R" for k in ks) else ks

    hard_algebra.lineage_of = by_dataset
    d = HardDB(db)
    sys.path.insert(0, str(H))
    try:
        from mutants import mutants
    except ImportError:
        mutants = lambda db, t, p: {}

    def run(q):
        t, p = q["template"], q["params"]
        if "C" in p and "H" in p and p["C"] not in d.children.get(p["H"], []):
            return {}                                   # the question says that C is a child of H; here it is not
        if t == "P6a" and p["g0"] not in d.T.get(p["x"], []):
            return {}                                   # the question says that g0 is a target of x
        make = {**gold.TEMPLATES, **TEMPLATES}[t]
        total = lambda us: sum(exact_bdd(u, d.prob) for u in us)
        return {"gold": total(make(d, **q["params"])),
                **{k: total(us) for k, us in mutants(d, t, q["params"]).items()}}
    return run


def main(lang, items, db, out):
    items = json.load(open(items))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(Alarm()))
    run = {"sql": sql_backend, "provsql": provsql_backend, "neurolang": neurolang_backend, "gold": gold_backend}[lang](db)
    with open(out, "w") as f:
        for it in items:
            if lang != "gold" and it["lang"] != lang:
                continue
            t0 = time.time()
            signal.alarm(LIMIT + 30)
            try:
                r = {"values": run(it)} if lang == "gold" else value(run(it["text"]))
            except Alarm:
                r = {"error": "timeout"}
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            finally:
                signal.alarm(0)
            key = it["id"] if lang == "gold" else it["key"]
            f.write(json.dumps({"key": key, "db": Path(db).name, **r, "s": round(time.time() - t0, 2)}) + "\n")
            f.flush()


if __name__ == "__main__":
    main(*sys.argv[1:5])
