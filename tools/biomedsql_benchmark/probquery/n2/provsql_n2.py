"""The ProvSQL template of the N2 arms (S3) and the timing of one support query.

    python provsql_n2.py build  --tables n2_tables --template /scratch/dwasserm/nl_provsql/agentdb_n2
    python provsql_n2.py shim   --tables n2_tables --template ...     # the evaluation shim, below
    python provsql_n2.py time   --tables n2_tables --template ... --out provsql_n2_time.json

The tables of build_n2.py as ``provsql_agent.build_template`` loads the benchmark's: lower-case
names, bigint/double/text, a read-only role ``agent`` that may not run the functions that change
provenance. ``region_in`` is tracked (``add_provenance``, probability = ``prob``);
``selected_analysis`` is ONE uniform block made here by ``repair_key('selected_analysis', '')`` --
the agent may not (``provsql_agent.MUTATORS``). Everything else is deterministic and untracked.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/scratch/dwasserm/nl_provsql/code/tools/biomedsql_benchmark/scaling")
import provsql_server  # noqa: E402

TABLES = {
    "region_in": ["analysis", "region", "prob"],
    "selected_analysis": ["analysis"],
    "concept_of": ["analysis", "concept"],
    "analysis_study": ["analysis", "study"],
    "region_network": ["region", "network"],
    "region_label": ["region", "name"],
    "concept_label": ["concept", "name"],
    "concept_isa": ["child", "parent"],
    "concept_partof": ["child", "parent"],
    "study_mesh": ["study", "descriptor"],
    "mesh_parent": ["child", "parent"],
    "mesh_label": ["descriptor", "name"],
}
MUTATORS = ("set_prob", "add_provenance", "remove_provenance", "repair_key",
            "set_infinity", "create_provenance_mapping", "set_table_info")
KIND = {"region": "bigint", "prob": "double precision"}


def copy_table(conn, name, df):
    cols = [f"{c} {KIND.get(c, 'text')}" for c in df.columns]
    conn.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
    with conn.cursor().copy(f"COPY {name} FROM STDIN") as cp:
        for row in df.itertuples(index=False, name=None):
            cp.write_row(row)


def build(tables, template):
    server = provsql_server.Server()
    try:
        with server.connect() as conn:
            for name, cols in TABLES.items():
                df = pd.read_parquet(tables / f"{name}.parquet")[cols]
                t = time.time()
                copy_table(conn, name, df)
                if name == "region_in":
                    conn.execute("SELECT add_provenance('region_in')")
                    conn.execute("DO $$BEGIN PERFORM set_prob(provenance(), prob) "
                                 "FROM region_in; END$$")
                elif name == "selected_analysis":
                    conn.execute("SELECT repair_key('selected_analysis', '')")
                conn.execute(f"ANALYZE {name}")
                print(name, len(df), round(time.time() - t, 1), flush=True)
            for name, cols in (("region_in", "analysis"), ("concept_of", "concept"),
                               ("concept_of", "analysis"), ("selected_analysis", "analysis"),
                               ("region_label", "name"), ("concept_label", "name")):
                conn.execute(f"CREATE INDEX ON {name} ({cols})")
            conn.execute("CREATE ROLE agent LOGIN")
            conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent")
            conn.execute("GRANT USAGE ON SCHEMA provsql TO agent")
            conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA provsql TO agent")
            for f in [r[0] for r in conn.execute(
                    "SELECT p.oid::regprocedure::text FROM pg_proc p JOIN pg_namespace n "
                    "ON n.oid = p.pronamespace WHERE n.nspname = 'provsql' AND "
                    "p.proname = ANY(%s)", (list(MUTATORS),)).fetchall()]:
                conn.execute(f"REVOKE EXECUTE ON FUNCTION {f} FROM PUBLIC")
            conn.execute("ALTER ROLE agent SET default_transaction_read_only = on")
            conn.execute("ALTER ROLE agent SET statement_timeout = '300s'")
            conn.execute("ALTER ROLE agent SET provsql.rv_mc_samples = 0")
        server.proc.send_signal(2)
        server.proc.wait()
        if Path(template).exists():
            shutil.rmtree(template)
        shutil.copytree(server.data, template, symlinks=True)
    finally:
        server.stop()


SHIM = """
CREATE SCHEMA n2_shim;
CREATE FUNCTION n2_shim.probability_evaluate(token uuid, method text DEFAULT NULL,
                                             arguments text DEFAULT NULL)
RETURNS double precision LANGUAGE plpgsql AS $f$
BEGIN
  IF method IS NULL THEN
    -- ProvSQL 1.14.0's default (d4 compilation) is wrong on the repair_key block
    -- of selected_analysis (results/n2/provsql_repair_key_repro.txt): use the
    -- tree decomposition, which is exact there; fall back to the default if it fails.
    BEGIN
      RETURN provsql.probability_evaluate(token, 'tree-decomposition', NULL);
    EXCEPTION WHEN OTHERS THEN
      RETURN provsql.probability_evaluate(token, NULL, NULL);
    END;
  END IF;
  RETURN provsql.probability_evaluate(token, method, arguments);
END $f$;
GRANT USAGE ON SCHEMA n2_shim TO agent;
GRANT EXECUTE ON FUNCTION n2_shim.probability_evaluate(uuid, text, text) TO agent;
ALTER ROLE agent SET search_path = n2_shim, "$user", public, provsql;
"""


def add_shim(template):
    """Amendment note: the template gets the shim of SHIM (the agent's prompt is unchanged);
    written to a new directory, then moved over *template*."""
    template = Path(template)
    new = template.with_name(template.name + "_shim")
    server = provsql_server.Server.from_data(template)
    try:
        with server.connect() as conn:
            conn.execute(SHIM)
        server.proc.send_signal(2)
        server.proc.wait()
        if new.exists():
            shutil.rmtree(new)
        shutil.copytree(server.data, new, symlinks=True)
    finally:
        server.stop()
    shutil.rmtree(template)
    new.rename(template)


SUPPORT = """SELECT probability_evaluate(n | d) FROM
 (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 FROM region_in
     JOIN selected_analysis USING (analysis) JOIN concept_of USING (analysis)
     WHERE concept = '{c}' AND region = {r}) x) AS n,
  (SELECT provenance() FROM (SELECT DISTINCT 1 FROM selected_analysis
     JOIN concept_of USING (analysis) WHERE concept = '{c}') y) AS d) e"""


def timing(tables, template, out):
    import psycopg
    ri = pd.read_parquet(tables / "region_in.parquet")
    co = pd.read_parquet(tables / "concept_of.parquet")
    n = co.groupby("concept").analysis.nunique().sort_values()
    k = co.merge(ri, on="analysis").groupby(["concept", "region"]).prob.sum()
    pick = {"smallest": n.index[0], "median": n.index[len(n) // 2], "largest": n.index[-1]}
    res = {"concept_sizes": {k_: int(n[v]) for k_, v in pick.items()}, "queries": []}
    server = provsql_server.Server.from_data(Path(template))
    try:
        with psycopg.connect(server.conninfo.replace("user=postgres", "user=agent"),
                             autocommit=True) as conn:     # as the agent: the shim applies
            for label, c in pick.items():
                rs = k[c].sort_values()
                r = int(rs.index[len(rs) // 2])             # a region with median expected count
                gold = float(rs.iloc[len(rs) // 2] / n[c])
                t = time.time()
                try:
                    v = conn.execute(SUPPORT.format(c=c, r=r)).fetchone()[0]
                    err = None
                except Exception as e:  # noqa: BLE001
                    v, err = None, str(e)[:200]
                    conn.rollback()
                res["queries"].append({"size": label, "concept": c, "region": r,
                                       "provsql": v, "closed_form": gold, "error": err,
                                       "seconds": round(time.time() - t, 1),
                                       "abs_diff": None if v is None else abs(v - gold)})
                print(res["queries"][-1], flush=True)
    finally:
        server.stop()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "shim", "time"])
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("provsql_n2_time.json"))
    a = ap.parse_args()
    if a.what == "build":
        build(a.tables, a.template)
    elif a.what == "shim":
        add_shim(a.template)
    else:
        timing(a.tables, a.template, a.out)
