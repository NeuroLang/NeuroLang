"""Build check, not part of any arm (Amendment 16): a hand-written ProvSQL
query per MeSH template on the template database of the condition
(``PQ_MESH`` and ``PQ_PROVSQL_TEMPLATE`` as for the arm), against gold_mesh.json.

    PQ_MESH=C python check_provsql_mesh.py

C reads ``mesh_ancestor``; E walks ``mesh_parent`` with WITH RECURSIVE, UNION
(set semantics, so a heading reached by several paths is one row). These queries
are never shown to an agent.
"""

import json
import time

from arms import MESH
from provsql_agent import Database

UP_C = "mesh_ancestor"
UP_E = ("(WITH RECURSIVE up(d, a) AS (SELECT child, child FROM mesh_parent "
        "UNION SELECT parent, parent FROM mesh_parent UNION SELECT u.d, "
        "p.parent FROM up u JOIN mesh_parent p ON p.child = u.a) "
        "SELECT d AS descendant, a AS ancestor FROM up)")
UP = UP_E if MESH == "E" else UP_C


def under(drug, X, alias="a"):
    return (f"indication_success i JOIN {UP} {alias} ON "
            f"i.mesh_heading = {alias}.descendant WHERE i.drug = {drug} AND "
            f"{alias}.ancestor = {X}")


def lit(s):
    return "'" + s.replace("'", "''") + "'"


def query(q):
    t, p = q["template"], q["params"]
    if t == "M1":
        return (f"SELECT probability_evaluate(provenance()) FROM (SELECT "
                f"DISTINCT 1 FROM {under(lit(p['x']), lit(p['X']))}) t")
    if t == "M2":
        return (
            "SELECT probability_evaluate(provenance()) FROM (SELECT DISTINCT 1 "
            f"FROM (SELECT 1 FROM drug_approved da JOIN indication_success i "
            f"ON i.drug = da.drug JOIN {UP} a ON i.mesh_heading = a.descendant "
            f"JOIN drug_target dt ON dt.drug = i.drug WHERE dt.gene = "
            f"{lit(p['G'])} AND a.ancestor = {lit(p['X'])}) d, "
            f"(SELECT 1 FROM test_evidence te JOIN dataset_reliable r ON "
            f"r.dataset = te.dataset WHERE te.gene = {lit(p['G'])} AND "
            f"te.disease = 'AD') e) t")
    if t == "M3":
        return ("SELECT expected(COUNT(*)) FROM (SELECT DISTINCT i.drug FROM "
                f"indication_success i JOIN {UP} a ON i.mesh_heading = "
                f"a.descendant WHERE a.ancestor = {lit(p['X'])}) d")
    x = lit(p["x"])
    return (
        "SELECT probability_evaluate(a | b) FROM (SELECT "
        f"(SELECT provenance() FROM (SELECT DISTINCT 1 FROM "
        f"{under(x, lit(p['X']), 'a1')}) x1) AS a, "
        f"(SELECT provenance() FROM (SELECT DISTINCT 1 FROM "
        f"{under(x, lit(p['Y']), 'a2')}) y1) AS b) e")


def main():
    db = Database()
    Q = json.load(open("questions_mesh.json"))
    G = json.load(open("gold_mesh.json"))
    bad = 0
    for q in Q:
        t = time.time()
        try:
            v = float(db.con.execute(query(q), prepare=False).fetchone()[0])
            g = G[q["id"]]["gold"]
            tol = 0.01 * abs(g) if q["template"] == "M3" else 1e-3
            ok = abs(v - g) <= tol
            msg = f"{v:.9f}"
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {str(e)[:160]}"
        bad += not ok
        print(f"{q['id']}: {'ok' if ok else 'MISMATCH'} {msg} gold "
              f"{G[q['id']]['gold']:.9f} {time.time() - t:.1f}s", flush=True)
    print(f"{bad} mismatches or errors")


if __name__ == "__main__":
    main()
