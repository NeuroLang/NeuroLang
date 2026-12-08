"""Capability check, not part of any arm (Amendment 18): a hand-written ProvSQL
query per hard template H1-H20 on the template database of condition E
(``PQ_MESH=E``, ``PQ_PROVSQL_TEMPLATE``), against gold_hard.json.

    PQ_MESH=E python check_provsql_hard.py [H1 H2 ...]

The MeSH hierarchy is walked with WITH RECURSIVE over ``mesh_parent`` (UNION:
a heading reached by several paths is one row). A conjunction of events is a
cross join of subselects, a disjunction an outer DISTINCT, "at least k" a
self-join ordered on the counted key, a negation an EXCEPT. A conditional
P(A | B) uses the ``a | b`` form of ``check_provsql_mesh.py``. A refusal or an
error is printed and counted, not repaired. H16, H17 and H18 compare two
counts (strictly more): no program was written (``no program``). These queries
are never shown to an agent.
"""

import json
import sys
import time

from provsql_agent import Database

UP = ("(WITH RECURSIVE up(d, a) AS (SELECT child, child FROM mesh_parent "
      "UNION SELECT parent, parent FROM mesh_parent UNION SELECT u.d, "
      "p.parent FROM up u JOIN mesh_parent p ON p.child = u.a) "
      "SELECT d AS descendant, a AS ancestor FROM up)")


def lit(s):
    return "'" + s.replace("'", "''") + "'"


def inlist(names):
    return "(" + ", ".join(lit(n) for n in names) + ")"


def genes(p):
    return [p[k] for k in sorted(p) if k.startswith("g") and k[1:].isdigit()]


def ev(gene_in, D, organ=None, reliable=True, cols="te.gene, te.dataset"):
    """Rows (gene, dataset) with evidence for D, in reliable datasets."""
    return (f"SELECT {cols} FROM test_evidence te "
            + ("JOIN dataset_reliable r ON r.dataset = te.dataset " if reliable else "")
            + ("JOIN dataset_organ o ON o.dataset = te.dataset " if organ else "")
            + f"WHERE te.gene IN {gene_in} AND te.disease = {lit(D)}"
            + (f" AND o.organ = {lit(organ)}" if organ else ""))


def prob(inner):
    return f"SELECT probability_evaluate(provenance()) FROM ({inner}) t"


def exists(body):
    return f"SELECT DISTINCT 1 FROM {body}"


def evg(g, D, **kw):
    return f"({ev(inlist([g]), D, **kw)}) e_{abs(hash(g)) % 10**6}"


def at_least(k, key, rows):
    """At least k distinct *key* values among *rows* (a subselect on key)."""
    xs = [f"x{i}" for i in range(k)]
    frm = ", ".join(f"({rows}) {x}" for x in xs)
    cond = " AND ".join(f"{a}.k < {b}.k" for a, b in zip(xs, xs[1:]))
    return exists(f"{frm} WHERE {cond}" if cond else frm)


def under(x, H, alias):
    return (f"indication_success i{alias} JOIN {UP} {alias} ON "
            f"i{alias}.mesh_heading = {alias}.descendant WHERE "
            f"i{alias}.drug = {lit(x)} AND {alias}.ancestor = {lit(H)}")


def cond(a, b):
    return (f"SELECT probability_evaluate(a | b) FROM (SELECT (SELECT "
            f"provenance() FROM ({a}) x1) AS a, (SELECT provenance() FROM "
            f"({b}) y1) AS b) e")


def query(q):
    t, p = q["template"], q["params"]
    D = p.get("D")
    if t in ("H1", "H12"):
        gs = genes(p)
        all_ = exists(", ".join(f"({ev(inlist([g]), D, cols='1')}) a{i}"
                                for i, g in enumerate(gs)))
        if t == "H1":
            return prob(all_)
        return cond(all_, exists(f"({ev(inlist(gs), D, cols='1')}) b"))
    if t in ("H2", "H5"):
        k = 2 if t == "H2" else 3
        return prob(at_least(k, "gene", ev(inlist(genes(p)), D,
                                           cols="te.gene AS k")))
    if t == "H3":
        both = lambda x: (f"(SELECT 1 FROM drug_target dt JOIN test_evidence "
                          f"te ON te.gene = dt.gene JOIN dataset_reliable r "
                          f"ON r.dataset = te.dataset WHERE dt.drug = "
                          f"{lit(x)} AND te.disease = {lit(D)})")
        return prob(exists(f"{both(p['x'])} a, {both(p['y'])} b"))
    if t == "H4":
        return prob(at_least(3, "snp", (
            f"SELECT snp AS k FROM snp_causal WHERE gene = {lit(p['g'])} "
            f"AND disease = {lit(D)}")))
    if t == "H6":
        return prob(exists(under(p["x"], p["H"], "a")))
    if t == "H7":
        return prob(exists(
            f"(SELECT 1 FROM {under(p['x'], p['A'], 'a')}) u, "
            f"(SELECT 1 FROM {under(p['x'], p['B'], 'b')}) v"))
    if t == "H8":
        return prob(
            exists(under(p["x"], p["H"], "a")) + " EXCEPT "
            + exists(under(p["x"], p["C"], "b")))
    if t == "H9":
        two = at_least(2, "dataset", ev(inlist([p["g"]]), D, "brain", False,
                                        "te.dataset AS k"))
        return prob(two + " EXCEPT " + exists(
            f"({ev(inlist([p['g']]), D, 'blood', False, '1')}) b"))
    if t == "H10":
        both = exists(f"({ev(inlist([p['g']]), D, 'brain', cols='1')}) a, "
                      f"({ev(inlist([p['h']]), D, 'brain', cols='1')}) b")
        return prob(both + " EXCEPT " + exists(
            f"({ev(inlist([p['g'], p['h']]), D, 'blood', cols='1')}) c"))
    if t == "H11":
        gs = inlist([p["g"], p["h"]])
        rows = ev(gs, D, cols="te.gene AS k, te.dataset AS d")
        two = (f"SELECT DISTINCT a.k FROM ({rows}) a, ({rows}) b "
               "WHERE a.k = b.k AND a.d < b.d")
        blood = ev(gs, D, "blood", cols="te.gene")
        no_blood = (two + " EXCEPT SELECT DISTINCT te.gene FROM ("
                    + blood + ") te")
        return prob(exists(f"({no_blood}) z"))
    if t == "H13":
        g = inlist([p["g"]])
        return cond(at_least(2, "dataset", ev(g, D, cols="te.dataset AS k")),
                    exists(f"({ev(g, D, cols='1')}) b"))
    if t == "H14":
        two = (f"SELECT DISTINCT 1 FROM (SELECT ia1.mesh_heading AS k FROM "
               f"{under(p['x'], p['C'], 'a1')}) m1, (SELECT ia2.mesh_heading "
               f"AS k FROM {under(p['x'], p['C'], 'a2')}) m2 WHERE m1.k < m2.k")
        return cond(two, exists(under(p["x"], p["H"], "b")))
    if t == "H15":
        g = inlist([p["g"]])
        return cond(exists(f"({ev(g, p['D1'], cols='1')}) a"),
                    exists(f"({ev(g, p['D2'], cols='1')}) b"))
    if t == "H19":
        gs = inlist(genes(p))
        return prob(exists(
            f"(SELECT gene FROM snp_causal WHERE gene IN {gs} AND disease = "
            f"{lit(D)}) c JOIN ({ev(gs, D, cols='te.gene')}) e ON "
            "c.gene = e.gene"))
    if t == "H20":
        return prob(exists(
            "test_evidence a JOIN test_evidence b ON a.dataset = b.dataset "
            "JOIN dataset_reliable r ON r.dataset = a.dataset WHERE "
            f"a.gene = {lit(p['g'])} AND b.gene = {lit(p['h'])} AND "
            f"a.disease = {lit(D)} AND b.disease = {lit(D)}"))
    return None


def main(only=()):
    db = Database()
    Q = json.load(open("questions_hard.json"))
    G = json.load(open("gold_hard.json"))
    stats = {}
    for q in Q:
        t = q["template"]
        if only and t not in only:
            continue
        s = stats.setdefault(t, {"ok": 0, "wrong": 0, "error": 0, "n": 0})
        s["n"] += 1
        sql = query(q)
        if sql is None:
            print(f"{q['id']}: no program")
            continue
        t0 = time.time()
        g = G[q["id"]]["gold"]
        try:
            v = float(db.con.execute(sql, prepare=False).fetchone()[0])
            ok = abs(v - g) <= 1e-3
            s["ok" if ok else "wrong"] += 1
            msg = f"{'ok' if ok else 'MISMATCH'} {v:.9f}"
        except Exception as e:  # noqa: BLE001
            s["error"] += 1
            try:
                db.con.rollback()
            except Exception:  # noqa: BLE001
                pass
            msg = f"ERROR {type(e).__name__}: {str(e)[:140]}"
        print(f"{q['id']}: {msg} gold {g:.9f} {time.time() - t0:.1f}s", flush=True)
    print("SUMMARY (template: ok / wrong / error / questions)")
    for t, s in stats.items():
        print(f"{t}: {s['ok']} / {s['wrong']} / {s['error']} / {s['n']}")


if __name__ == "__main__":
    main(sys.argv[1:])
