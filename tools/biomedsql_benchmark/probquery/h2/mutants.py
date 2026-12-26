"""The planted errors as events: for each template, one-clause changes of the question, each with its enumerated value.

``mutants(db, template, params)`` returns {name: units}. A name says what the wrong program asks instead. An edited
program is kept only if it equals the value of its event on every database (``build.py``), so the kind of the error is
established by running it.
"""
from gold import (E, Unit as U, all_, any_, any_rows, at_least_two, causal, evidence, not_, reliable_evidence, row,
                  target_datasets, targets)
from hard_algebra import at_least


def reliable_in(db, g, dis, organ):
    return any_(*[all_(row(("E", d, g, dis)), row(("R", d))) for d in db.E_by[(g, dis)] if db.organ[d] == organ])


def rows(db, table, g):
    """Every row of gene g, for any disease."""
    index = {"E": db.E_by, "C": db.C_by}[table]
    return any_rows([(table, k, g, dis) for (gene, dis), ks in sorted(index.items()) if gene == g for k in ks])


def success(db, x, heads):
    return any_rows([("I", x, m) for m in heads if ("I", x, m) in db.prob])


def mutants(db, t, p):
    x, gg, dis, g0, g1, g2, m = (p.get(k) for k in ("x", "g", "dis", "g0", "g1", "g2", "m"))
    D = p.get("D")
    T = lambda x, f: targets(db, x, f)
    ev = lambda q, o=None: evidence(db, q, dis, o)
    rel = lambda q: reliable_evidence(db, q, dis)
    ca = lambda q: causal(db, q, dis)
    if t == "P2a":
        return {"organ dropped": [U(ev(gg))], "disease dropped": [U(any_rows(
            [("E", d, gg, k) for (g, k), ds in sorted(db.E_by.items()) if g == gg for d in ds if db.organ[d] == "brain"]))]}
    if t == "P2c":
        return {"disease dropped": [U(rows(db, "C", gg))]}
    if t == "P3a":
        return {"disease dropped": [U(T(x, lambda q: rows(db, "E", q)))]}
    if t == "P3b":
        return {"disease dropped": [U(T(x, lambda q: rows(db, "C", q)))]}
    if t == "P3c":
        return {"reliability dropped": [U(ev(gg))]}
    if t == "P4a":
        return {"second condition dropped": [U(T(x, ev))], "shared gene broken": [U(all_(T(x, ev), T(x, ca)))]}
    if t == "P4b":
        return {"reliability dropped": [U(T(x, ev))]}
    if t == "P4c":
        both = sorted(set(db.E_by[(g1, dis)]) & set(db.E_by[(g2, dis)]))
        return {"reliability dropped": [U(any_(*[all_(row(("E", d, g1, dis)), row(("E", d, g2, dis))) for d in both]))]}
    if t == "P4d":
        a, b = (lambda q: ev(q, "brain")), (lambda q: ev(q, "blood"))
        return {"second condition dropped": [U(T(x, a))], "shared gene broken": [U(all_(T(x, a), T(x, b)))]}
    if t == "P4e":
        a, b = (lambda q: evidence(db, q, "PD")), (lambda q: evidence(db, q, "AD"))
        return {"second condition dropped": [U(T(x, a))], "shared gene broken": [U(all_(T(x, a), T(x, b)))]}
    if t == "P5a":
        return {"alternative dropped": [U(rel(gg))], "or read as and": [U(all_(ev(gg, "brain"), rel(gg)))]}
    if t == "P5b":
        return {"alternative dropped": [U(rel(g1))], "or read as and": [U(all_(rel(g1), rel(g2)))]}
    if t == "P5c":
        return {"alternative dropped": [U(T(x, rel))], "organ dropped": [U(T(x, ev))]}
    if t == "P5d":
        two = at_least_two(*[row(k) for k in E(db, gg, dis)])
        return {"alternative dropped": [U(two)], "distinctness dropped": [U(ev(gg))]}
    if t == "P6a":
        return {"condition dropped": [U(T(x, rel))], "organ dropped": [U(T(x, rel), given=ev(g0))]}
    if t == "P6b":
        return {"negated clause dropped": [U(T(x, ev))], "negation lost": [U(all_(T(x, ev), T(x, ca)))]}
    if t == "P6c":
        return {"condition dropped": [U(rel(gg))],
                "joint for conditional": [U(all_(rel(gg), ev(gg, "brain")))]}
    if t == "P6d":
        a, b = T(x, lambda q: evidence(db, q, "PD")), T(x, lambda q: evidence(db, q, "AD"))
        return {"negated clause dropped": [U(a)], "negation lost": [U(all_(a, b))]}
    if t == "P7a":
        return {"approval dropped": [U(T(d, ev)) for d in sorted(set(db.drugs_of[m]))]}
    if t == "P7b":
        return {"reliability dropped": [U(ev(q)) for q in sorted(set(db.T[x]))]}
    if t == "P7c":
        return {"reliability dropped": [U(any_rows([("E", d, q, dis) for q in db.T[x] if ("E", d, q, dis) in db.prob]))
                                        for d in target_datasets(db, x, dis)]}
    r = lambda g: reliable_evidence(db, g, D)
    e = lambda g: evidence(db, g, D)
    if t == "H1":
        gs = [p[k] for k in ("g1", "g2", "g3")]
        return {"second condition dropped": [U(all_(r(gs[0]), r(gs[1])))], "reliability dropped": [U(all_(*map(e, gs)))]}
    if t == "H2":
        gs = [p[k] for k in ("g1", "g2", "g3", "g4")]
        return {"count off by one": [U(at_least(3, *map(r, gs)))], "reliability dropped": [U(at_least(2, *map(e, gs)))]}
    if t == "H3":
        a, b = T(x, r), T(p["y"], r)
        return {"and read as or": [U(any_(a, b))], "reliability dropped": [U(all_(T(x, e), T(p["y"], e)))]}
    if t == "H6":
        H = p["H"]
        return {"children only": [U(success(db, x, sorted({H, *db.children.get(H, [])})))],
                "heading only": [U(success(db, x, [H]))]}
    if t == "H7":
        a, b = success(db, x, db.subtree(p["A"])), success(db, x, db.subtree(p["B"]))
        return {"and read as or": [U(any_(a, b))], "second condition dropped": [U(a)]}
    if t == "H8":
        a, b = success(db, x, db.subtree(p["H"])), success(db, x, db.subtree(p["C"]))
        return {"negated clause dropped": [U(a)], "negation lost": [U(all_(a, b))]}
    if t == "H12":
        rs = [r(p[k]) for k in ("g1", "g2", "g3")]
        return {"condition dropped": [U(all_(*rs))], "condition on all replaced by one": [U(all_(*rs), given=rs[0])]}
    two = lambda es: at_least(2, *es)
    if t == "H13":
        g = p["g"]
        each = [all_(row(("E", d, g, D)), row(("R", d))) for d in db.E_by[(g, D)]]
        return {"condition dropped": [U(two(each))],
                "reliability dropped": [U(two([row(("E", d, g, D)) for d in db.E_by[(g, D)]]), given=e(g))]}
    if t == "H14":
        s = lambda h: [row(("I", x, k)) for k in db.subtree(h) if ("I", x, k) in db.prob]
        return {"condition dropped": [U(two(s(p["C"])))],
                "condition on the narrower event": [U(two(s(p["C"])), given=any_(*s(p["C"])))]}
    return {}
