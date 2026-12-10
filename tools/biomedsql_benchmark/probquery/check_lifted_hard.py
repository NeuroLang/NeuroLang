"""Capability check, not part of any arm (Amendment 18): a hand-written Datalog
query per hard template H1-H20 on the S2 engine (lifted solvers only), against
gold_hard.json, with the MeSH hierarchy as in condition E (derived from the
``rdfs:subClassOf`` and ``rdfs:label`` facts of the ontology).

    uv run --no-sync python check_lifted_hard.py [H1 H2 ...]

A refusal is a result, not a bug to repair: it is printed and counted. The
templates H16, H17 and H18 compare two counts (strictly more); no conjunctive
query states that, so they have no reference program (``no program``). These
queries are never shown to an agent.
"""

import json
import sys
import time

from engine import build

CLOSURE_E = (
    "up(c, a) :- rdfs:subClassOf(c, a)\n"
    "up(c, a) :- rdfs:subClassOf(c, b), up(b, a)\n"
    "mesh_ancestor(l1, l2) :- up(c1, c2), rdfs:label(c1, l1), "
    "rdfs:label(c2, l2)\n"
    "mesh_ancestor(l1, l2) :- rdfs:label(c, l1), rdfs:label(c, l2)\n"
)
EV = "te(d, g) :- test_evidence(d, g, '{D}') & dataset_reliable(d)\n"


def chosen(names, genes):
    return "".join(f"chosen('{g}')\n" for g in genes)


def at_least_k(k, genes, D):
    """At least k of the genes: k chosen genes, pairwise different."""
    vs = [f"a{i}" for i in range(k)]
    body = " & ".join(f"chosen({v}) & ev({v})" for v in vs)
    ne = " & ".join(f"({v} != {w})" for i, v in enumerate(vs) for w in vs[i + 1:])
    return (EV.replace("te(d, g)", "ev(g)").format(D=D) + chosen(None, genes)
            + f"ans(PROB) :- {body} & {ne}")


def genes(p):
    return [p[k] for k in sorted(p) if k.startswith("g") and k[1:].isdigit()]


def h1(p):
    gs = genes(p)
    e = EV.replace("te(d, g)", "ev(g)").format(**p)
    return e + f"ans(PROB) :- " + " & ".join(f"ev('{g}')" for g in gs)


def h3(p):
    e = EV.replace("te(d, g)", "ev(g)").format(**p)
    return (e + f"a() :- drug_target('{p['x']}', g) & ev(g)\n"
            f"b() :- drug_target('{p['y']}', g) & ev(g)\n"
            "ans(PROB) :- a() & b()")


def h9(p):
    return (f"bl() :- test_evidence(d, '{p['g']}', '{p['D']}') & "
            "dataset_organ(d, 'blood')\n"
            f"ans(PROB) :- test_evidence(d1, '{p['g']}', '{p['D']}') & "
            "dataset_organ(d1, 'brain') & "
            f"test_evidence(d2, '{p['g']}', '{p['D']}') & "
            "dataset_organ(d2, 'brain') & (d1 != d2) & ~bl()")


def organ_ev(p, organ, name):
    return (f"{name}(g) :- test_evidence(d, g, '{p['D']}') & "
            f"dataset_reliable(d) & dataset_organ(d, '{organ}')\n")


def h10(p):
    return (organ_ev(p, "brain", "eb") + organ_ev(p, "blood", "el")
            + f"bl() :- el('{p['g']}')\nbl() :- el('{p['h']}')\n"
            f"ans(PROB) :- eb('{p['g']}') & eb('{p['h']}') & ~bl()")


def h11(p):
    return (organ_ev(p, "blood", "el")
            + f"chosen('{p['g']}')\nchosen('{p['h']}')\n"
            f"two(g) :- test_evidence(d1, g, '{p['D']}') & dataset_reliable(d1)"
            f" & test_evidence(d2, g, '{p['D']}') & dataset_reliable(d2) & "
            "(d1 != d2)\n"
            "ans(PROB) :- chosen(g) & two(g) & ~el(g)")


def conditional(num, den):
    return f"ans(PROB) :- ({num}) // ({den})"


def h12(p):
    gs = genes(p)
    e = EV.replace("te(d, g)", "ev(g)").format(**p)
    return (e + chosen(None, gs) + "any() :- chosen(g) & ev(g)\n"
            + conditional(" & ".join(f"ev('{g}')" for g in gs), "any()"))


def h13(p):
    return conditional(
        f"test_evidence(d1, '{p['g']}', '{p['D']}') & dataset_reliable(d1) & "
        f"test_evidence(d2, '{p['g']}', '{p['D']}') & dataset_reliable(d2) & "
        "(d1 != d2)",
        f"test_evidence(d3, '{p['g']}', '{p['D']}') & dataset_reliable(d3)")


def h14(p):
    return conditional(
        f"indication_success('{p['x']}', m1) & mesh_ancestor(m1, '{p['C']}') &"
        f" indication_success('{p['x']}', m2) & mesh_ancestor(m2, '{p['C']}')"
        " & (m1 != m2)",
        f"indication_success('{p['x']}', m3) & mesh_ancestor(m3, '{p['H']}')")


def h15(p):
    return conditional(
        f"test_evidence(d1, '{p['g']}', '{p['D1']}') & dataset_reliable(d1)",
        f"test_evidence(d2, '{p['g']}', '{p['D2']}') & dataset_reliable(d2)")


def h19(p):
    gs = genes(p)
    return (EV.replace("te(d, g)", "ev(g)").format(**p) + chosen(None, gs)
            + f"cs(g) :- snp_causal(s, g, '{p['D']}')\n"
            "ans(PROB) :- chosen(g) & cs(g) & ev(g)")


REFERENCE = {
    "H1": h1,
    "H2": lambda p: at_least_k(2, genes(p), p["D"]),
    "H3": h3,
    "H4": lambda p: ("ans(PROB) :- " + " & ".join(
        f"snp_causal(s{i}, '{p['g']}', '{p['D']}')" for i in range(3)
    ) + " & (s0 != s1) & (s0 != s2) & (s1 != s2)"),
    "H5": lambda p: at_least_k(3, genes(p), p["D"]),
    "H6": lambda p: (f"ans(PROB) :- indication_success('{p['x']}', m) & "
                     f"mesh_ancestor(m, '{p['H']}')"),
    "H7": lambda p: (
        f"a() :- indication_success('{p['x']}', m) & mesh_ancestor(m, "
        f"'{p['A']}')\nb() :- indication_success('{p['x']}', m) & "
        f"mesh_ancestor(m, '{p['B']}')\nans(PROB) :- a() & b()"),
    "H8": lambda p: (
        f"b() :- indication_success('{p['x']}', m) & mesh_ancestor(m, "
        f"'{p['C']}')\nans(PROB) :- indication_success('{p['x']}', m) & "
        f"mesh_ancestor(m, '{p['H']}') & ~b()"),
    "H9": h9, "H10": h10, "H11": h11, "H12": h12, "H13": h13, "H14": h14,
    "H15": h15,
    "H19": h19,
    "H20": lambda p: (f"ans(PROB) :- test_evidence(d, '{p['g']}', '{p['D']}') "
                      f"& test_evidence(d, '{p['h']}', '{p['D']}') & "
                      "dataset_reliable(d)"),
}
MESH = ("H6", "H7", "H8", "H14")


def main(only=()):
    nl = build(with_biomedsql=False, mesh="E")
    qs = json.load(open("questions_hard.json"))
    gd = json.load(open("gold_hard.json"))
    stats = {}
    for q in qs:
        t = q["template"]
        if only and t not in only:
            continue
        s = stats.setdefault(t, {"ok": 0, "wrong": 0, "refused": 0, "n": 0})
        s["n"] += 1
        if t not in REFERENCE:
            print(f"{q['id']}: no program")
            continue
        program = (CLOSURE_E if t in MESH else "") + REFERENCE[t](q["params"])
        t0 = time.time()
        try:
            with nl.scope:
                rows = [tuple(r) for r in nl.execute_datalog_program(program)]
            v = float(rows[0][-1]) if rows else 0.0
            ok = abs(v - gd[q["id"]]["gold"]) <= 1e-9 * max(1, v)
            s["ok" if ok else "wrong"] += 1
            msg = f"{'ok' if ok else 'MISMATCH'} {v:.9f} gold {gd[q['id']]['gold']:.9f}"
        except Exception as e:  # noqa: BLE001
            s["refused"] += 1
            msg = f"REFUSED {type(e).__name__}: {str(e)[:100]}"
        print(f"{q['id']}: {msg} {time.time() - t0:.1f}s", flush=True)
    print("SUMMARY (template: ok / wrong / refused / questions)")
    for t, s in stats.items():
        print(f"{t}: {s['ok']} / {s['wrong']} / {s['refused']} / {s['n']}")


if __name__ == "__main__":
    main(sys.argv[1:])
