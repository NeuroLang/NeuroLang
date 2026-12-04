"""Build check, not part of any arm (Amendment 16): a hand-written Datalog query
per MeSH template on the S2 engine (lifted solvers only), against gold_mesh.json.

    uv run --no-sync python check_lifted_mesh.py {C|E}

C reads the closure relation ``mesh_ancestor``; E derives it from the
``rdfs:subClassOf`` and ``rdfs:label`` facts of the ontology file. These queries
are never shown to an agent.
"""

import json
import sys
import time

from arms import qfile  # noqa: F401  (same package layout as check_lifted)
from engine import build

SUM = "ans(s) :- AGGREGATE[](p(u, q) @ sum(q)) = s"
CLOSURE_E = (
    "up(c, a) :- rdfs:subClassOf(c, a)\n"
    "up(c, a) :- rdfs:subClassOf(c, b), up(b, a)\n"
    "mesh_ancestor(l1, l2) :- up(c1, c2), rdfs:label(c1, l1), "
    "rdfs:label(c2, l2)\n"
    "mesh_ancestor(l1, l2) :- rdfs:label(c, l1), rdfs:label(c, l2)\n"
)
REFERENCE = {
    "M1": "ans(PROB) :- indication_success('{x}', m) & mesh_ancestor(m, '{X}')",
    "M2": "ans(PROB) :- drug_approved(y) & indication_success(y, m) & "
          "mesh_ancestor(m, '{X}') & drug_target(y, '{G}') & "
          "test_evidence(d, '{G}', 'AD') & dataset_reliable(d)",
    "M3": "p(u, PROB) :- indication_success(u, m) & mesh_ancestor(m, '{X}')\n"
          + SUM,
    "M4": "ans(PROB) :- (indication_success('{x}', m) & "
          "mesh_ancestor(m, '{X}')) // (indication_success('{x}', m2) & "
          "mesh_ancestor(m2, '{Y}'))",
}


def main(cond, questions="questions_mesh.json", gold="gold_mesh.json"):
    nl = build(with_biomedsql=False, mesh=cond)
    qs = json.load(open(questions))
    gd = json.load(open(gold))
    bad = 0
    for q in qs:
        program = (CLOSURE_E if cond == "E" else "") + REFERENCE[
            q["template"]].format(**q["params"])
        t = time.time()
        try:
            with nl.scope:
                rows = [tuple(r) for r in nl.execute_datalog_program(program)]
            v = float(rows[0][-1]) if rows else 0.0
            ok = abs(v - gd[q["id"]]["gold"]) <= 1e-9 * max(1, v)
            msg = f"{v:.9f}"
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {str(e)[:120]}"
        bad += not ok
        print(f"{q['id']}: {'ok' if ok else 'MISMATCH'} {msg} gold "
              f"{gd[q['id']]['gold']:.9f} {time.time() - t:.1f}s", flush=True)
    print(f"{bad} mismatches or refusals")


if __name__ == "__main__":
    main(sys.argv[1])
