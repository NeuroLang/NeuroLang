"""Instances and exact gold of the hard templates H1-H20, Amendment 18.

    PYTHONPATH=. uv run --no-sync --with dd --with networkx python draw_hard.py

Same rules as ``questions.py``: per template, the candidates of
``questions_hard.candidates`` are visited in the order of one random
permutation (``default_rng(5)``, templates in the order of ``TEXT``), and an
instance is kept when its whole lineage holds 2 to 80 uncertain rows and its
answer lies in [0.02, 0.98], until 6 scored and 6 dev are kept (the first 6
scored, the last 6 dev), each answer more than 0.002 from the others of its template. Instances already in ``questions.json``,
``questions_fresh.json`` or ``questions_mesh.json`` (whatever their template: a parameter dict equal to
one of theirs) are removed from every pool.

The exact answer is ``hard_algebra.exact_bdd`` (a BDD of the event from the
``dd`` package, summed by Shannon expansion; no NeuroLang, pySDD or ProvSQL).
Checks written to ``results/amend18_gold_checks.txt``:

* on every kept instance whose lineage has at most 20 rows, the BDD value and
  the enumeration of ``hard_algebra.exact_enum`` agree to 1e-9 (and
  ``gold.exact`` when the template uses no ``at_least``);
* on every kept instance, 10^7 sampled worlds (seed 5) give an estimate within
  3 standard errors of the exact value.

Writes ``questions_hard.json`` and ``gold_hard.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np

import gold
import gold_hard
import questions_hard
from hard_algebra import exact_bdd, exact_enum, lineage_of, monte_carlo

HERE = Path(__file__).resolve().parent
SEED = 5
SCORED, DEV = 6, 6
GAP = 2e-3        # golds of one template differ by more than the scoring tolerance
ROWS = (2, 80)
RANGE = (0.02, 0.98)
EARLIER = ("questions.json", "questions_fresh.json", "questions_mesh.json")


def uses(event, kind):
    if event[0] == "row":
        return False
    if event[0] == kind:
        return True
    if event[0] == "not":
        return uses(event[1], kind)
    return any(uses(e, kind) for e in event[1])


def units_of(db, template, params):
    return gold_hard.TEMPLATES[template](db, **params)


def value(db, units):
    return sum(exact_bdd(u, db.prob) for u in units)


def rows_of(units):
    whole = set()
    for u in units:
        whole |= set(lineage_of(u))
    return whole


def acceptable(db, template, params, golds=()):
    """The gold of the instance if it is acceptable, else None: 2 to 80 rows,
    an answer in RANGE, and further than GAP from the golds already kept (a
    constant would else be right for two instances)."""
    units = units_of(db, template, params)
    if not ROWS[0] <= len(rows_of(units)) <= ROWS[1]:
        return None
    v = value(db, units)
    if not RANGE[0] <= v <= RANGE[1] or any(abs(v - g) <= GAP for g in golds):
        return None
    return v


def main(out_q="questions_hard.json", out_g="gold_hard.json"):
    db = gold_hard.HardDB()
    old = [q["params"] for f in EARLIER for q in json.load(open(HERE / f))]
    rng = np.random.default_rng(SEED)
    questions, golds, log = [], {}, []
    for template in questions_hard.TEXT:
        pool = [p for p in questions_hard.candidates(db, template)
                if p not in old]
        kept, kept_golds = [], []
        for i in rng.permutation(len(pool)):
            v = acceptable(db, template, pool[i], kept_golds)
            if v is not None:
                kept.append(pool[i])
                kept_golds.append(v)
                if len(kept) == SCORED + DEV:
                    break
        levers, sentence = questions_hard.LEVER[template]
        print(f"{template}: {len(pool)} candidates, kept {len(kept)}", flush=True)
        assert len(kept) == SCORED + DEV, template
        for n, params in enumerate(kept):
            qid = f"{template}-{n}"
            units = units_of(db, template, params)
            questions.append({
                "id": qid, "level": template, "template": template,
                "params": params, "levers": levers,
                "split": "scored" if n < SCORED else "dev",
                "engine_refused": False,
                "question": questions_hard.text(template, params),
            })
            golds[qid] = {
                "gold": value(db, units), "lineage": len(rows_of(units)),
                "max_unit_lineage": max(len(lineage_of(u)) for u in units),
            }
    mc_rng = np.random.default_rng(SEED)
    bad = 0
    for q in questions:
        units = units_of(db, q["template"], q["params"])
        g = golds[q["id"]]
        est = se2 = 0.0
        for u in units:
            e, s = monte_carlo(u, db.prob, mc_rng)
            est, se2 = est + e, se2 + s * s
        se = float(np.sqrt(se2))
        ok_mc = abs(est - g["gold"]) <= 3 * max(se, 1e-7)
        g["mc"] = {"estimate": est, "se": se, "ok": bool(ok_mc)}
        line = (f"{q['id']}: rows {g['lineage']} gold {g['gold']:.9f} "
                f"mc {est:.6f} se {se:.1e} {'ok' if ok_mc else 'FAIL'}")
        if g["lineage"] <= 20:
            enum = sum(exact_enum(u, db.prob) for u in units)
            agree = abs(enum - g["gold"]) <= 1e-9
            line += f" | enum {enum:.9f} {'agree' if agree else 'DISAGREE'}"
            bad += not agree
            if not any(uses(u.event, "at_least") or
                       (u.given is not None and uses(u.given, "at_least"))
                       for u in units):
                old_exact = sum(gold.exact(u, db) for u in units)
                agree2 = abs(old_exact - g["gold"]) <= 1e-9
                line += f" | gold.exact {'agree' if agree2 else 'DISAGREE'}"
                bad += not agree2
            g["enum_checked"] = True
        bad += not ok_mc
        log.append(line)
        print(line, flush=True)
    log.append(f"{len(questions)} questions; {bad} check failures")
    print(log[-1])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "amend18_gold_checks.txt").write_text("\n".join(log) + "\n")
    json.dump(questions, open(HERE / out_q, "w"), indent=1)
    json.dump(golds, open(HERE / out_g, "w"), indent=1)


def refresh_text(out_q="questions_hard.json"):
    """Re-render the ``question`` field from ``questions_hard.text``: the
    wording only (after a reader's report), instances and golds untouched."""
    qs = json.load(open(HERE / out_q))
    for q in qs:
        q["question"] = questions_hard.text(q["template"], q["params"])
    json.dump(qs, open(HERE / out_q, "w"), indent=1)
    print(f"{len(qs)} questions re-worded")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--text-only"]:
        refresh_text()
    else:
        main(*sys.argv[1:3])
