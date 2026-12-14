"""The readings of PROTOCOL.md, amendment 14 (arm S3, SQL on PostgreSQL +
ProvSQL, strict harness, on qwen-3.8-27b through ILAAS; fresh and original
sets; same-model comparators of amendments 11, 12 and 13).
Written before any scored run.

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 --with radon --with psutil python amend14.py [--dev]

Cells: ``results/qwen38-27b-ilaas-s3-<set>/S3.jsonl`` (set fresh or
original; a ``-rerun`` folder holds the questions rerun once after an
infrastructure failure, whose records replace the failed ones). ``--dev``:
the 44 dev questions of the fresh set (``<cell>/dev/``).

Same-model comparators (named in PROTOCOL.md, amendment 14): the a12 cells
of S1, S1E (both sets) and of Q0, QG (fresh); amendment 11's Q0 and QG
original (``-r``) cells; amendment 11's S4 cells (run B fresh and original,
run A original); amendment 13's S0 and S2-orig cells (original set), on the
questions they have when this runs. Amendment 11's S1 (both sets) and QG
fresh are loaded as replicates only.

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%; no
answer wrong; 95% percentile intervals of 10,000 draws of the templates, seed
5; a paired difference is the mean over the questions common to both cells).
Verifiable share: S3's ``declarative`` (classify_provsql.classify), S1 and
S1E's ``self-contained`` (classify_sql), Q0, QG and S2-orig's ``declarative``
(classify_queries); the checks differ (amendment 12, reading 3).
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

import amend8
import amend10
import amend11
import amend12
import amend13
import classify_provsql
from amend8 import RES, SET_NAME, load_cell, load_set, paired
from amend9 import pair_levels
from score import LEVELS, correct
from sql_agent import Database

T = "qwen38-27b-ilaas-"
HARD = {"P4", "P5", "P6", "P7"}
P567 = {"P5", "P6", "P7"}


def load_s3(st, dev=False):
    questions, gold = load_set(st)
    folder = f"{T}s3-{'fresh' if st == 'fresh' else 'original'}"
    recs = {}
    for suffix in ("", "-rerun"):
        path = RES / f"{folder}{suffix}" / ("dev" if dev else "") / "S3.jsonl"
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            assert r.get("set", SET_NAME[st]) == SET_NAME[st], (path, r["id"])
            text = questions[r["id"]]["question"]
            r["gold"] = gold[r["id"]]["gold"]
            r["correct"] = correct(r["level"], r["answer"], r["gold"])
            r["cls"] = classify_provsql.classify(r, text)
            r["declarative"] = r["cls"] == "declarative"
            r["calls"] = r["steps"]
            r["m"] = classify_provsql.measures(r.get("final_query"))
            r["share"] = ("none" if r["answer"] is None else
                          "plugged-in" if classify_provsql.literals_typed(
                              r.get("final_query") or "", text)
                          else "computed")
            recs[r["id"]] = r
    return recs


def sql_shares(recs):
    for r in recs.values():
        r["share"] = classify_provsql.SHARE[r["cls"]]
        r["m"] = classify_provsql.measures(r.get("final_query"))


def s4(folder, st):
    return amend11.load(folder, "S4", st)


def comparators(st, db):
    """{label: recs} of the same-model cells for set *st* (fresh, orig)."""
    name = "fresh" if st == "fresh" else "original"
    c = {}
    for arm in ("s1", "s1e"):
        c[arm.upper()] = amend12.load(arm, name, db)
        sql_shares(c[arm.upper()])
    for arm in ("q0", "qg"):
        c[arm.upper()] = amend12.load(arm, name, db)
    if st == "fresh":
        c["S4 (run B)"] = s4(T + "s4b-fresh", st)
    else:
        c["S4 (run A)"] = s4(T + "s4a-original", st)
        c["S4 (run B)"] = s4(T + "s4b-original", st)
        c["S0"] = amend13.load_plain("S0", T + "s0-original", "orig")
        c["S2-orig"] = load_cell(T + "s2orig-original", "orig")
        for r in c["S2-orig"].values():
            r["calls"] = r["steps"]
    return c


def replicates(st, db):
    """Amendment 11's cells, replicates only (S1 both sets, QG fresh)."""
    c = {}
    if st == "fresh":
        c["S1 (a11)"] = amend12.load_sql(T + "s1-fresh", "fresh", db)
        c["QG (a11)"] = load_cell(T + "qg-fresh", "fresh")
    else:
        c["S1 (a11)"] = amend12.load_sql(T + "s1-original", "orig", db)
    return c


def verif(r):
    return r["selfc"] if "selfc" in r else r.get("declarative", False)


def mark_verif(recs):
    for r in recs.values():
        if "selfc" in r or "declarative" in r:
            r["verif"] = verif(r)


def cell_table(title, cells, rng):
    print(f"\n{title}")
    print(f"{'cell':<14}{'n':>4}{'correct':>18}{'verifiable':>18}{'calls':>7}{'none':>6}")
    for name, recs in cells.items():
        if not recs:
            continue
        ids = sorted(recs)
        out = []
        for key in ("correct", "verif"):
            if all(key in recs[i] for i in ids):
                m, lo, hi = amend8.mean_ci({i: float(recs[i][key]) for i in ids},
                                           ids, recs, rng)
                out.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
            else:
                out.append("-")
        calls = np.mean([recs[i].get("calls", recs[i].get("steps", 1)) for i in ids])
        none = sum(recs[i]["answer"] is None for i in ids)
        print(f"{name:<14}{len(ids):>4} {out[0]:>17} {out[1]:>17}{calls:>7.1f}{none:>6}")


# Added after the run (see RESULTS.md, amendment 14): the registered classifier
# reads any word "prob" as the column `prob`, so the alias "AS prob" makes a
# declarative query hybrid. `classify_provsql.py` is not changed; this is a
# variant that ignores the alias, reported beside it, never instead of it.
ALIAS = re.compile(r"(?i)\bas\s+prob\b")


def alias_variant(recs, texts):
    out = {}
    for i, r in recs.items():
        v = dict(r)
        v["final_query"] = ALIAS.sub("AS p", r.get("final_query") or "")
        v["declarative"] = classify_provsql.classify(v, texts[i]) == "declarative"
        v["verif"] = v["declarative"]
        out[i] = v
    return out


HAND_SEED = 20261202
# Classes assigned by hand, by reading each question and final query, to the 20
# answers drawn below (seed 20261202, over the answered records of both cells,
# sorted by (cell, id)), before the script's classes for them were printed.
HAND = {("fresh", "P1a-0"): "declarative", ("fresh", "P2a-1"): "declarative",
        ("fresh", "P2c-1"): "declarative", ("fresh", "P3a-4"): "declarative",
        ("fresh", "P3a-5"): "declarative", ("fresh", "P3b-4"): "declarative",
        ("fresh", "P4d-4"): "declarative", ("fresh", "P5d-1"): "declarative",
        ("fresh", "P7a-1"): "declarative", ("fresh", "P7c-1"): "declarative",
        ("fresh", "P7c-3"): "declarative", ("original", "P1b-3"): "declarative",
        ("original", "P3b-4"): "declarative", ("original", "P3b-5"): "declarative",
        ("original", "P4b-2"): "declarative", ("original", "P4d-5"): "declarative",
        ("original", "P5c-3"): "declarative", ("original", "P6a-1"): "declarative",
        ("original", "P6a-2"): "declarative", ("original", "P7b-1"): "declarative"}


def handcheck(s3):
    items = sorted((cell, i) for cell, recs in (("fresh", s3["fresh"]),
                                                ("original", s3["orig"]))
                   for i, r in recs.items() if r["answer"] is not None)
    idx = sorted(np.random.default_rng(HAND_SEED).choice(len(items), 20,
                                                         replace=False))
    drawn = [items[k] for k in idx]
    assert set(drawn) == set(HAND), "the draw differs from the recorded one"
    print("\n8a. Hand check of 20 answers (seed 20261202): hand class vs "
          "classify_provsql.py")
    agree = 0
    for cell, i in drawn:
        r = s3["fresh" if cell == "fresh" else "orig"][i]
        ok = r["cls"] == HAND[(cell, i)]
        agree += ok
        if not ok:
            print(f"  {cell} {i}: hand {HAND[(cell, i)]}, script {r['cls']} "
                  f"(alias 'AS prob': {bool(ALIAS.search(r['final_query'] or ''))})")
    print(f"  agreement {agree}/20")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    if args.dev:
        recs = load_s3("fresh", dev=True)
        amend10.by_level("S3 fresh dev (qwen-3.8-27b)", recs)
        amend10.classes("S3 fresh dev", recs)
        amend10.effort("S3 fresh dev", recs)
        amend10.refusals("S3 fresh dev", recs)
        return
    db = Database()
    s3 = {st: load_s3(st) for st in ("fresh", "orig")}
    cmp_ = {st: comparators(st, db) for st in ("fresh", "orig")}
    rep = {st: replicates(st, db) for st in ("fresh", "orig")}
    for st in s3:
        mark_verif(s3[st])
        for recs in cmp_[st].values():
            mark_verif(recs)
        for recs in rep[st].values():
            mark_verif(recs)
    print("unchanged probabilities after every question:",
          all(r.get("probabilities_unchanged") for c in s3.values() for r in c.values()))
    print("records: " + ", ".join(
        f"S3 {st} {len(s3[st])}" for st in s3) + "; comparators: " + "; ".join(
        f"{st}: " + ", ".join(f"{k} {len(v)}" for k, v in cmp_[st].items())
        for st in cmp_))

    print("\n1. Accuracy by level (correct / n), S3 and the same-model cells")
    for st, label in (("fresh", "fresh (primary)"), ("orig", "original (secondary)")):
        print(f"\n {label}")
        amend10.by_level("S3", s3[st])
        for k, recs in cmp_[st].items():
            amend10.by_level(k, recs)
        for k, recs in rep[st].items():
            amend10.by_level(k + " replicate", recs)
        cell_table(f"Per cell, {label} (mean [95% CI over templates])",
                   {"S3": s3[st], **cmp_[st]}, rng)

    print("\n2. Paired accuracy differences, S3 - comparator, same model")
    for st, label in (("fresh", "fresh"), ("orig", "original")):
        for k, other in cmp_[st].items():
            print(f"\n S3 - {k}, {label} set")
            paired(s3[st], other, "correct", rng, "all levels")
            pair_levels(s3[st], other, "correct", rng, HARD, "P4-P7")
            pair_levels(s3[st], other, "correct", rng, P567, "P5-P7")
            for lv in LEVELS:
                pair_levels(s3[st], other, "correct", rng, {lv}, lv)

    print("\n3. Verifiable share (S3 declarative; S1, S1E self-contained; "
          "Q0, QG, S2-orig declarative: the checks differ)")
    for st in ("fresh", "orig"):
        amend10.classes(f"S3 {st}", s3[st])
        for k, other in cmp_[st].items():
            if not all("verif" in r for r in other.values()) or not other:
                continue
            print(f"  S3 - {k} {st}:", end="")
            paired(s3[st], other, "verif", rng, "verifiable share")
            print(f"  S3 - {k} {st} P4-P7:", end="")
            pair_levels(s3[st], other, "verif", rng, HARD, "verifiable share")

    print("\n4. Computed / plugged-in / hidden shares; M1-M6 (ours, amendment 10)")
    for st in ("fresh", "orig"):
        cells = {f"S3 {st}": s3[st], f"S1 {st}": cmp_[st]["S1"],
                 f"S1E {st}": cmp_[st]["S1E"]}
        for k, recs in cells.items():
            amend10.classes(k, recs, "share")
        amend10.measures_table(cells)
        for k in ("Q0", "QG"):
            qs = [r.get("query_size") for r in cmp_[st][k].values() if r.get("query_size")]
            print(f"  {k + ' ' + st:<22} M1 {np.mean([q['chars'] for q in qs]):.1f}  "
                  f"M2 {np.mean([q['lines'] for q in qs]):.1f} (Datalog: M1, M2 only)")

    print("\n5. Time per answer (ILAAS: no GPU cost to report)")
    for st in ("fresh", "orig"):
        amend10.effort(f"S3 {st}", s3[st])
        for k in ("S1", "S1E", "Q0", "QG"):
            amend10.effort(f"{k} {st}", cmp_[st][k])

    print("\n6. Refusals and timeouts")
    for st in ("fresh", "orig"):
        amend10.refusals(f"S3 {st}", s3[st])

    handcheck(s3)
    print("\n8b. Declarative share with the alias 'AS prob' not counted as a read "
          "of the column prob (post hoc variant, beside the registered one)")
    for st in ("fresh", "orig"):
        texts = {i: q["question"] for i, q in load_set(st)[0].items()}
        v = alias_variant(s3[st], texts)
        n = len(v)
        print(f"  S3 {st}: declarative {sum(r['declarative'] for r in v.values())} "
              f"({sum(r['declarative'] for r in v.values()) / n:.0%}) against "
              f"{sum(r['declarative'] for r in s3[st].values())} registered; "
              f"records with the alias {sum(bool(ALIAS.search(r.get('final_query') or '')) for r in s3[st].values())}")
        for k in ("S1E", "Q0", "QG"):
            print(f"  S3(variant) - {k} {st}:", end="")
            paired(v, cmp_[st][k], "verif", rng, "verifiable share")
            print(f"  S3(variant) - {k} {st} P4-P7:", end="")
            pair_levels(v, cmp_[st][k], "verif", rng, HARD, "verifiable share")

    print("\n7. Replicates (amendment 11's cells, same questions), S3 - replicate")
    for st in ("fresh", "orig"):
        for k, other in rep[st].items():
            print(f"  S3 - {k} {st}:", end="")
            paired(s3[st], other, "correct", rng, "accuracy")


if __name__ == "__main__":
    main()
