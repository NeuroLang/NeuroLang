"""The readings of PROTOCOL.md, amendment 13 (the cells that replace the
remaining Qwen3.6-27B results by qwen-3.8-27b on ILAAS: S0 original and S2 on
the original engine and guidance, original set). Written before any scored run.

    uv run --no-sync --with duckdb --with radon python amend13.py [--stand-in]

Prints every reading (results/amend13_analysis.txt holds the output) and writes
results/amend13_numbers.json. Cells (``results/<folder>/<arm>.jsonl``; a
``-r`` folder holds the last questions of a cell run by a second client, a
``-rerun`` folder the questions rerun once after an infrastructure failure,
whose records replace the failed ones; a missing cell is said, not an error):

  S0       qwen38-27b-ilaas-s0-original/S0           (this amendment)
  S2-orig  qwen38-27b-ilaas-s2orig-original/S2       (this amendment)
  Q0 orig  qwen38-27b-ilaas-q0-original/S2           (amendment 11)
  QG orig  qwen38-27b-ilaas-qg-original/S2 (+ -r)    (amendment 11)
  S1 orig  qwen38-27b-ilaas-s1-original/S1           (amendment 11)
  Q0 fresh qwen38-27b-ilaas-a12-q0-fresh/S2          (amendment 12, read if there)
  QG fresh qwen38-27b-ilaas-a12-qg-fresh/S2          (amendment 12, read if there)

This script never runs a cell. ``--stand-in`` (a test of the script, never a
reading): S0 and S2-orig are read from the Qwen3.6-27B runs
(results/qwen36-27b/), so every reading runs end to end before the cells exist.

Correct: |answer - gold| <= 1e-3 (P7: 1% relative); no answer is wrong.
Intervals: percentile intervals of 10,000 draws of the templates, seed 5;
paired differences are over the questions of both cells; McNemar exact.
Classes: SQL, classify_sql (self-contained = computed; typed constants =
plugged in; not self-contained = hidden); Datalog, classify_queries.
By hand (SQL: hidden, or M5 > 0 of the final SQL; Datalog: M5 > 0), shares of
the answers given.
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

import amend8
from amend8 import RES, load_cell, load_set, mean_ci, paired
from amend9 import load_sql
from amend11 import ci, compare, mcnemar, shares
from measures_code import measure
from score import LEVELS, correct
from sql_agent import Database

T = "qwen38-27b-ilaas-"
CELLS = {
    "s0": ("S0", T + "s0-original", "orig"),
    "s2orig": ("S2", T + "s2orig-original", "orig"),
    "q0": ("S2", T + "q0-original", "orig"),
    "qg": ("S2", T + "qg-original", "orig"),
    "s1": ("S1", T + "s1-original", "orig"),
    "q0f": ("S2", T + "a12-q0-fresh", "fresh"),
    "qgf": ("S2", T + "a12-qg-fresh", "fresh"),
}
NAMES = {"s0": "S0", "s2orig": "S2-orig", "q0": "Q0", "qg": "QG", "s1": "S1",
         "q0f": "Q0 fresh", "qgf": "QG fresh"}
SIZE = {"orig": 143, "fresh": 136}
STAND_IN = {"s0": ("S0", "qwen36-27b"), "s2orig": ("S2", "qwen36-27b")}
HARD = {"P4", "P5", "P6", "P7"}
SUFFIXES = ("", "-r", "-r2", "-rerun")


def load_plain(arm, folder, name):
    """S0 records (no classifier): {id: record}."""
    questions, gold = load_set(name)
    recs = {}
    for suffix in SUFFIXES:
        path = RES / f"{folder}{suffix}" / f"{arm}.jsonl"
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            assert r.get("set", amend8.SET_NAME[name]) == amend8.SET_NAME[name]
            r["gold"] = gold[r["id"]]["gold"]
            r["correct"] = correct(r["level"], r["answer"], r["gold"])
            r["calls"] = r.get("steps", 1)
            recs[r["id"]] = r
    return recs


def load(key, db, stand_in=False):
    arm, folder, name = CELLS[key]
    if stand_in and key in STAND_IN:
        folder = STAND_IN[key][1]
    if arm == "S0":
        recs = load_plain(arm, folder, name)
    elif arm == "S1":
        recs = load_sql(folder, name, db)
    else:
        recs = load_cell(folder, name)
    questions, _ = load_set(name)
    for r in recs.values():
        r["m"] = measure(r, questions[r["id"]]["question"]) if arm != "S0" else None
        r["hidden"] = arm == "S1" and r["cls"] == "not self-contained"
        r["byhand"] = bool(r["answer"] is not None and (
            r["hidden"] or (r["m"] and r["m"]["m5"] > 0)))
    return recs


def line(label, recs, key):
    ids = sorted(recs)
    if not ids:
        return None
    m, lo, hi = mean_ci({i: float(recs[i][key]) for i in ids}, ids, recs,
                        np.random.default_rng(5))
    print(f"  {label}: {m:.3f} [{lo:.3f}, {hi:.3f}] on {len(ids)}")
    return [m, lo, hi, len(ids)]


def status(cells):
    print("Cells (records found / expected):")
    for key, recs in cells.items():
        n = SIZE[CELLS[key][2]]
        print(f"  {NAMES[key]:<10}{len(recs):>4} / {n}"
              + ("   (NOT RUN YET)" if not recs else
                 "" if len(recs) == n else "   (INCOMPLETE)"))


def pair_reading(out, label, a, b, rng):
    """Accuracy and declarative share of a against b, paired, with McNemar."""
    print(f"\n{label}")
    if not a or not b:
        print("  cell(s) missing: no reading")
        out[label] = None
        return
    res = {"accuracy": paired(a, b, "correct", rng, "accuracy")}
    res["compare"] = compare(a, b)
    ids = sorted(set(a) & set(b))
    x, y, p = mcnemar(a, b, ids)
    print(f"  McNemar exact: {x} only first right, {y} only second right, p = {p:.4f}")
    res["declarative"] = paired(a, b, "declarative", rng, "declarative share")
    for lv in LEVELS:
        sub = lambda r: {i: v for i, v in r.items() if v["level"] == lv}
        paired(sub(a), sub(b), "correct", rng, f"accuracy {lv}")
    out[label] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in res.items()}


def per_cell_datalog(cells, out):
    print("\nAccuracy and declarative share per cell")
    for key in ("s2orig", "q0", "qg", "q0f", "qgf"):
        recs = cells[key]
        if not recs:
            continue
        print(f" {NAMES[key]}")
        out[NAMES[key]] = {"accuracy": line("accuracy", recs, "correct"),
                           "declarative": line("declarative share", recs, "declarative"),
                           "classes": dict(Counter(r["cls"] for r in recs.values()))}
        print("  classes:", out[NAMES[key]]["classes"])


def reading_1(cells, out):
    print("\n" + "=" * 60 + "\nReading 1: S0 (the model alone), original set")
    recs = cells["s0"]
    if not recs:
        print("  not run yet")
        return
    res = {"all": line("accuracy, all", recs, "correct"), "levels": {}}
    for lv in LEVELS:
        sub = {i: r for i, r in recs.items() if r["level"] == lv}
        if sub:
            res["levels"][lv] = [float(np.mean([r["correct"] for r in sub.values()])),
                                 sum(r["correct"] for r in sub.values()), len(sub)]
            print(f"  {lv}: {res['levels'][lv][0]:.3f} ({res['levels'][lv][1]}/{len(sub)})")
    res["no_answer"] = sum(r["answer"] is None for r in recs.values())
    print(f"  no answer: {res['no_answer']}")
    out["reading1"] = res


def reading_2(cells, out, rng):
    print("\n" + "=" * 60 + "\nReading 2: S2-orig against Q0 (original set); QG against S2-orig")
    r2 = {}
    per_cell_datalog(cells, r2)
    pair_reading(r2, "S2-orig - Q0 (original)", cells["s2orig"], cells["q0"], rng)
    pair_reading(r2, "QG - S2-orig (original)", cells["qg"], cells["s2orig"], rng)
    out["reading2"] = r2


def reading_3(cells, out, rng):
    print("\n" + "=" * 60 + "\nReading 3: Q0 fresh against QG fresh (amendment 12's cells; not run here)")
    r3 = {}
    for key in ("q0f", "qgf"):
        recs = cells[key]
        print(f"  {NAMES[key]}: " + (f"{len(recs)} / {SIZE['fresh']} records"
              if recs else "absent (amendment 12 has not run it)"))
    if cells["q0f"] and cells["qgf"]:
        if len(cells["q0f"]) < SIZE["fresh"] or len(cells["qgf"]) < SIZE["fresh"]:
            print("  WARNING: at least one cell is incomplete: the reading is of the questions both have")
        pair_reading(r3, "QG fresh - Q0 fresh", cells["qgf"], cells["q0f"], rng)
    out["reading3"] = r3


def reading_4(cells, out):
    print("\n" + "=" * 60 + "\nReading 4: S1 original classes, and the 'by hand' share of S1, S2-orig, Q0, QG")
    s1 = cells["s1"]
    r4 = {}
    if s1:
        cnt = Counter(r["cls"] for r in s1.values())
        n = sum(cnt.values())
        names = {"self-contained": "computed", "typed constants": "plugged in",
                 "not self-contained": "hidden", "none": "no answer"}
        r4["s1_classes"] = {names[k]: v for k, v in cnt.items()}
        print("  S1 original: " + "  ".join(f"{names[k]} {v} ({v / n:.0%})" for k, v in cnt.items()))
    for key in ("s1", "s2orig", "q0", "qg"):
        recs = {i: r for i, r in cells[key].items() if r["answer"] is not None}
        if recs:
            r4[NAMES[key]] = line(f"by hand, {NAMES[key]}", recs, "byhand")
    out["reading4"] = r4


def reading_5(cells, out):
    print("\n" + "=" * 60 + "\nReading 5: measures_code shares (M5 > 0, IS > 0, neither), original set")
    r5 = {}
    for key in ("s2orig", "q0", "qg", "s1"):
        recs = cells[key]
        sh = shares(recs) if recs else {}
        if not sh:
            print(f"  {NAMES[key]}: no program")
            continue
        r5[NAMES[key]] = sh
        print(f"  {NAMES[key]} ({sh['answered']} answers with a program): "
              + "  ".join(f"{k} {sh[k][0]:.3f} [{sh[k][1]:.2f},{sh[k][2]:.2f}]"
                          for k in ("m5>0", "is>0", "m5=0&is=0")))
    out["reading5"] = r5


SUM_OVER = re.compile(r"@\s*sum\(")


def per_element(r):
    """An expected count written as one PROB per element: a probability
    construct bound to a variable, and a sum aggregation over it."""
    q = r.get("final_query") or ""
    return bool(SUM_OVER.search(q)) and bool(re.search(
        r"\bPROB\s*\[", q)) and "EXPECT" not in q


def reading_6(cells, out):
    print("\n" + "=" * 60 + "\nReading 6: P7, S2-orig answers that are expected counts written as one PROB per element")
    recs = {i: r for i, r in cells["s2orig"].items() if r["level"] == "P7"}
    if not recs:
        print("  not run yet")
        out["reading6"] = None
        return
    given = [r for r in recs.values() if r["answer"] is not None]
    non = [r for r in given if r["cls"] != "declarative"]
    pe = [r for r in non if per_element(r)]
    hc = [r for r in given if r["cls"] == "hand-coded"]
    res = {"p7_questions": len(recs), "answered": len(given),
           "right": sum(r["correct"] for r in recs.values()),
           "not_declarative": len(non),
           "per_element_sum": len(pe),
           "per_element_sum_right": sum(r["correct"] for r in pe),
           "hand_coded_class": len(hc), "ids_per_element": sorted(r["id"] for r in pe)}
    print("  " + json.dumps(res))
    out["reading6"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand-in", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    db = Database()
    cells = {k: load(k, db, args.stand_in) for k in CELLS}
    if args.stand_in:
        print("STAND-IN: S0 and S2-orig are the Qwen3.6-27B runs. A test, not a reading.\n")
    status(cells)
    out = {"stand_in": args.stand_in,
           "records": {NAMES[k]: len(v) for k, v in cells.items()}}
    reading_1(cells, out)
    reading_2(cells, out, rng)
    reading_3(cells, out, rng)
    reading_4(cells, out)
    reading_5(cells, out)
    reading_6(cells, out)
    path = RES / ("amend13_numbers_standin.json" if args.stand_in else "amend13_numbers.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
