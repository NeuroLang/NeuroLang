"""The readings of PROTOCOL.md, amendment 8 (Qwen3.6-27B, S2, arms Q0 and QG,
fresh and original question sets). Written before any scored run.

    python amend8.py [--dev]        # prints to stdout; see results/amend8_analysis.txt

Cells (``results/qwen36-27b-g-<arm>-<set>/S2.jsonl``, arm q0 or qg, set fresh
or orig; a ``-r`` folder holds the last questions of a cell, run by a second
client to shorten the run (the first was cancelled when it reached them); a ``-rerun`` folder next to a cell holds the questions rerun after an
infrastructure failure, and its records replace the failed ones). With
``--dev``, the dev questions of the fresh set (``.../dev/S2.jsonl``).

Correct: |answer - gold| <= 1e-3 (P7: 1% relative); no answer is wrong.
Declarative: ``classify_queries.classify`` (with the question text of the
record's own set). Intervals: 95% percentile of 10,000 bootstrap draws of the
templates (clusters), seed 5, as ``score.py``; a paired difference is the mean
over the questions of the two cells, resampling templates.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import classify_queries
from score import DRAWS, LEVELS, bootstrap, correct

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SETS = {"fresh": ("questions_fresh.json", "gold_fresh.json"),
        "orig": ("questions.json", "gold.json")}


RESTORED = ("P4d", "P4e", "P5d", "P6d")
SET_NAME = {"fresh": "fresh", "orig": "original"}   # as run.py records it


def load_set(name):
    qs, gs = SETS[name]
    questions = {q["id"]: q for q in json.load(open(HERE / qs))}
    gold = json.load(open(HERE / gs))
    return questions, gold


def load_cell(folder, name, dev=False):
    """{id: record} of results/<folder>[-rerun], scored or dev; each record
    gets ``correct``, ``cls`` (the form of its final program), ``gold``."""
    questions, gold = load_set(name)
    texts = {i: q["question"] for i, q in questions.items()}
    recs = {}
    for suffix in ("", "-r", "-r2", "-r3", "-rerun"):
        path = RES / f"{folder}{suffix}" / ("dev" if dev else "") / "S2.jsonl"
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            assert r.get("set", SET_NAME[name]) == SET_NAME[name], (path, r["id"])
            r["gold"] = gold[r["id"]]["gold"]
            r["correct"] = correct(r["level"], r["answer"], r["gold"])
            r["cls"] = classify_queries.classify(r, texts)
            r["declarative"] = r["cls"] == "declarative"
            r["calls"] = r["steps"]  # model calls
            recs[r["id"]] = r
    return recs


def clusters(recs, ids):
    templates = sorted({recs[i]["template"] for i in ids})
    return templates


def per_template(values, ids, recs, templates):
    """(sum of values, count) per template."""
    pos = {t: k for k, t in enumerate(templates)}
    s, n = np.zeros(len(templates)), np.zeros(len(templates))
    for i in ids:
        s[pos[recs[i]["template"]]] += values[i]
        n[pos[recs[i]["template"]]] += 1
    return s, n


def mean_ci(values, ids, recs, rng):
    templates = clusters(recs, ids)
    s, n = per_template(values, ids, recs, templates)
    stat = lambda m=None: ((m if m is not None else 1) * s).sum() / (
        (m if m is not None else 1) * n).sum()
    lo, hi, _ = bootstrap(stat, templates, rng)
    return stat(), lo, hi


def fmt(x, signed=False):
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def paired(a, b, key, rng, label):
    """mean of key(a) - key(b) over the questions of both cells."""
    ids = sorted(set(a) & set(b))
    if not ids:
        print(f"  {label}: no common questions")
        return None
    values = {i: float(a[i][key]) - float(b[i][key]) for i in ids}
    m, lo, hi = mean_ci(values, ids, a, rng)
    wins = sum(v > 0 for v in values.values())
    losses = sum(v < 0 for v in values.values())
    print(f"  {label}: {fmt(m, True)} [{fmt(lo, True)}, {fmt(hi, True)}] on "
          f"{len(ids)} questions ({wins} better, {losses} worse)")
    return m, lo, hi


def cell_table(title, cells, rng):
    print(f"\n{title}")
    print(f"{'cell':<28}{'n':>4}{'correct':>16}{'declarative':>20}"
          f"{'calls':>8}{'none':>6}")
    for name, recs in cells.items():
        if not recs:
            continue
        ids = sorted(recs)
        out = []
        for key in ("correct", "declarative"):
            m, lo, hi = mean_ci({i: float(recs[i][key]) for i in ids}, ids,
                                recs, rng)
            out.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        calls = np.mean([recs[i]["calls"] for i in ids])
        none = sum(recs[i]["answer"] is None for i in ids)
        print(f"{name:<28}{len(ids):>4} {out[0]:>16}{out[1]:>20}"
              f"{calls:>8.1f}{none:>6}")


def per_level(cells):
    print("\nPer level (correct / n; declarative / n)")
    print(f"{'cell':<28}" + "".join(f"{lv:>12}" for lv in LEVELS))
    for name, recs in cells.items():
        if not recs:
            continue
        row = ""
        for lv in LEVELS:
            rs = [r for r in recs.values() if r["level"] == lv]
            row += f"{sum(r['correct'] for r in rs):>6}/{len(rs):<2}" \
                   f"{sum(r['declarative'] for r in rs):>3}  " if rs else " " * 12
        print(f"{name:<28}{row}")


def p7(cells):
    print("\nP7 (correct / n by template; EXPECT[COUNT] used; "
          "an anonymous `_` inside EXPECT)")
    for name, recs in cells.items():
        if not recs:
            continue
        cols = []
        for t in ("P7a", "P7b", "P7c"):
            rs = [r for r in recs.values() if r["template"] == t]
            cols.append(f"{t} {sum(r['correct'] for r in rs)}/{len(rs)}")
        rs = [r for r in recs.values() if r["level"] == "P7"]
        count = sum("EXPECT[COUNT" in (r.get("final_query") or "") for r in rs)
        print(f"  {name:<28}" + "  ".join(cols) + f"   EXPECT[COUNT] {count}")


def forms(cells):
    print("\nForm of the final program (classify_queries)")
    for name, recs in cells.items():
        if recs:
            c = Counter(r["cls"] for r in recs.values())
            print(f"  {name:<28}" + "  ".join(
                f"{k} {c[k]}" for k in ("declarative", "hand-grounded",
                                        "hybrid", "hand-coded", "none")))


def original_runs():
    """Qwen's earlier S2 runs on the original set, with run B's rerun."""
    runs = {}
    for name, folder in (("Qwen original S2", "qwen36-27b"),
                         ("Qwen run B", "qwen36-27b-guidance")):
        runs[name] = load_cell(folder, "orig")
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    fresh = {a: load_cell(f"qwen36-27b-g-{a}-fresh", "fresh", args.dev)
             for a in ("q0", "qg")}
    if args.dev:
        cell_table("Dev questions of the fresh set", {
            "Q0 fresh dev": fresh["q0"], "QG fresh dev": fresh["qg"]}, rng)
        forms({"Q0 fresh dev": fresh["q0"], "QG fresh dev": fresh["qg"]})
        return
    orig = {a: load_cell(f"qwen36-27b-g-{a}-orig", "orig")
            for a in ("q0", "qg")}
    old = original_runs()
    cells = {"Q0 fresh": fresh["q0"], "QG fresh": fresh["qg"],
             "Q0 original": orig["q0"], "QG original": orig["qg"],
             "Qwen original S2 (old)": old["Qwen original S2"],
             "Qwen run B (old)": old["Qwen run B"]}
    cell_table("Accuracy, declarative share and model calls per cell "
               "(mean [95% CI over templates])", cells, rng)
    per_level(cells)
    forms(cells)
    p7(cells)

    print("\nPRIMARY readings, fresh set, QG - Q0, paired by question")
    paired(fresh["qg"], fresh["q0"], "correct", rng, "accuracy")
    paired(fresh["qg"], fresh["q0"], "declarative", rng, "declarative share")
    print("\nSECONDARY readings")
    print(" original set, QG - Q0")
    paired(orig["qg"], orig["q0"], "correct", rng, "accuracy")
    paired(orig["qg"], orig["q0"], "declarative", rng, "declarative share")
    print(" Q0 (current engine and syntax reference) - Qwen original S2, "
          "original set")
    paired(orig["q0"], old["Qwen original S2"], "correct", rng, "accuracy")
    paired(orig["q0"], old["Qwen original S2"], "declarative", rng,
           "declarative share")
    print(" QG - Qwen run B, original set")
    paired(orig["qg"], old["Qwen run B"], "correct", rng, "accuracy")
    paired(orig["qg"], old["Qwen run B"], "declarative", rng,
           "declarative share")
    print(" model calls per question, QG - Q0")
    for name, (a, b) in (("fresh", (fresh["qg"], fresh["q0"])),
                         ("original", (orig["qg"], orig["q0"]))):
        paired(a, b, "calls", rng, name)
    print(" per level, QG - Q0 accuracy, fresh set")
    for lv in LEVELS:
        a = {i: r for i, r in fresh["qg"].items() if r["level"] == lv}
        b = {i: r for i, r in fresh["q0"].items() if r["level"] == lv}
        paired(a, b, "correct", rng, lv)

    print("\nWITHOUT the restored templates (P4d, P4e, P5d, P6d)")
    keep = lambda recs: {i: r for i, r in recs.items()
                         if r["template"] not in RESTORED}
    for label, a, b in (
            ("fresh, QG - Q0", fresh["qg"], fresh["q0"]),
            ("original, QG - Q0", orig["qg"], orig["q0"]),
            ("original, Q0 - Qwen original S2", orig["q0"],
             old["Qwen original S2"]),
            ("original, QG - Qwen run B", orig["qg"], old["Qwen run B"])):
        for key in ("correct", "declarative"):
            paired(keep(a), keep(b), key, rng, f"{label}, {key}")

    print("\nThe wrong answers (cell, id, answer, gold, form, model calls)")
    for name in ("Q0 fresh", "QG fresh", "Q0 original", "QG original"):
        for i, r in sorted(cells[name].items()):
            if not r["correct"]:
                print(f"  {name:<12} {i:<7} {r['answer']} gold {r['gold']:.4f} "
                      f"{r['cls']} {r['steps']}")

    print("\nPrediction 4: P7 of QG on the original set against run B "
          "(9/18 for run B; run C 12/18)")
    rs = [r for r in orig["qg"].values() if r["level"] == "P7"]
    print(f"  QG original P7: {sum(r['correct'] for r in rs)}/{len(rs)}")
    print("  wrong P7 answers of QG original: " + ", ".join(
        f"{r['id']} ({r['answer']} vs {r['gold']:.4f})"
        for r in rs if not r["correct"]))


if __name__ == "__main__":
    main()
