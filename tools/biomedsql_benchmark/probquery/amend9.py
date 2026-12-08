"""The readings of PROTOCOL.md, amendment 9 (Qwen3.6-27B, SQL arm: S1 and
S1E, fresh and original question sets). Written before any scored run.

    uv run --no-sync --with duckdb python amend9.py [--dev]

Cells: ``results/qwen36-27b-s9-<arm>-<set>/S1.jsonl`` (arm s1 or s1e, set
fresh or orig; ``-r``, ``-r2`` folders hold the last questions of a cell run
by a second client, ``-rerun`` the questions rerun once after an
infrastructure failure, whose records replace the failed ones). ``--dev``:
the dev questions of the fresh set (``.../dev/S1.jsonl``).

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%;
no answer wrong; 95% percentile intervals of 10,000 draws of the templates,
seed 5; a paired difference is the mean over the questions of both cells).
Self-contained: classify_sql.classify (a re-execution of the final SQL).
The Datalog arms Q0 and QG are the cells of amend8.py.
"""

import argparse
import json
from collections import Counter

import numpy as np

import amend8
import classify_sql
from amend8 import RES, SET_NAME, load_set, mean_ci, paired
from score import LEVELS, correct
from sql_agent import Database

CLS = classify_sql.CLASSES


def load_sql(folder, name, db, dev=False):
    questions, gold = load_set(name)
    recs = {}
    for suffix in ("", "-r", "-r2", "-rerun"):
        path = RES / f"{folder}{suffix}" / ("dev" if dev else "") / "S1.jsonl"
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            assert r.get("set", SET_NAME[name]) == SET_NAME[name], (path, r["id"])
            r["gold"] = gold[r["id"]]["gold"]
            r["correct"] = correct(r["level"], r["answer"], r["gold"])
            r["cls"], r["detail"] = classify_sql.classify(
                r, questions[r["id"]]["question"], db)
            r["selfc"] = r["cls"] == "self-contained"
            r["calls"] = r["steps"]
            qs = r.get("query_size") or {}
            r["qchars"] = qs.get("chars", np.nan)
            r["qlines"] = qs.get("lines", np.nan)
            recs[r["id"]] = r
    return recs


def table(title, cells, rng):
    print(f"\n{title}")
    print(f"{'cell':<16}{'n':>4}{'correct':>18}{'self-contained':>20}"
          f"{'typed':>7}{'not':>5}{'none':>5}{'calls':>7}{'lines':>7}{'chars':>7}")
    for name, recs in cells.items():
        if not recs:
            continue
        ids = sorted(recs)
        out = []
        for key in ("correct", "selfc"):
            m, lo, hi = mean_ci({i: float(recs[i][key]) for i in ids}, ids,
                                recs, rng)
            out.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        c = Counter(recs[i]["cls"] for i in ids)
        have = [i for i in ids if np.isfinite(recs[i]["qlines"])]
        print(f"{name:<16}{len(ids):>4} {out[0]:>17} {out[1]:>19}"
              f"{c['typed constants']:>7}{c['not self-contained']:>5}{c['none']:>5}"
              f"{np.mean([recs[i]['calls'] for i in ids]):>7.1f}"
              f"{np.mean([recs[i]['qlines'] for i in have]):>7.1f}"
              f"{np.mean([recs[i]['qchars'] for i in have]):>7.0f}")


def per_level(cells):
    print("\nPer level: correct/n, self-contained, mean query lines")
    print(f"{'cell':<16}" + "".join(f"{lv:>14}" for lv in LEVELS))
    for name, recs in cells.items():
        row = ""
        for lv in LEVELS:
            rs = [r for r in recs.values() if r["level"] == lv]
            if not rs:
                row += " " * 14
                continue
            ln = np.nanmean([r["qlines"] for r in rs]) if any(
                np.isfinite(r["qlines"]) for r in rs) else float("nan")
            row += (f"{sum(r['correct'] for r in rs):>3}/{len(rs):<2}"
                    f"{sum(r['selfc'] for r in rs):>3}{ln:>6.1f} ")
        print(f"{name:<16}{row}")


def pair_levels(a, b, key, rng, levels, label):
    sub = lambda recs: {i: r for i, r in recs.items() if r["level"] in levels}
    return paired(sub(a), sub(b), key, rng, label)


def readings(tag, s1, s1e, rng):
    print(f"\n{tag}: S1E - S1, paired by question")
    out = {}
    out["selfc"] = paired(s1e, s1, "selfc", rng, "self-contained share")
    out["correct"] = paired(s1e, s1, "correct", rng, "accuracy")
    print(" restricted to P4-P7")
    out["selfc47"] = pair_levels(s1e, s1, "selfc", rng, {"P4", "P5", "P6", "P7"},
                                 "self-contained share P4-P7")
    out["correct47"] = pair_levels(s1e, s1, "correct", rng,
                                   {"P4", "P5", "P6", "P7"}, "accuracy P4-P7")
    print(" per level")
    for lv in LEVELS:
        pair_levels(s1e, s1, "correct", rng, {lv}, f"accuracy {lv}")
        pair_levels(s1e, s1, "selfc", rng, {lv}, f"self-contained {lv}")
    print(" effort")
    paired(s1e, s1, "calls", rng, "model calls")
    both = [i for i in set(s1) & set(s1e)
            if np.isfinite(s1[i]["qlines"]) and np.isfinite(s1e[i]["qlines"])]
    a = {i: s1e[i] for i in both}
    b = {i: s1[i] for i in both}
    paired(a, b, "qlines", rng, "final query lines")
    paired(a, b, "qchars", rng, "final query characters")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    db = Database()
    cell = lambda arm, st: load_sql(f"qwen36-27b-s9-{arm}-{'fresh' if st == 'fresh' else 'original'}",
                                    "fresh" if st == "fresh" else "orig",
                                    db, args.dev and st == "fresh")
    fresh = {a: cell(a, "fresh") for a in ("s1", "s1e")}
    if args.dev:
        cells = {"S1 fresh dev": fresh["s1"], "S1E fresh dev": fresh["s1e"]}
        table("Dev questions of the fresh set", cells, rng)
        per_level(cells)
        return
    orig = {a: cell(a, "orig") for a in ("s1", "s1e")}
    old = load_sql("qwen36-27b", "orig", db)   # the old S1 run, original set
    cells = {"S1 fresh": fresh["s1"], "S1E fresh": fresh["s1e"],
             "S1 original": orig["s1"], "S1E original": orig["s1e"],
             "S1 old (orig)": old}
    table("Per cell (mean [95% CI over templates])", cells, rng)
    per_level(cells)
    print("\nS1E final queries by level, mean lines (growth with the level):")
    for name in ("S1E fresh", "S1E original"):
        recs = cells[name]
        means = []
        for lv in LEVELS:
            v = [r["qlines"] for r in recs.values()
                 if r["level"] == lv and np.isfinite(r["qlines"])]
            means.append(np.mean(v) if v else np.nan)
        print(f"  {name}: " + "  ".join(f"{lv} {m:.1f}" for lv, m in zip(LEVELS, means)))
    print("\nTyped-constants detail (non-integer = a typed probability):")
    for name, recs in cells.items():
        kinds = Counter(r["detail"].split(":")[0] for r in recs.values()
                        if r["cls"] == "typed constants")
        print(f"  {name:<16} {dict(kinds)}")

    print("\n" + "=" * 60 + "\nPRIMARY readings, fresh set")
    pf = readings("fresh", fresh["s1"], fresh["s1e"], rng)
    print("\n" + "=" * 60 + "\nSECONDARY readings")
    po = readings("original", orig["s1"], orig["s1e"], rng)
    print("\nS1 (new run) - S1 old run, original set (is the old run still comparable?)")
    paired(orig["s1"], old, "correct", rng, "accuracy")
    paired(orig["s1"], old, "selfc", rng, "self-contained share")

    print("\n" + "=" * 60 + "\nS1E against the Datalog arms of amendment 8 "
          "(NOT the same check: self-contained SQL vs declarative Datalog)")
    for st, label in (("fresh", "fresh"), ("orig", "original")):
        s1e = fresh["s1e"] if st == "fresh" else orig["s1e"]
        for arm in ("q0", "qg"):
            d = amend8.load_cell(f"qwen36-27b-g-{arm}-{st}", st)
            print(f"\n {label}: S1E - {arm.upper()}")
            paired(s1e, d, "correct", rng, "accuracy, all levels")
            for lv in ("P4", "P5", "P6", "P7"):
                pair_levels(s1e, d, "correct", rng, {lv}, f"accuracy {lv}")
            pair_levels(s1e, d, "correct", rng, {"P5", "P6", "P7"}, "accuracy P5-P7")
            # verifiable share: S1E self-contained vs the arm's declarative
            ids = sorted(set(s1e) & set(d))
            vals = {i: float(s1e[i]["selfc"]) - float(d[i]["declarative"]) for i in ids}
            m, lo, hi = mean_ci(vals, ids, s1e, rng)
            print(f"  verifiable share (S1E self-contained - {arm.upper()} "
                  f"declarative): {m:+.3f} [{lo:+.3f}, {hi:+.3f}] on {len(ids)}")

    print("\n" + "=" * 60 + "\nPREDICTIONS (criteria in PROTOCOL.md, amendment 9)")
    m, lo, hi = pf["selfc"]
    print(f"1. self-contained share S1E - S1 = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]: "
          + ("CONFIRMED" if m >= 0.30 and lo > 0 else
             "FAILED" if m <= 0 else "NOT SHOWN"))
    ma, loa, hia = pf["correct47"]
    ms, los, his = pf["selfc47"]
    print(f"2. P4-P7: accuracy diff {ma:+.3f} [{loa:+.3f}, {hia:+.3f}], "
          f"self-contained diff {ms:+.3f}: "
          + ("CONFIRMED" if ma < ms else "FAILED")
          + (" (accuracy falls)" if ma < 0 else " (accuracy does not fall)"))
    lines = {}
    recs = fresh["s1e"]
    for lv in LEVELS:
        v = [r["qlines"] for r in recs.values()
             if r["level"] == lv and np.isfinite(r["qlines"])]
        lines[lv] = np.mean(v) if v else np.nan
    lv_means = [lines[lv] for lv in LEVELS]
    rank = lambda x: np.argsort(np.argsort(x))
    ok = np.isfinite(lv_means)
    rho = np.corrcoef(rank(np.array(lv_means)[ok]), rank(np.arange(7)[ok]))[0, 1]
    hard = np.nanmean([r["qlines"] for r in recs.values()
                       if r["level"] in ("P4", "P5", "P6", "P7")])
    easy = np.nanmean([r["qlines"] for r in recs.values()
                       if r["level"] in ("P1", "P2")])
    print(f"3. S1E lines (fresh) P4-P7 / P1-P2 = {hard / easy:.2f}, Spearman "
          f"with level {rho:.2f}: "
          + ("CONFIRMED" if hard / easy >= 2 and rho >= 0.7 else
             "FAILED" if hard / easy < 1.5 or rho < 0.3 else "NOT SHOWN"))
    wins = []
    for arm in ("q0", "qg"):
        d = amend8.load_cell(f"qwen36-27b-g-{arm}-fresh", "fresh")
        sel = lambda r: {i: x for i, x in r.items() if x["level"] in ("P5", "P6", "P7")}
        a, b = sel(fresh["s1e"]), sel(d)
        ids = sorted(set(a) & set(b))
        wins.append(np.mean([a[i]["correct"] for i in ids]) < np.mean(
            [b[i]["correct"] for i in ids]))
    print(f"4. S1E below Q0 / QG on P5-P7 (fresh, point estimates): {wins}: "
          + ("CONFIRMED" if all(wins) else "FAILED" if not any(wins) else "PARTLY"))


if __name__ == "__main__":
    main()
