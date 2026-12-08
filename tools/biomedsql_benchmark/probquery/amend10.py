"""The readings of PROTOCOL.md, amendment 10 (Qwen3.6-27B, arm S3: SQL on
PostgreSQL + ProvSQL, strict harness; fresh and original question sets).
Written before any scored run.

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 python amend10.py [--dev]

Cells: ``results/qwen36-27b-s10-s3-<set>/S3.jsonl`` (set fresh or original;
a ``-rerun`` folder holds the questions rerun once after an infrastructure
failure, whose records replace the failed ones). ``--dev``: the dev
questions of the fresh set.

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%;
no answer wrong; 95% percentile intervals of 10,000 draws of the templates,
seed 5; a paired difference is the mean over the questions of both cells).
Declarative: ``classify_provsql.classify``; for the Datalog cells
``classify_queries.classify`` (amend8.load_cell). Measures M1-M6:
``classify_provsql.measures``; shares computed / plugged-in / hidden:
``classify_sql.classify`` (a re-execution of S1's final SQL on DuckDB; S3's
answer is its final query's output by construction).
"""

import argparse
import json
from collections import Counter

import numpy as np

import amend8
import classify_provsql
import classify_sql
from amend8 import RES, SET_NAME, load_set, paired
from amend9 import pair_levels
from score import LEVELS, correct

HARD = {"P4", "P5", "P6", "P7"}
MEASURES = ("M1_chars", "M2_lines", "M3_joins", "M4_subselects",
            "M5_aggregates", "M6_arithmetic")


def load_s3(st, dev=False):
    questions, gold = load_set(st)
    folder = f"qwen36-27b-s10-s3-{'fresh' if st == 'fresh' else 'original'}"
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
            # S3's answer is the final query's output: computed, unless typed
            r["share"] = ("none" if r["answer"] is None else
                          "plugged-in" if classify_provsql.literals_typed(
                              r.get("final_query") or "", text)
                          else "computed")
            recs[r["id"]] = r
    return recs


def load_s1(st, db, folder="qwen36-27b"):
    """Qwen's original S1 (SQL) run with its shares and measures."""
    questions, gold = load_set(st)
    path = RES / folder / "S1.jsonl"
    recs = {}
    for line in open(path):
        r = json.loads(line)
        text = questions[r["id"]]["question"]
        r["gold"] = gold[r["id"]]["gold"]
        r["correct"] = correct(r["level"], r["answer"], r["gold"])
        cls, _ = classify_sql.classify(r, text, db)
        r["share"] = classify_provsql.SHARE[cls]
        r["m"] = classify_provsql.measures(r.get("final_query"))
        r["calls"] = r["steps"]
        recs[r["id"]] = r
    return recs


def load_s2(folder):
    """Qwen's original S2 (Datalog) run, original set."""
    _, gold = load_set("orig")
    texts = {i: q["question"] for i, q in load_set("orig")[0].items()}
    import classify_queries

    recs = {}
    for line in open(RES / folder / "S2.jsonl"):
        r = json.loads(line)
        r["gold"] = gold[r["id"]]["gold"]
        r["correct"] = correct(r["level"], r["answer"], r["gold"])
        r["cls"] = classify_queries.classify(r, texts)
        r["declarative"] = r["cls"] == "declarative"
        r["calls"] = r["steps"]
        recs[r["id"]] = r
    return recs


def by_level(name, recs):
    row = []
    for lv in LEVELS:
        rs = [r for r in recs.values() if r["level"] == lv]
        row.append(f"{lv} {sum(r['correct'] for r in rs)}/{len(rs)}" if rs else f"{lv} -")
    n = len(recs)
    print(f"  {name:<22} " + "  ".join(row)
          + f"  all {sum(r['correct'] for r in recs.values())}/{n}")


def classes(name, recs, key="cls"):
    c = Counter(r[key] for r in recs.values())
    n = len(recs)
    print(f"  {name:<22} " + "  ".join(f"{k} {v} ({v / n:.0%})"
                                       for k, v in sorted(c.items())))


def measures_table(cells):
    print("\nM1-M6 of the final query (mean over answers with a final query; "
          "ours, PROTOCOL.md amendment 10)")
    print(f"  {'cell':<22}" + "".join(f"{m:>15}" for m in MEASURES))
    for name, recs in cells.items():
        ms = [r["m"] for r in recs.values() if r.get("m")]
        if not ms:
            continue
        print(f"  {name:<22}" + "".join(
            f"{np.mean([m[k] for m in ms]):>15.1f}" for k in MEASURES))
        for lv in LEVELS:
            ml = [r["m"] for r in recs.values() if r.get("m") and r["level"] == lv]
            if ml:
                print(f"    {lv:<20}" + "".join(
                    f"{np.mean([m[k] for m in ml]):>15.1f}" for k in MEASURES))


def effort(name, recs):
    ids = sorted(recs)
    model = np.array([recs[i]["usage"].get("model_seconds", np.nan) for i in ids])
    tool = np.array([recs[i]["tools"].get("seconds", np.nan) for i in ids])
    wall = np.array([recs[i]["seconds"] for i in ids])
    right = sum(recs[i]["correct"] for i in ids)
    print(f"  {name:<22} per answer: model {np.nanmean(model):.1f} s, tool "
          f"{np.nanmean(tool):.1f} s, agent {np.nanmean(model + tool):.1f} s, "
          f"wall {np.mean(wall):.1f} s; GPU (model) seconds per correct answer "
          f"{np.nansum(model) / max(right, 1):.1f} ({right} correct); calls "
          f"{np.mean([recs[i]['calls'] for i in ids]):.1f}")


def refusals(name, recs):
    print(f"\n  {name}: questions with a ProvSQL refusal or a timeout")
    for i, r in sorted(recs.items()):
        t = r.get("tools", {})
        if t.get("refused") or t.get("timeouts"):
            errs = [e["result"][:140].replace("\n", " ") for e in r["log"]
                    if e.get("result", "").startswith("Error:") and (
                        "took more than" in e["result"]
                        or classify_provsql_refusal(e["result"]))]
            print(f"    {i} ({r['level']}): refused {t.get('refused', 0)}, "
                  f"timeouts {t.get('timeouts', 0)}; final "
                  f"{'correct' if r['correct'] else 'wrong' if r['answer'] is not None else 'no answer'}"
                  f"{'; ' + r['error'][:80] if r.get('error') else ''}")
            for e in errs[:3]:
                print(f"       {e}")


def classify_provsql_refusal(text):
    from provsql_agent import _provsql_refusal

    return _provsql_refusal(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    if args.dev:
        recs = load_s3("fresh", dev=True)
        by_level("S3 fresh dev", recs)
        classes("S3 fresh dev", recs)
        return
    s3 = {st: load_s3(st) for st in ("fresh", "orig")}
    dl = {(arm, st): amend8.load_cell(f"qwen36-27b-g-{arm}-{st}", st)
          for arm in ("q0", "qg") for st in ("fresh", "orig")}
    from sql_agent import Database

    s1 = load_s1("orig", Database())
    s2 = load_s2("qwen36-27b")
    print("unchanged probabilities after every question:",
          all(r.get("probabilities_unchanged") for c in s3.values() for r in c.values()))

    print("\n1. Accuracy by level (correct / n)")
    by_level("S3 fresh", s3["fresh"])
    by_level("S3 original", s3["orig"])
    for (arm, st), recs in dl.items():
        by_level(f"{arm.upper()} {st}", recs)
    by_level("S1 original run", s1)
    by_level("S2 original run", s2)
    amend8.cell_table("Per cell (mean [95% CI over templates])",
                      {"S3 fresh": s3["fresh"], "S3 original": s3["orig"],
                       **{f"{a.upper()} {st}": r for (a, st), r in dl.items()},
                       "S2 original run": s2}, rng)

    print("\n2. Paired accuracy differences")
    for st, label in (("fresh", "fresh"), ("orig", "original")):
        for arm in ("qg", "q0"):
            print(f"\n S3 - {arm.upper()}, {label} set")
            paired(s3[st], dl[(arm, st)], "correct", rng, "all levels")
            pair_levels(s3[st], dl[(arm, st)], "correct", rng, HARD, "P4-P7")
            for lv in LEVELS:
                pair_levels(s3[st], dl[(arm, st)], "correct", rng, {lv}, lv)
    for name, other in (("original S2 (Datalog)", s2), ("original S1 (SQL)", s1)):
        print(f"\n S3 - {name}, original set")
        paired(s3["orig"], other, "correct", rng, "all levels")
        pair_levels(s3["orig"], other, "correct", rng, HARD, "P4-P7")
        for lv in LEVELS:
            pair_levels(s3["orig"], other, "correct", rng, {lv}, lv)

    print("\n3. Declarative share")
    for st in ("fresh", "orig"):
        classes(f"S3 {st}", s3[st])
        for arm in ("qg", "q0"):
            print(f"  S3 - {arm.upper()} {st}:", end="")
            paired(s3[st], dl[(arm, st)], "declarative", rng, "declarative share")
    print("  S3 - original S2:", end="")
    paired(s3["orig"], s2, "declarative", rng, "declarative share")

    print("\n4. Computed / plugged-in / hidden shares (S1: classify_sql re-execution)")
    for name, recs in (("S3 fresh", s3["fresh"]), ("S3 original", s3["orig"]),
                       ("S1 original run", s1)):
        classes(name, recs, "share")
    measures_table({"S3 fresh": s3["fresh"], "S3 original": s3["orig"],
                    "S1 original run": s1})
    for name, recs in (("QG fresh", dl[("qg", "fresh")]), ("Q0 fresh", dl[("q0", "fresh")]),
                       ("QG original", dl[("qg", "orig")]), ("Q0 original", dl[("q0", "orig")])):
        qs = [r.get("query_size") for r in recs.values() if r.get("query_size")]
        print(f"  {name:<22} M1 {np.mean([q['chars'] for q in qs]):.1f}  "
              f"M2 {np.mean([q['lines'] for q in qs]):.1f} (Datalog: M1, M2 only)")

    print("\n5. Time and GPU cost")
    for name, recs in (("S3 fresh", s3["fresh"]), ("S3 original", s3["orig"]),
                       ("QG fresh", dl[("qg", "fresh")]), ("Q0 fresh", dl[("q0", "fresh")]),
                       ("QG original", dl[("qg", "orig")]), ("Q0 original", dl[("q0", "orig")])):
        effort(name, recs)

    print("\n6. Refusals and timeouts")
    for st in ("fresh", "orig"):
        refusals(f"S3 {st}", s3[st])


if __name__ == "__main__":
    main()
