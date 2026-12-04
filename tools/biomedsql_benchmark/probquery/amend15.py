"""The readings of PROTOCOL.md, amendment 15: Sonnet 5.5 (Anthropic API,
``PQ_PROVIDER=anthropic``) on the SQL arm S1, the explicit SQL arm S1E
(amendment 9) and the ProvSQL arm S3 (amendment 10, strict harness), fresh
(primary) and original (secondary) sets, against the Sonnet cells that exist.
Written before any scored run; a copy of amend14.py's readings with Sonnet's
cells (amend14.py itself is not changed).

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 --with radon --with psutil python amend15.py [--dev | --pre]

``--pre``: load the comparators, print their accuracy once and write
``results/amend15_numbers.json`` (before any model call of this amendment).
``--dev``: the 44 fresh dev questions of the three arms, and the cost check
of the amendment (stop if a cell's estimated bill per question is above
twice the registered estimate).

Cells: ``results/sonnet55-anthropic-<arm>-<set>/`` (arm s1, s1e, s3; set
fresh or original; ``S1.jsonl`` for s1 and s1e, ``S3.jsonl`` for s3; a
``-rerun`` folder holds the questions rerun once after an infrastructure
failure, whose records replace the failed ones).

Same-model comparators (Sonnet 5.5 through OpenRouter): original set: S0, S1
and S2 (``results/S{0,1,2}.jsonl``, the 27 Nov engine), S2 run A
(``sonnet-master``) and run B (``sonnet-guidance``), S4 run A and run B
(``sonnet-s4a-original``, ``sonnet-s4b-original``); fresh set: S4 run B
(``sonnet-s4b-fresh``) only. There is no Sonnet S0, S2, Q0 or QG cell on the
fresh set: those comparisons are missing, not replaced.

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%; no
answer wrong; 95% percentile intervals of 10,000 draws of the templates, seed
5; a paired difference is the mean over the questions common to both cells).
"""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

import amend8
import amend10
import amend11
import amend13
import amend14
import classify_provsql
from amend8 import RES, SET_NAME, load_cell, load_set, mean_ci, paired
from amend9 import load_sql, pair_levels
from score import LEVELS, correct
from sql_agent import Database

T = "sonnet55-anthropic-"
HARD = {"P4", "P5", "P6", "P7"}
P567 = {"P5", "P6", "P7"}
SETN = {"fresh": "fresh", "orig": "original"}

# The registered estimate (USD per question, after prompt caching; PROTOCOL.md,
# amendment 15) and the per-cell caps (USD, tokens at list price).
ESTIMATE_LIST = {"s1": {"orig": 0.031, "fresh": 0.035},
                 "s1e": {"orig": 0.047, "fresh": 0.051},
                 "s3": {"orig": 0.037, "fresh": 0.036}}
CACHED_SHARE_OF_LIST = 0.37     # the OpenRouter runs' bill over list price
CAPS = {"s1": 10.0, "s1e": 15.0, "s3": 12.0, "dev total": 10.0}
# Price of Sonnet 5.5 on the Anthropic API, USD per million tokens: input,
# cache read, cache write (5 minutes), output.
BILL = {"input": 2.0, "cache_read": 0.10, "cache_write": 2.50, "output": 10.0}


def bill(usage):
    """The bill of a record's calls, with the cache's prices."""
    cached = usage.get("cached", 0)
    write = usage.get("cache_write", 0)
    fresh_in = usage["input"] - cached - write
    return (fresh_in * BILL["input"] + cached * BILL["cache_read"]
            + write * BILL["cache_write"] + usage["output"] * BILL["output"]) / 1e6


def load_sql_cell(arm, st, db, dev=False):
    recs = load_sql(f"{T}{arm}-{SETN[st]}", st, db, dev)
    amend14.sql_shares(recs)
    return recs


def load_s3(st, dev=False):
    """amend14.load_s3 on this amendment's folders."""
    questions, gold = load_set(st)
    recs = {}
    for suffix in ("", "-rerun"):
        path = RES / f"{T}s3-{SETN[st]}{suffix}" / ("dev" if dev else "") / "S3.jsonl"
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


def comparators(st, db):
    """{label: recs}: the Sonnet cells that exist on set *st*, besides this
    amendment's own S1 and S1E."""
    c = {}
    if st == "fresh":
        c["S4 (run B)"] = amend11.load("sonnet-s4b-fresh", "S4", st)
        return c
    c["S1 (old)"] = load_sql("", "orig", db)
    amend14.sql_shares(c["S1 (old)"])
    c["S0"] = amend13.load_plain("S0", "", "orig")
    c["S2"] = load_cell("", "orig")
    c["S2 run A"] = load_cell("sonnet-master", "orig")
    c["S2 run B"] = load_cell("sonnet-guidance", "orig")
    c["S4 (run A)"] = amend11.load("sonnet-s4a-original", "S4", st)
    c["S4 (run B)"] = amend11.load("sonnet-s4b-original", "S4", st)
    return c


MISSING = ("no Sonnet S0, S2, Q0 or QG cell on the fresh set: S3 - S0/S2/Q0/QG "
           "and S1E - Q0/QG are read on the original set only (against S2, "
           "run A and run B); amendment 9's prediction 4 (fresh, against Q0 "
           "and QG) cannot be tested on Sonnet")


def mark(recs):
    amend14.mark_verif(recs)


def amend9_readings(tag, s1, s1e, rng):
    """Amendment 9's readings (amend9.readings), S1E - S1."""
    import amend9
    return amend9.readings(tag, s1, s1e, rng)


def amend9_predictions(pf, s1e_fresh):
    print("\n" + "=" * 60 + "\nAMENDMENT 9's PREDICTIONS on Sonnet 5.5 "
          "(criteria in PROTOCOL.md, amendment 9)")
    m, lo, hi = pf["selfc"]
    v1 = ("CONFIRMED" if m >= 0.30 and lo > 0 else
          "FAILED" if m <= 0 else "NOT SHOWN")
    print(f"1. self-contained share S1E - S1 (fresh) = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]: {v1}")
    ma, loa, hia = pf["correct47"]
    ms = pf["selfc47"][0]
    v2 = "CONFIRMED" if ma < ms else "FAILED"
    print(f"2. P4-P7: accuracy diff {ma:+.3f} [{loa:+.3f}, {hia:+.3f}], "
          f"self-contained diff {ms:+.3f}: " + v2
          + (" (accuracy falls)" if ma < 0 else " (accuracy does not fall)"))
    lines = {}
    for lv in LEVELS:
        v = [r["qlines"] for r in s1e_fresh.values()
             if r["level"] == lv and np.isfinite(r["qlines"])]
        lines[lv] = np.mean(v) if v else np.nan
    lv_means = np.array([lines[lv] for lv in LEVELS])
    ok = np.isfinite(lv_means)
    rank = lambda x: np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(lv_means[ok]), rank(np.arange(7)[ok]))[0, 1]
    hard = np.nanmean([r["qlines"] for r in s1e_fresh.values() if r["level"] in HARD])
    easy = np.nanmean([r["qlines"] for r in s1e_fresh.values()
                       if r["level"] in ("P1", "P2")])
    v3 = ("CONFIRMED" if hard / easy >= 2 and rho >= 0.7 else
          "FAILED" if hard / easy < 1.5 or rho < 0.3 else "NOT SHOWN")
    print(f"3. S1E lines (fresh) P4-P7 / P1-P2 = {hard / easy:.2f}, Spearman "
          f"with level {rho:.2f}: " + v3)
    print(f"4. S1E below Q0 and QG on P5-P7 (fresh): NOT TESTABLE ({MISSING}); "
          "the original-set substitute is printed in section B.")
    return {"1": [v1, m, lo, hi], "2": [v2, ma, loa, hia, ms],
            "3": [v3, hard / easy, rho], "4": ["NOT TESTABLE"]}


def numbers(db):
    """The comparators' accuracies and the frozen files' hashes, before any
    model call of this amendment."""
    out = {"estimate_usd_per_question_list": ESTIMATE_LIST,
           "cached_share_of_list": CACHED_SHARE_OF_LIST,
           "caps_usd_list": CAPS, "bill_usd_per_mtok": BILL,
           "missing": MISSING, "comparators": {}, "sha256": {}}
    for st in ("fresh", "orig"):
        for k, recs in comparators(st, db).items():
            ids = sorted(recs)
            out["comparators"][f"{k} {SETN[st]}"] = {
                "n": len(ids),
                "correct": int(sum(recs[i]["correct"] for i in ids)),
                "accuracy": round(float(np.mean([recs[i]["correct"] for i in ids])), 4),
            }
    for f in ("sql_agent.py", "provsql_agent.py", "run.py", "arms.py",
              "classify_sql.py", "classify_provsql.py", "classify_queries.py",
              "s10_devcheck.py", "score.py", "questions.json",
              "questions_fresh.json", "gold.json", "gold_fresh.json",
              "results/prompts/s1_system_prompt.txt",
              "results/prompts/s1e_system_prompt.txt",
              "results/prompts/s1e_rule.txt",
              "results/prompts/s3_system_prompt.txt",
              "../scaling/provsql_server.py"):
        out["sha256"][f] = hashlib.sha256((amend8.HERE / f).read_bytes()).hexdigest()
    path = RES / "amend15_numbers.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["comparators"], indent=1))
    print("written", path)


def cost_table(cells, dev):
    print("\nSpend (tokens at list price; estimated bill with the cache's prices)")
    print(f"{'cell':<20}{'n':>5}{'list $':>9}{'bill $':>9}{'$/q list':>10}"
          f"{'$/q bill':>10}{'cached':>8}{'est. bill/q':>12}{'ratio':>7}")
    worst = 0.0
    for (arm, st), recs in cells.items():
        if not recs:
            continue
        n = len(recs)
        lst = sum(r["usage"]["list_cost"] for r in recs.values())
        bl = sum(bill(r["usage"]) for r in recs.values())
        inp = sum(r["usage"]["input"] for r in recs.values())
        cached = sum(r["usage"].get("cached", 0) for r in recs.values())
        est = ESTIMATE_LIST[arm][st] * CACHED_SHARE_OF_LIST
        ratio = bl / n / est
        worst = max(worst, ratio)
        print(f"{arm + ' ' + SETN[st] + (' dev' if dev else ''):<20}{n:>5}{lst:>9.2f}"
              f"{bl:>9.2f}{lst / n:>10.4f}{bl / n:>10.4f}{cached / max(inp, 1):>8.0%}"
              f"{est:>12.4f}{ratio:>7.2f}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--pre", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    db = Database()
    if args.pre:
        numbers(db)
        return
    if args.dev:
        cells = {("s1", "fresh"): load_sql_cell("s1", "fresh", db, True),
                 ("s1e", "fresh"): load_sql_cell("s1e", "fresh", db, True),
                 ("s3", "fresh"): load_s3("fresh", True)}
        for (arm, st), recs in cells.items():
            amend10.by_level(f"{arm.upper()} fresh dev (Sonnet 5.5)", recs)
            amend10.classes(f"{arm.upper()} fresh dev", recs)
            amend10.effort(f"{arm.upper()} fresh dev", recs)
            print("  errors:", Counter(r["error"][:40] for r in recs.values()
                                       if r["error"]))
        amend10.refusals("S3 fresh dev", cells[("s3", "fresh")])
        worst = cost_table(cells, True)
        print(f"\ncost check: worst ratio of bill per question to the estimate "
              f"{worst:.2f} -> " + ("STOP: above 2x, report before the scored "
                                     "cells" if worst > 2 else "under 2x"))
        return

    s1 = {st: load_sql_cell("s1", st, db) for st in ("fresh", "orig")}
    s1e = {st: load_sql_cell("s1e", st, db) for st in ("fresh", "orig")}
    s3 = {st: load_s3(st) for st in ("fresh", "orig")}
    cmp_ = {st: comparators(st, db) for st in ("fresh", "orig")}
    for st in ("fresh", "orig"):
        for recs in (s1[st], s1e[st], s3[st], *cmp_[st].values()):
            mark(recs)
    found = {"cells": {}, "s3_minus": {}}
    crng = np.random.default_rng(5)     # its own draws: the readings' are unchanged
    for st in ("fresh", "orig"):
        for name, recs in (("S1", s1[st]), ("S1E", s1e[st]), ("S3", s3[st])):
            ids = sorted(recs)
            found["cells"][f"{name} {SETN[st]}"] = {
                "n": len(ids), "correct": int(sum(recs[i]["correct"] for i in ids)),
                "accuracy": mean_ci({i: float(recs[i]["correct"]) for i in ids}, ids, recs, crng),
                "verifiable": mean_ci({i: float(recs[i]["verif"]) for i in ids}, ids, recs, crng),
                "list_usd": sum(recs[i]["usage"]["list_cost"] for i in ids),
                "bill_usd": sum(bill(recs[i]["usage"]) for i in ids)}
    print("records: " + "; ".join(
        f"{st}: S1 {len(s1[st])}, S1E {len(s1e[st])}, S3 {len(s3[st])}"
        for st in ("fresh", "orig")))
    print("comparators: " + "; ".join(
        f"{st}: " + ", ".join(f"{k} {len(v)}" for k, v in cmp_[st].items())
        for st in cmp_))
    print("missing:", MISSING)
    print("unchanged probabilities after every S3 question:",
          all(r.get("probabilities_unchanged") for c in s3.values() for r in c.values()))
    cost_table({(a, st): c[st] for a, c in (("s1", s1), ("s1e", s1e), ("s3", s3))
                for st in ("fresh", "orig")}, False)
    for st in ("fresh", "orig"):
        for name, c in (("S1", s1), ("S1E", s1e), ("S3", s3)):
            u = [r["usage"] for r in c[st].values()]
            print(f"  {name} {SETN[st]}: truncated {sum(x['truncated'] for x in u)}, "
                  f"retries {Counter(s for x in u for s in x['retries'])}, "
                  f"errors {Counter(r['error'][:40] for r in c[st].values() if r['error'])}")

    # A. Amendment 9: S1E - S1 on Sonnet.
    print("\n" + "=" * 60 + "\nA. AMENDMENT 9 on Sonnet 5.5: S1E - S1")
    import amend9
    amend9.table("Per cell (mean [95% CI over templates])",
                 {"S1 fresh": s1["fresh"], "S1E fresh": s1e["fresh"],
                  "S1 original": s1["orig"], "S1E original": s1e["orig"],
                  "S1 old (orig)": cmp_["orig"]["S1 (old)"]}, rng)
    amend9.per_level({"S1 fresh": s1["fresh"], "S1E fresh": s1e["fresh"],
                      "S1 original": s1["orig"], "S1E original": s1e["orig"]})
    print("\nS1E final queries by level, mean lines:")
    for st in ("fresh", "orig"):
        means = []
        for lv in LEVELS:
            v = [r["qlines"] for r in s1e[st].values()
                 if r["level"] == lv and np.isfinite(r["qlines"])]
            means.append(np.mean(v) if v else np.nan)
        print(f"  S1E {SETN[st]}: " + "  ".join(f"{lv} {m:.1f}" for lv, m in zip(LEVELS, means)))
    print("\nTyped-constants detail (non-integer = a typed probability):")
    for name, recs in (("S1 fresh", s1["fresh"]), ("S1E fresh", s1e["fresh"]),
                       ("S1 original", s1["orig"]), ("S1E original", s1e["orig"])):
        kinds = Counter(r["detail"].split(":")[0] for r in recs.values()
                        if r["cls"] == "typed constants")
        print(f"  {name:<16} {dict(kinds)}")
    print("\nPRIMARY (fresh)")
    pf = amend9.readings("fresh", s1["fresh"], s1e["fresh"], rng)
    print("\nSECONDARY (original)")
    po = amend9.readings("original", s1["orig"], s1e["orig"], rng)
    found["s1e_minus_s1"] = {"fresh": pf, "original": po}
    print("\nS1 (this run) - S1 old run (OpenRouter), original set")
    paired(s1["orig"], cmp_["orig"]["S1 (old)"], "correct", rng, "accuracy")
    paired(s1["orig"], cmp_["orig"]["S1 (old)"], "selfc", rng, "self-contained share")
    found["amend9_predictions"] = amend9_predictions(pf, s1e["fresh"])

    # B. S1E against the Datalog arms: original set only (run A, run B, S2).
    print("\n" + "=" * 60 + "\nB. S1E against Sonnet's Datalog cells, original set "
          "(no fresh Datalog cell; NOT the same check)")
    for k in ("S2", "S2 run A", "S2 run B"):
        d = cmp_["orig"][k]
        print(f"\n S1E - {k}, original")
        paired(s1e["orig"], d, "correct", rng, "accuracy, all levels")
        pair_levels(s1e["orig"], d, "correct", rng, P567, "accuracy P5-P7")
        paired(s1e["orig"], d, "verif", rng, "verifiable share")
        sel = lambda r: [x["correct"] for x in r.values() if x["level"] in P567]
        print(f"  P5-P7 point estimates: S1E {np.mean(sel(s1e['orig'])):.3f}, "
              f"{k} {np.mean(sel(d)):.3f}")

    # C. Amendments 10 and 14: S3.
    print("\n" + "=" * 60 + "\nC. AMENDMENTS 10 and 14 on Sonnet 5.5: S3")
    print("\n1. Accuracy by level (correct / n)")
    for st, label in (("fresh", "fresh (primary)"), ("orig", "original (secondary)")):
        print(f"\n {label}")
        cells = {"S3": s3[st], "S1": s1[st], "S1E": s1e[st], **cmp_[st]}
        for k, recs in cells.items():
            amend10.by_level(k, recs)
        amend14.cell_table(f"Per cell, {label} (mean [95% CI over templates])",
                           cells, rng)
    print("\n2. Paired accuracy differences, S3 - comparator, same model")
    for st in ("fresh", "orig"):
        for k, other in {"S1": s1[st], "S1E": s1e[st], **cmp_[st]}.items():
            print(f"\n S3 - {k}, {SETN[st]} set")
            found["s3_minus"][f"{k} {SETN[st]} accuracy"] = paired(
                s3[st], other, "correct", rng, "all levels")
            pair_levels(s3[st], other, "correct", rng, HARD, "P4-P7")
            pair_levels(s3[st], other, "correct", rng, P567, "P5-P7")
            for lv in LEVELS:
                pair_levels(s3[st], other, "correct", rng, {lv}, lv)
    print("\n3. Verifiable share (S3 declarative, registered classifier; S1, S1E "
          "self-contained; S2, run A, run B declarative: the checks differ)")
    for st in ("fresh", "orig"):
        amend10.classes(f"S3 {SETN[st]}", s3[st])
        for k, other in {"S1": s1[st], "S1E": s1e[st], **cmp_[st]}.items():
            if not other or not all("verif" in r for r in other.values()):
                continue
            print(f"  S3 - {k} {SETN[st]}:", end="")
            found["s3_minus"][f"{k} {SETN[st]} verifiable"] = paired(
                s3[st], other, "verif", rng, "verifiable share")
            print(f"  S3 - {k} {SETN[st]} P4-P7:", end="")
            pair_levels(s3[st], other, "verif", rng, HARD, "verifiable share")
    print("\n4. Computed / plugged-in / hidden shares; M1-M6 (ours, amendment 10)")
    for st in ("fresh", "orig"):
        cells = {f"S3 {SETN[st]}": s3[st], f"S1 {SETN[st]}": s1[st],
                 f"S1E {SETN[st]}": s1e[st]}
        for k, recs in cells.items():
            amend10.classes(k, recs, "share")
        amend10.measures_table(cells)
        if st == "orig":
            for k in ("S2", "S2 run A", "S2 run B"):
                qs = [r.get("query_size") for r in cmp_[st][k].values() if r.get("query_size")]
                print(f"  {k + ' original':<22} M1 {np.mean([q['chars'] for q in qs]):.1f}  "
                      f"M2 {np.mean([q['lines'] for q in qs]):.1f} (Datalog: M1, M2 only)")
    print("\n5. Time per answer and model calls")
    for st in ("fresh", "orig"):
        for k, recs in (("S3", s3[st]), ("S1", s1[st]), ("S1E", s1e[st])):
            amend10.effort(f"{k} {SETN[st]}", recs)
    print("\n6. Refusals and timeouts")
    for st in ("fresh", "orig"):
        amend10.refusals(f"S3 {SETN[st]}", s3[st])
    handcheck(s3)
    print("\n8b. POST HOC: declarative share with the alias 'AS prob' not counted "
          "as a read of the column prob (amendment 14's variant), beside the "
          "registered one")
    for st in ("fresh", "orig"):
        texts = {i: q["question"] for i, q in load_set(st)[0].items()}
        v = amend14.alias_variant(s3[st], texts)
        n = len(v) or 1
        nd = sum(r["declarative"] for r in v.values())
        print(f"  S3 {SETN[st]}: declarative {nd} ({nd / n:.0%}) against "
              f"{sum(r['declarative'] for r in s3[st].values())} registered; "
              f"records with the alias "
              f"{sum(bool(amend14.ALIAS.search(r.get('final_query') or '')) for r in s3[st].values())}")
        for k, other in {"S1E": s1e[st], **{x: cmp_[st][x] for x in
                                            ("S2", "S2 run A", "S2 run B")
                                            if x in cmp_[st]}}.items():
            print(f"  S3(variant) - {k} {SETN[st]}:", end="")
            paired(v, other, "verif", rng, "verifiable share")
    # The readings, beside the pre-run numbers (output only).
    path = RES / "amend15_numbers.json"
    numbers_ = json.loads(path.read_text())
    numbers_["results"] = found
    path.write_text(json.dumps(numbers_, indent=1, default=float) + "\n")


HAND_SEED = 20261202
# Classes assigned by hand to the 20 answers drawn below (seed 20261202, over
# the answered records of both S3 cells, sorted by (cell, id)), before the
# script's classes for them are printed. Filled after the run, by reading
# each question and final query: 18 declarative; two (fresh P3a-5, original
# P5a-0) return the probability and a literal 1 after it, which the strict
# harness reads as the answer (the last numeric value of the row): the answer
# is not the probability function's value, labelled hand-coded.
HAND = {("fresh", "P1a-0"): "declarative", ("fresh", "P2a-2"): "declarative",
        ("fresh", "P2c-2"): "declarative", ("fresh", "P3a-5"): "hand-coded",
        ("fresh", "P3b-1"): "declarative", ("fresh", "P3b-5"): "declarative",
        ("fresh", "P5a-1"): "declarative", ("fresh", "P5d-4"): "declarative",
        ("fresh", "P7a-5"): "declarative", ("fresh", "P7c-2"): "declarative",
        ("fresh", "P7c-5"): "declarative", ("original", "P1b-5"): "declarative",
        ("original", "P3c-1"): "declarative", ("original", "P3c-2"): "declarative",
        ("original", "P4b-4"): "declarative", ("original", "P5a-0"): "hand-coded",
        ("original", "P5c-4"): "declarative", ("original", "P6a-0"): "declarative",
        ("original", "P6a-1"): "declarative", ("original", "P7b-0"): "declarative"}


def handcheck(s3):
    items = sorted((cell, i) for cell, recs in (("fresh", s3["fresh"]),
                                                ("original", s3["orig"]))
                   for i, r in recs.items() if r["answer"] is not None)
    if len(items) < 20:
        return
    idx = sorted(np.random.default_rng(HAND_SEED).choice(len(items), 20,
                                                         replace=False))
    drawn = [items[k] for k in idx]
    print("\n8a. Hand check of 20 S3 answers (seed 20261202)")
    if not HAND:
        print("  drawn (classify by hand before reading the script's classes):",
              drawn)
        return
    assert set(drawn) == set(HAND), "the draw differs from the recorded one"
    agree = 0
    for cell, i in drawn:
        r = s3["fresh" if cell == "fresh" else "orig"][i]
        ok = r["cls"] == HAND[(cell, i)]
        agree += ok
        if not ok:
            print(f"  {cell} {i}: hand {HAND[(cell, i)]}, script {r['cls']} "
                  f"(alias 'AS prob': {bool(amend14.ALIAS.search(r['final_query'] or ''))})")
    print(f"  agreement {agree}/20")


if __name__ == "__main__":
    main()
