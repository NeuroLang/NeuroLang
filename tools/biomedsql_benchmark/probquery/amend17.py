"""The readings of PROTOCOL.md, amendment 17: Sonnet 5.5 (Anthropic API,
``PQ_PROVIDER=anthropic``) on the NeuroLang arms Q0 (no benchmark guidance)
and QG (``PQ_GUIDANCE=v3 PQ_INSPECT=1``), fresh (primary) and original
(secondary) sets, on the NeuroLang build ``e3ff28833`` as amendments 12 and
13. Written before any scored run; it reads amend8, amend9, amend11, amend12,
amend13, amend14 and amend15 (none is changed).

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 --with radon --with psutil python amend17.py [--dev | --pre]

``--pre``: load every comparator, print their accuracy once, compute the
estimate of the spend from the existing records (``estimates``) and write
``results/amend17_numbers.json`` (before any model call of this amendment).
``--dev``: the 44 fresh dev questions of Q0 and QG, and the cost check of
the amendment (stop if a cell's estimated bill per question is above twice
the registered estimate). Without a flag: the scored readings; they are
written beside the pre-run numbers (output only).

Cells: ``results/sonnet55-anthropic-a17-<arm>-<set>/S2.jsonl`` (arm q0, qg;
set fresh or original; a ``-rerun`` folder holds the questions rerun once
after an infrastructure failure, whose records replace the failed ones).
Same-model comparators: Amendment 15's S1, S1E, S3 (fresh and original,
``sonnet55-anthropic-<arm>-<set>``); Sonnet's older NeuroLang cells
(OpenRouter, original set only, replicates, no prediction): the original S2
(``results/S2.jsonl``), run A (``sonnet-master``), run B
(``sonnet-guidance``), run D (``sonnet-inspect``, 15 questions).
Exploratory: qwen-3.8-27b's cells of amendments 12, 13, 14 and 11.

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%; no
answer wrong); every interval is the 95% percentile of 10,000 draws of the
templates with the generator reseeded with 5 for each interval
(``amend11.ci``); a paired difference is the mean over the questions common
to both cells; McNemar is exact (``amend11.mcnemar``).
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter

import numpy as np

import amend8
import amend9
import amend11
import amend12
import amend14
import amend15
from amend8 import RES, load_cell
from score import LEVELS
from sql_agent import Database

T = "sonnet55-anthropic-"
A17 = T + "a17-"
QT = "qwen38-27b-ilaas-"
SETN = {"fresh": "fresh", "orig": "original"}
SETS = ("fresh", "orig")
HARD = {"P4", "P5", "P6", "P7"}
P567 = {"P5", "P6", "P7"}
DL = ("q0", "qg")
NAMES = {"q0": "Q0", "qg": "QG", "s1": "S1", "s1e": "S1E", "s3": "S3"}
# Sonnet's older NeuroLang cells: label -> (folder, what it is)
OLD = {"S2 (original)": ("", "the first run, 25 Nov, before the lifting fixes #1414-#1418; "
                             "no benchmark guidance"),
       "S2 run A": ("sonnet-master", "amendment 5, master b89d83164 (#1414-#1418), "
                                     "no benchmark guidance"),
       "S2 run B": ("sonnet-guidance", "amendment 5, master 07793ce14 (EXPECT), "
                                       "PQ_GUIDANCE=v2"),
       "S2 run D": ("sonnet-inspect", "amendment 7, master 07793ce14, PQ_GUIDANCE=v2 "
                                      "PQ_INSPECT=1, the 15 questions of run B's refusals")}
NUMBERS = RES / "amend17_numbers.json"
PROMPTS = RES / "prompts"
CAP_FACTOR = 1.5            # per-cell cap = this x the estimate at list price, up to 0.5 USD
BILL = amend15.BILL


# ---------------------------------------------------------------- loading
def load_dl(arm, st, dev=False):
    """One Datalog cell of this amendment."""
    recs = load_cell(f"{A17}{arm}-{SETN[st]}", st, dev)
    prep(recs)
    return recs


def prep(recs):
    for r in recs.values():
        r["verif"] = r["declarative"]
        qs = r.get("query_size") or {}
        r["qlines"] = qs.get("lines", np.nan)
        r["failed"] = (r.get("tools") or {}).get("failed", 0)
        r.setdefault("calls", r["steps"])


def old_cells():
    out = {}
    for label, (folder, _) in OLD.items():
        out[label] = load_cell(folder, "orig")
        prep(out[label])
    return out


def sonnet_sql(db):
    """Amendment 15's cells: {arm: {set: recs}}."""
    cells = {"s1": {}, "s1e": {}, "s3": {}}
    for st in SETS:
        for arm in ("s1", "s1e"):
            cells[arm][st] = amend15.load_sql_cell(arm, st, db)
        cells["s3"][st] = amend15.load_s3(st)
    return cells


def qwen_cells(db):
    """qwen-3.8-27b's cells (amendments 12, 11, 14), by set, for the
    exploratory reading."""
    out = {a: {} for a in ("q0", "qg", "s1", "s1e", "s3")}
    for st in SETS:
        for a in ("q0", "qg", "s1", "s1e"):
            out[a][st] = amend12.load(a, SETN[st], db)
        out["s3"][st] = amend14.load_s3(st)
    return out


# ------------------------------------------------------------- statistics
def ci(values, ids, recs):
    return amend11.ci(values, ids, recs)        # reseeded with 5 each time


def cell_stat(recs, key):
    ids = sorted(recs)
    return ci({i: float(recs[i][key]) for i in ids}, ids, recs)


def pair(a, b, key, label, levels=None, mc=False):
    """Paired difference a - b of *key* over the questions of both cells
    (restricted to *levels*), interval resampling templates; exact McNemar
    for accuracy. Returns (diff, lo, hi) or None."""
    if levels is not None:
        a = {i: r for i, r in a.items() if r["level"] in levels}
        b = {i: r for i, r in b.items() if r["level"] in levels}
    ids = sorted(set(a) & set(b))
    if not ids:
        print(f"  {label}: no common questions")
        return None
    v = {i: float(a[i][key]) - float(b[i][key]) for i in ids}
    m, lo, hi = ci(v, ids, a)
    out = f"  {label}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] on {len(ids)} questions " \
          f"({sum(x > 0 for x in v.values())} better, {sum(x < 0 for x in v.values())} worse)"
    if mc:
        x, y, p = amend11.mcnemar(a, b, ids)
        out += f"; McNemar {x}/{y} p={p:.3g}"
    print(out)
    return m, lo, hi


def pair_block(a, b, st):
    """All the paired readings of cell a - cell b on one set."""
    r = {}
    r["acc"] = pair(a, b, "correct", "accuracy, all levels", mc=True)
    r["acc47"] = pair(a, b, "correct", "accuracy P4-P7", HARD, mc=True)
    r["acc567"] = pair(a, b, "correct", "accuracy P5-P7", P567, mc=True)
    for lv in LEVELS:
        pair(a, b, "correct", f"accuracy {lv}", {lv})
    r["verif"] = pair(a, b, "verif", "verifiable share, all levels")
    r["verif47"] = pair(a, b, "verif", "verifiable share P4-P7", HARD)
    return r


# --------------------------------------------------------- cost and bill
def bill_of(recs):
    return sum(amend15.bill(r["usage"]) for r in recs.values())


def estimates(a15cells):
    """The registered estimate of the spend, from files only.

    Per question, original set (the fresh set is taken equal: the qwen
    cells give 0.98 for input and 0.86 for output on Q0, 0.91 and 0.93 on QG,
    so equal is the conservative choice): Sonnet's run A (Q0) and run B (QG)
    on OpenRouter, input and output tokens per question and calls (steps);
    the system prompt of Q0 / QG is longer than the old one by the
    difference of the token counts of ``results/prompts/tokens_s12.txt`` and
    ``tokens_s13.txt`` (qwen-3.8-27b's server counts), added to every call.
    Run B's guidance (v2) is already in its prompt, so QG's addition is
    overstated. Price: ``arms.PRICE`` at list (2 / 10 USD per Mtok, cache
    included at the input price); the bill with Amendment 15's prices and the
    cache shares of Amendment 15's S1E cells (calls per question closest to
    the Datalog arm's), the write share doubled for the upper bill.
    The low variant scales run A's tokens by the qwen-3.8-27b ratios of the
    same arm on the same set (Q0 / S2-orig for Q0; QG / Q0 for QG).
    """
    tok = {}
    for f in ("tokens_s12.txt", "tokens_s13.txt"):
        for line in (PROMPTS / f).read_text().splitlines():
            m = re.match(r"(\w+)_system_prompt\.txt\s+\d+\s+(\d+)", line)
            if m:
                tok[m.group(1)] = int(m.group(2))
    old = {"q0": load_cell("sonnet-master", "orig"),
           "qg": load_cell("sonnet-guidance", "orig")}

    def per_q(recs):
        n = len(recs)
        u = [r["usage"] for r in recs.values()]
        return {"n": n, "input": sum(x["input"] for x in u) / n,
                "output": sum(x["output"] for x in u) / n,
                "calls": sum(r["steps"] for r in recs.values()) / n}

    def qwen_q(folders):
        recs = {}
        for f in folders:
            recs.update(load_cell(f, "orig"))
        return per_q(recs)

    qw = {"s2orig": qwen_q([QT + "s2orig-original", QT + "s2orig-original-r"]),
          "q0": qwen_q([QT + "q0-original"]),
          "qg": qwen_q([QT + "qg-original", QT + "qg-original-r"])}
    # Amendment 15's cache shares (S1E, both sets) and the route check (S1).
    s1e = [r["usage"] for st in SETS for r in a15cells["s1e"][st].values()]
    tot = sum(u["input"] for u in s1e)
    share = {"cache_read": sum(u.get("cached", 0) for u in s1e) / tot,
             "cache_write": sum(u.get("cache_write", 0) for u in s1e) / tot}
    share["uncached"] = 1 - share["cache_read"] - share["cache_write"]
    old_s1 = per_q(load_s1_old())
    new_s1 = per_q({**a15cells["s1"]["orig"]})
    out = {"tokens_prompt_qwen": tok, "sonnet_old_per_question": {
               k: per_q(v) for k, v in old.items()},
           "qwen_per_question_original": qw, "cache_shares_a15_s1e": share,
           "route_check_s1_original_new_over_old": {
               "input": new_s1["input"] / old_s1["input"],
               "output": new_s1["output"] / old_s1["output"]},
           "per_question": {}, "cells": {}}
    delta = {"q0": tok["q0"] - tok["s2orig"], "qg": tok["qg"] - tok["s2orig"]}
    ratio = {"q0": (qw["q0"]["input"] / qw["s2orig"]["input"],
                    qw["q0"]["output"] / qw["s2orig"]["output"]),
             "qg": (qw["qg"]["input"] / qw["q0"]["input"],
                    qw["qg"]["output"] / qw["q0"]["output"])}
    for arm in DL:
        o = out["sonnet_old_per_question"][arm]
        inp = o["input"] + delta[arm] * o["calls"]
        outp = o["output"]
        lst = (inp * amend15.BILL["input"] + outp * BILL["output"]) / 1e6
        run_a = out["sonnet_old_per_question"]["q0"]
        base_in, base_out = (run_a["input"], run_a["output"])
        low_in = base_in * ratio["q0"][0] * (ratio["qg"][0] if arm == "qg" else 1)
        low_out = base_out * ratio["q0"][1] * (ratio["qg"][1] if arm == "qg" else 1)
        low = (low_in * BILL["input"] + low_out * BILL["output"]) / 1e6

        def billed(w_mult):
            w = share["cache_write"] * w_mult
            r = share["cache_read"]
            return (inp * ((1 - r - w) * BILL["input"] + r * BILL["cache_read"]
                           + w * BILL["cache_write"]) + outp * BILL["output"]) / 1e6
        out["per_question"][arm] = {
            "input_tokens": inp, "output_tokens": outp, "calls": o["calls"],
            "list_usd": lst, "list_usd_low_variant": low,
            "bill_usd": billed(1), "bill_usd_write_share_x2": billed(2),
            "list_usd_no_cache_equal_to_list": lst}
    n = {"fresh": 136, "orig": 143, "dev": 44}
    total = {"list": 0.0, "bill": 0.0, "bill_x2": 0.0, "low": 0.0, "caps": 0.0}
    for arm in DL:
        pq = out["per_question"][arm]
        for st in ("fresh", "orig", "dev"):
            cap = math.ceil(CAP_FACTOR * pq["list_usd"] * n[st] * 2) / 2
            out["cells"][f"{arm} {st}"] = {
                "n": n[st], "list_usd": pq["list_usd"] * n[st],
                "list_usd_low_variant": pq["list_usd_low_variant"] * n[st],
                "bill_usd": pq["bill_usd"] * n[st],
                "bill_usd_write_share_x2": pq["bill_usd_write_share_x2"] * n[st],
                "cap_usd_list": cap}
            if st != "dev":
                total["list"] += pq["list_usd"] * n[st]
                total["bill"] += pq["bill_usd"] * n[st]
                total["bill_x2"] += pq["bill_usd_write_share_x2"] * n[st]
                total["low"] += pq["list_usd_low_variant"] * n[st]
                total["caps"] += cap
    out["scored_total"] = total
    out["dev_total"] = {
        "list": sum(out["cells"][f"{a} dev"]["list_usd"] for a in DL),
        "bill": sum(out["cells"][f"{a} dev"]["bill_usd"] for a in DL),
        "cap": sum(out["cells"][f"{a} dev"]["cap_usd_list"] for a in DL)}
    return out


def load_s1_old():
    db = Database()
    return amend9.load_sql("", "orig", db)


def cost_table(cells, est, dev):
    print("\nSpend (tokens at list price; estimated bill with the cache's prices)")
    print(f"{'cell':<18}{'n':>5}{'list $':>9}{'bill $':>9}{'$/q list':>10}"
          f"{'$/q bill':>10}{'cached':>8}{'est bill/q':>11}{'ratio':>7}{'cap':>6}")
    worst = 0.0
    for (arm, st), recs in cells.items():
        if not recs:
            continue
        n = len(recs)
        lst = sum(r["usage"]["list_cost"] for r in recs.values())
        bl = bill_of(recs)
        inp = sum(r["usage"]["input"] for r in recs.values())
        cached = sum(r["usage"].get("cached", 0) for r in recs.values())
        e = est["per_question"][arm]["bill_usd"]
        ratio = bl / n / e
        worst = max(worst, ratio)
        cap = est["cells"][f"{arm} {'dev' if dev else st}"]["cap_usd_list"]
        print(f"{arm + ' ' + SETN[st] + (' dev' if dev else ''):<18}{n:>5}{lst:>9.2f}"
              f"{bl:>9.2f}{lst / n:>10.4f}{bl / n:>10.4f}{cached / max(inp, 1):>8.0%}"
              f"{e:>11.4f}{ratio:>7.2f}{cap:>6.1f}")
    return worst


# --------------------------------------------------------------- tables
def table(title, cells):
    print(f"\n{title}")
    print(f"{'cell':<18}{'n':>4}{'correct':>18}{'verifiable':>18}{'calls':>7}"
          f"{'lines':>7}{'none':>6}")
    for name, recs in cells.items():
        if not recs:
            continue
        ids = sorted(recs)
        out = []
        for key in ("correct", "verif"):
            if all(key in recs[i] for i in ids):
                m, lo, hi = cell_stat(recs, key)
                out.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
            else:
                out.append("-")
        have = [i for i in ids if np.isfinite(recs[i].get("qlines", np.nan))]
        lines = np.mean([recs[i]["qlines"] for i in have]) if have else np.nan
        calls = np.mean([recs[i].get("calls", recs[i].get("steps", 1)) for i in ids])
        none = sum(recs[i]["answer"] is None for i in ids)
        print(f"{name:<18}{len(ids):>4} {out[0]:>17} {out[1]:>17}{calls:>7.1f}"
              f"{lines:>7.1f}{none:>6}")


def levels(cells):
    for label, f in (("correct / n", lambda rs: f"{sum(r['correct'] for r in rs):>3}/{len(rs):<3}"),
                     ("verifiable", lambda rs: f"{sum(r['verif'] for r in rs):>3}/{len(rs):<3}")):
        print(f"\nPer level: {label}")
        print(f"{'cell':<18}" + "".join(f"{lv:>9}" for lv in LEVELS))
        for name, recs in cells.items():
            row = ""
            for lv in LEVELS:
                rs = [r for r in recs.values() if r["level"] == lv and "verif" in r]
                row += f"{f(rs):>9}" if rs else " " * 9
            print(f"{name:<18}{row}")


def forms(cells):
    print("\nForm of the final program (classify_queries)")
    for name, recs in cells.items():
        c = Counter(r["cls"] for r in recs.values())
        print(f"  {name:<22}" + "  ".join(
            f"{k} {c[k]}" for k in ("declarative", "hand-grounded", "hybrid",
                                    "hand-coded", "none")))


def effort(name, recs):
    n = len(recs)
    u = [r["usage"] for r in recs.values()]
    print(f"  {name:<18} calls {np.mean([r['steps'] for r in recs.values()]):.2f}, "
          f"tool calls {np.mean([(r.get('tools') or {}).get('calls', 0) for r in recs.values()]):.2f} "
          f"(failed {np.mean([r['failed'] for r in recs.values()]):.2f}), "
          f"model s {np.mean([x['model_seconds'] for x in u]):.1f}, "
          f"agent s {np.mean([r['seconds'] for r in recs.values()]):.1f}, "
          f"truncated {sum(x['truncated'] for x in u)}, "
          f"retries {dict(Counter(s for x in u for s in x['retries']))}, "
          f"errors {dict(Counter(r['error'][:40] for r in recs.values() if r['error']))}")


# -------------------------------------------------------------- numbers
def numbers(db):
    """Before any model call: the comparators' accuracies, the estimate, the
    frozen files' hashes."""
    s = sonnet_sql(db)
    old = old_cells()
    q = qwen_cells(db)
    out = {"comparators": {}, "sha256": {}}

    def put(label, recs):
        ids = sorted(recs)
        out["comparators"][label] = {
            "n": len(ids), "correct": int(sum(recs[i]["correct"] for i in ids)),
            "accuracy": round(float(np.mean([recs[i]["correct"] for i in ids])), 4)}
        if all("declarative" in recs[i] for i in ids):
            out["comparators"][label]["declarative"] = int(
                sum(recs[i]["declarative"] for i in ids))
    for arm in ("s1", "s1e", "s3"):
        for st in SETS:
            put(f"Sonnet {NAMES[arm]} {SETN[st]}", s[arm][st])
    for k, recs in old.items():
        put(f"Sonnet {k} original", recs)
    for arm in q:
        for st in SETS:
            put(f"qwen-3.8-27b {NAMES[arm]} {SETN[st]}", q[arm][st])
    out["estimates"] = estimates(s)
    for f in ("arms.py", "datalog_agent.py", "run.py", "engine.py", "score.py",
              "classify_queries.py", "questions.json", "questions_fresh.json",
              "gold.json", "gold_fresh.json", "heavy.py", "amend8.py",
              "amend12.py", "amend15_preflight.py",
              "results/prompts/q0_system_prompt.txt",
              "results/prompts/qg_system_prompt.txt",
              "results/prompts/q0_syntax_reference.txt",
              "results/prompts/qg_syntax_reference.txt"):
        out["sha256"][f] = hashlib.sha256((amend8.HERE / f).read_bytes()).hexdigest()
    NUMBERS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["comparators"], indent=1))
    print(json.dumps(out["estimates"], indent=1))
    print("written", NUMBERS)


def load_estimates():
    return json.loads(NUMBERS.read_text())["estimates"]


# ----------------------------------------------------------- predictions
def verdict_a8_1(m, lo, hi):
    return ("CONFIRMED" if m >= 0.10 and lo > 0 else
            "FAILED" if m <= 0 else "NOT SHOWN")


def verdict_a8_2(m, lo, hi):
    v = "CONFIRMED" if m >= 0 else "FAILED" if m <= -0.02 else "TIE"
    return v + (" (interval excludes 0)" if lo > 0 or hi < 0 else
                " (interval includes 0)")


def prediction_a8(dl, st, found):
    print(f"\nAmendment 8's predictions 1 and 2, QG - Q0, {SETN[st]} set "
          f"({'primary' if st == 'fresh' else 'secondary, not preregistered for this set'})")
    d = pair(dl["qg"][st], dl["q0"][st], "declarative", "declarative share")
    a = pair(dl["qg"][st], dl["q0"][st], "correct", "accuracy", mc=True)
    v1, v2 = verdict_a8_1(*d), verdict_a8_2(*a)
    print(f"1. QG >= Q0 on the declarative share by >= +0.10, interval above 0: {v1}")
    print(f"2. QG >= Q0 on accuracy (tie in [-0.02, 0), failed <= -0.02): {v2}")
    found["a8"][SETN[st]] = {"1": [v1, *d], "2": [v2, *a]}


def prediction_a9_4(sql, dl, found):
    print("\nAmendment 9's prediction 4 on Sonnet 5.5: S1E below Q0 and QG on "
          "P5-P7 (point estimates; criteria of amendment 12: confirmed if below "
          "both, partly if below one)")
    for st in SETS:
        s1e = {i: r for i, r in sql["s1e"][st].items() if r["level"] in P567}
        res = {}
        for arm in DL:
            o = {i: r for i, r in dl[arm][st].items() if r["level"] in P567}
            ids = sorted(set(s1e) & set(o))
            a = float(np.mean([s1e[i]["correct"] for i in ids]))
            b = float(np.mean([o[i]["correct"] for i in ids]))
            res[arm] = (a, b, a < b)
            print(f"  {SETN[st]}: S1E {a:.3f} vs {NAMES[arm]} {b:.3f} on {len(ids)} "
                  f"questions: " + ("below" if a < b else "equal" if a == b else "above"))
        w = [x[2] for x in res.values()]
        v = "CONFIRMED" if all(w) else "FAILED" if not any(w) else "PARTLY"
        print(f"  {SETN[st]}: prediction 4 {v}"
              + ("  (PRIMARY)" if st == "fresh" else "  (secondary)"))
        found["a9_4"][SETN[st]] = {"verdict": v, **{k: list(x) for k, x in res.items()}}


# ------------------------------------------------------------------ main
def dev_report(est):
    cells = {("q0", "fresh"): load_dl("q0", "fresh", True),
             ("qg", "fresh"): load_dl("qg", "fresh", True)}
    table("Dev questions of the fresh set (Sonnet 5.5)",
          {f"{NAMES[a]} fresh dev": r for (a, _), r in cells.items()})
    levels({f"{NAMES[a]} fresh dev": r for (a, _), r in cells.items()})
    forms({f"{NAMES[a]} fresh dev": r for (a, _), r in cells.items()})
    for (a, _), recs in cells.items():
        effort(f"{NAMES[a]} fresh dev", recs)
    worst = cost_table(cells, est, True)
    lst = max(sum(r["usage"]["list_cost"] for r in recs.values()) / len(recs)
              / est["per_question"][a]["list_usd"] for (a, _), recs in cells.items())
    print(f"\ncost check: worst ratio of bill per question to the estimate {worst:.2f}, "
          f"of list cost per question {lst:.2f} -> "
          + ("STOP: above 2x, report before the scored cells"
             if worst > 2 or lst > 2 else "under 2x"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--pre", action="store_true")
    args = ap.parse_args()
    db = Database()
    if args.pre:
        numbers(db)
        return
    est = load_estimates()
    if args.dev:
        dev_report(est)
        return

    dl = {a: {st: load_dl(a, st) for st in SETS} for a in DL}
    sql = sonnet_sql(db)
    old = old_cells()
    qwen = qwen_cells(db)
    for a in sql:
        for st in SETS:
            amend14.mark_verif(sql[a][st])
    for recs in old.values():
        amend14.mark_verif(recs)
    for a in qwen:
        for st in SETS:
            amend14.mark_verif(qwen[a][st])
    found = {"a8": {}, "a9_4": {}, "cells": {}}
    size = {"fresh": 136, "orig": 143}
    print("records: " + "; ".join(
        f"{a} {SETN[st]} {len(dl[a][st])}/{size[st]}" for a in DL for st in SETS))
    print("Sonnet comparators: " + "; ".join(
        f"{NAMES[a]} {SETN[st]} {len(sql[a][st])}" for a in sql for st in SETS))
    print("old NeuroLang cells: " + "; ".join(f"{k} {len(v)}" for k, v in old.items()))
    for a in DL:
        for st in SETS:
            ids = sorted(dl[a][st])
            m = cell_stat(dl[a][st], "correct")
            found["cells"][f"{NAMES[a]} {SETN[st]}"] = {
                "n": len(ids), "correct": int(sum(dl[a][st][i]["correct"] for i in ids)),
                "accuracy": m, "declarative": cell_stat(dl[a][st], "declarative"),
                "list_usd": sum(r["usage"]["list_cost"] for r in dl[a][st].values()),
                "bill_usd": bill_of(dl[a][st])}

    print("\n" + "=" * 60 + "\nA. PER CELL")
    for st in SETS:
        cells = {f"{NAMES[a]} {SETN[st]}": dl[a][st] for a in DL}
        cells |= {f"{NAMES[a]} {SETN[st]}": sql[a][st] for a in sql}
        if st == "orig":
            cells |= {k: v for k, v in old.items()}
        table(f"Per cell, {SETN[st]} set (mean [95% CI over templates]); verifiable = "
              "self-contained (SQL) or declarative (Datalog, ProvSQL): the checks differ", cells)
        levels(cells)
        forms({k: v for k, v in cells.items() if k.startswith(("Q", "S2", "S3"))})
    print("\nEffort and failures")
    for st in SETS:
        for a in DL:
            effort(f"{NAMES[a]} {SETN[st]}", dl[a][st])
    cost_table({(a, st): dl[a][st] for a in DL for st in SETS}, est, False)
    print("\nP7 (EXPECT[COUNT] used)")
    for st in SETS:
        amend8.p7({f"{NAMES[a]} {SETN[st]}": dl[a][st] for a in DL})

    print("\n" + "=" * 60 + "\nB. PRE-REGISTERED, carried over: amendment 8's predictions "
          "1 and 2 (QG - Q0), now on Sonnet 5.5")
    for st in SETS:
        prediction_a8(dl, st, found)
    print("\n" + "=" * 60 + "\nC. PRE-REGISTERED, made testable: amendment 9's prediction 4")
    prediction_a9_4(sql, {a: dl[a] for a in DL}, found)

    print("\n" + "=" * 60 + "\nD. PAIRED COMPARISONS of the arms, same model, same questions "
          "(fresh primary, original secondary). Two checks differ: declarative "
          "(Datalog, ProvSQL: one construct, no arithmetic) and self-contained (SQL)")
    pairs = [("qg", "q0", dl, dl), ("s1e", "q0", sql, dl), ("s1e", "qg", sql, dl),
             ("s1", "q0", sql, dl), ("s1", "qg", sql, dl),
             ("s3", "q0", sql, dl), ("s3", "qg", sql, dl)]
    found["pairs"] = {}
    for st in SETS:
        for x, y, gx, gy in pairs:
            print(f"\n {NAMES[x]} - {NAMES[y]}, {SETN[st]} set")
            found["pairs"][f"{NAMES[x]}-{NAMES[y]} {SETN[st]}"] = pair_block(
                gx[x][st], gy[y][st], st)

    print("\n" + "=" * 60 + "\nE. REPLICATES (no prediction): this amendment minus Sonnet's older "
          "NeuroLang cells, paired by question, original set. They ran on OpenRouter, "
          "on older engines and guidance; the differences mix the engine, the guidance, "
          "the route and chance")
    for label, (folder, what) in OLD.items():
        print(f"  {label} ({len(old[label])} questions): {what}")
    for new, oldk in (("q0", "S2 (original)"), ("q0", "S2 run A"), ("qg", "S2 run B"),
                      ("qg", "S2 run D"), ("qg", "S2 run A")):
        print(f"\n {NAMES[new]} original - {oldk}")
        pair(dl[new]["orig"], old[oldk], "correct", "accuracy", mc=True)
        pair(dl[new]["orig"], old[oldk], "declarative", "declarative share")
        pair(dl[new]["orig"], old[oldk], "calls", "model calls")
        pair({i: r for i, r in dl[new]["orig"].items() if np.isfinite(r["qlines"])},
             {i: r for i, r in old[oldk].items() if np.isfinite(r["qlines"])},
             "qlines", "final program lines")

    print("\n" + "=" * 60 + "\nF. EXPLORATORY (no prediction): Sonnet 5.5 minus qwen-3.8-27b, "
          "same arm, same questions (Datalog original: amendment 11's cells, a day apart; "
          "S3: amendment 14's)")
    for st in SETS:
        for a in ("q0", "qg", "s1", "s1e", "s3"):
            cur = dl[a][st] if a in DL else sql[a][st]
            print(f"\n {NAMES[a]} {SETN[st]}: Sonnet - qwen-3.8-27b")
            pair(cur, qwen[a][st], "correct", "accuracy", mc=True)
            pair(cur, qwen[a][st], "verif", "verifiable share")
            pair(cur, qwen[a][st], "calls", "model calls")

    path = NUMBERS
    nums = json.loads(path.read_text())
    nums["results"] = found
    path.write_text(json.dumps(nums, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
