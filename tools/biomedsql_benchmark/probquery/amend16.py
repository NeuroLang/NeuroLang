"""The readings of PROTOCOL.md, Amendment 16 (the MeSH hierarchy: S1E, S3, Q0, QG
on qwen-3.8-27b through ILAAS, conditions E and C). Written before any scored run.

    uv run --no-sync --with networkx --with duckdb --with radon python amend16.py [--dev]

Reads only the result files: ``results/qwen38-27b-ilaas-a16-<arm>-<cond>/``
(arm s1e: S1.jsonl, s3: S3.jsonl, q0 and qg: S2.jsonl; a ``-rerun`` folder
holds the questions rerun once after an infrastructure failure, whose records
replace the failed ones; ``dev/`` the dev questions) and the question and
gold files ``questions_mesh.json``, ``gold_mesh.json``. Writes
``results/amend16_analysis.txt`` and ``results/amend16_macros.tex`` (scored
run; ``--dev`` prints the dev table to results/amend16_dev.txt only).

Correct: |answer - gold| <= 1e-3, M3 (an expected number) within 1% relative;
no answer is wrong. Paired by question. Intervals: 10,000 draws, seed 5, two
resamplings, both reported: (a) *template bootstrap* (the 4 templates drawn
with replacement, as in earlier amendments; with 4 templates it is coarse) and
(b) *question bootstrap* (questions drawn with replacement within each
template). **The verdicts use (b)**, stated before the run; (a) is printed
beside it. Equivalence (TOST, margin 0.05, alpha 0.05): the 90% percentile
interval of the paired difference lies inside (-0.05, +0.05); differences
carry 95% intervals and the exact McNemar test.
"""

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import classify_dup
import measures_code
from classify_dup import correct as is_correct

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
T = "qwen38-27b-ilaas-a16-"
ARMS = {"S1E": ("s1e", "S1"), "S3": ("s3", "S3"), "Q0": ("q0", "S2"),
        "QG": ("qg", "S2")}
CONDS = ("E", "C")
TEMPLATES = ("M1", "M2", "M3", "M4")
DRAWS, SEED, MARGIN = 10_000, 5, 0.05
QUESTIONS = {q["id"]: q for q in json.load(open(HERE / "questions_mesh.json"))}
GOLD = {k: v["gold"] for k, v in json.load(open(HERE / "gold_mesh.json")).items()}
NAME = {"S1E": "SqlE", "S3": "ProvSql", "Q0": "Qzero", "QG": "Qg"}   # macros


def load(arm, cond, dev=False):
    tag, fname = ARMS[arm]
    recs = {}
    for suffix in ("", "-rerun"):
        path = RES / f"{T}{tag}-{cond}{suffix}" / ("dev" if dev else "") / f"{fname}.jsonl"
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            q = QUESTIONS[r["id"]]
            a = r["answer"]
            r["value"] = None if a is None else float(a)
            r["gold"] = GOLD[r["id"]]
            r["correct"] = r["value"] is not None and is_correct(
                q, r["value"], r["gold"])
            r["dup_error"] = r["value"] is not None and \
                classify_dup.is_duplicate_error(q, r["value"], r["gold"])
            recs[r["id"]] = r
    return recs


# ------------------------------------------------------------- statistics
def draws(ids, values, how, rng):
    """DRAWS means of *values* (per question) under the resampling *how*."""
    by = {t: [i for i in ids if QUESTIONS[i]["template"] == t] for t in TEMPLATES}
    by = {t: np.array([values[i] for i in v], float) for t, v in by.items() if v}
    out = np.empty(DRAWS)
    keys = list(by)
    for d in range(DRAWS):
        if how == "template":
            pick = [by[keys[j]] for j in rng.integers(0, len(keys), len(keys))]
            out[d] = np.concatenate(pick).mean()
        else:
            out[d] = np.concatenate(
                [v[rng.integers(0, len(v), len(v))] for v in by.values()]).mean()
    return out


def interval(x, level=95):
    lo, hi = np.percentile(x, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, n10, n01


def accuracy(recs, ids=None):
    ids = sorted(recs) if ids is None else ids
    v = {i: float(recs[i]["correct"]) for i in ids}
    rng = np.random.default_rng(SEED)
    return {
        "n": len(ids), "acc": float(np.mean(list(v.values()))) if ids else float("nan"),
        "q95": interval(draws(ids, v, "question", rng)) if ids else None,
        "t95": interval(draws(ids, v, "template", np.random.default_rng(SEED))) if ids else None,
    }


def difference(a, b):
    """A - B paired by question: point, 95% and 90% question-bootstrap
    intervals, 95% template-bootstrap interval, McNemar."""
    ids = sorted(set(a) & set(b))
    v = {i: float(a[i]["correct"]) - float(b[i]["correct"]) for i in ids}
    dq = draws(ids, v, "question", np.random.default_rng(SEED))
    dt = draws(ids, v, "template", np.random.default_rng(SEED))
    p, n10, n01 = mcnemar([a[i]["correct"] for i in ids],
                          [b[i]["correct"] for i in ids])
    return {"n": len(ids), "d": float(np.mean(list(v.values()))),
            "q95": interval(dq), "q90": interval(dq, 90),
            "t95": interval(dt), "p": p, "a_only": n10, "b_only": n01}


def f(x, signed=False):
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def fmt_diff(label, r):
    return (f"  {label}: {f(r['d'], True)} [95% question {f(r['q95'][0], True)}, "
            f"{f(r['q95'][1], True)}] [95% template {f(r['t95'][0], True)}, "
            f"{f(r['t95'][1], True)}] McNemar p={r['p']:.3f} "
            f"({r['a_only']}:{r['b_only']}) n={r['n']}")


def equivalent(r):
    return r["q90"][0] > -MARGIN and r["q90"][1] < MARGIN


def differs(r):
    return abs(r["d"]) > MARGIN and (r["q95"][0] > 0 or r["q95"][1] < 0)


# --------------------------------------------------------------- measures
KEYWORDS = set("""select from where join on and or not group by order having
distinct union all with recursive as in is null case when then else end
exists limit left right inner outer cross using over partition between like
asc desc true false prob ans exp ln sum count avg min max expected
probability_evaluate provenance cond""".split())


def halstead_difficulty(program):
    """Halstead difficulty (n1 / 2) * (N2 / n2) of a final query, language
    neutral: operands are quoted strings, numbers and identifiers that are not
    keywords; operators are everything else (keywords, punctuation)."""
    tokens = re.findall(r"'(?:[^']|'')*'|\d+\.?\d*(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|"
                        r"<=|>=|<>|!=|==|//|:-|[^\sA-Za-z_\d]", program)
    operands, operators = [], []
    for t in tokens:
        if t[0] == "'" or t[0].isdigit() or (
                t[0].isalpha() or t[0] == "_") and t.lower() not in KEYWORDS:
            operands.append(t)
        else:
            operators.append(t.lower())
    if not operands:
        return 0.0
    return (len(set(operators)) / 2) * (len(operands) / len(set(operands)))


def program_measures(arm, r):
    code = r.get("final_query")
    if r["value"] is None or not code:
        return None
    rec = {**r, "arm": "S1" if arm in ("S1E", "S3") else "S2"}
    m = measures_code.measure(rec, QUESTIONS[r["id"]]["question"])
    m["halstead"] = halstead_difficulty(code)
    return m


# ------------------------------------------------------------------ report
def main(dev=False):
    out = []
    P = lambda s="": out.append(s)
    cells = {(a, c): load(a, c, dev) for a in ARMS for c in CONDS}
    P(f"Amendment 16 {'dev ' if dev else ''}readings; scored questions "
      f"{sum(q['split'] == ('dev' if dev else 'scored') for q in QUESTIONS.values())}")
    mac = {}
    # 1. accuracy
    P("\n1. Accuracy per arm and condition (95% intervals: question | template)")
    for c in CONDS:
        for a in ARMS:
            r = cells[(a, c)]
            if not r:
                P(f"  {a} {c}: no records")
                continue
            s = accuracy(r)
            P(f"  {a} {c}: {f(s['acc'])} [{f(s['q95'][0])}, {f(s['q95'][1])}] | "
              f"[{f(s['t95'][0])}, {f(s['t95'][1])}] on {s['n']}")
            mac[f"Acc{NAME[a]}{c}"] = f"{100 * s['acc']:.1f}"
            mac[f"AccLo{NAME[a]}{c}"] = f"{100 * s['q95'][0]:.1f}"
            mac[f"AccHi{NAME[a]}{c}"] = f"{100 * s['q95'][1]:.1f}"
            mac[f"N{NAME[a]}{c}"] = str(s["n"])
            for t in TEMPLATES:
                ids = [i for i in r if QUESTIONS[i]["template"] == t]
                if ids:
                    P(f"      {t}: {np.mean([r[i]['correct'] for i in ids]):.3f} "
                      f"({len(ids)})")
    if dev:
        (RES / "amend16_dev.txt").write_text("\n".join(out) + "\n")
        print("\n".join(out))
        return
    # 2. hypotheses
    P("\n2. Hypotheses (verdicts on the question bootstrap; margin 0.05)")
    E = {a: cells[(a, "E")] for a in ARMS}
    C = {a: cells[(a, "C")] for a in ARMS}
    r1 = difference(E["QG"], E["S3"])
    P("HM1  Datalog (QG) - ProvSQL (S3) in E; prediction: a tie")
    P(fmt_diff("QG - S3", r1))
    v1 = ("confirmed" if equivalent(r1) else "failed" if differs(r1)
          else "not shown")
    P(f"  verdict: {v1} (equivalent: 90% interval {f(r1['q90'][0], True)}, "
      f"{f(r1['q90'][1], True)} inside +-{MARGIN})")
    r1b = difference(E["Q0"], E["S3"])
    P(fmt_diff("secondary, Q0 - S3", r1b))
    ok = []
    P("HM2  S1E loses at least 10 points against both S3 and QG in E")
    for a in ("S3", "QG"):
        r = difference(E[a], E["S1E"])
        P(fmt_diff(f"{a} - S1E", r))
        ok.append(("yes" if r["d"] >= 0.10 and r["q95"][0] > 0 else
                   "no" if r["q95"][1] < 0.10 else "open"))
    v2 = ("confirmed" if ok == ["yes", "yes"] else
          "failed" if "no" in ok else
          "partly" if "yes" in ok else "not shown")
    P(f"  verdict: {v2} ({ok[0]} for S3, {ok[1]} for QG)")
    r2b = difference(E["Q0"], E["S1E"])
    P(fmt_diff("secondary, Q0 - S1E", r2b))
    P("HM3  every arm equivalent in C (all six pairs)")
    pairs = [("S1E", "S3"), ("S1E", "QG"), ("S1E", "Q0"), ("S3", "QG"),
             ("S3", "Q0"), ("QG", "Q0")]
    rs = {}
    for a, b in pairs:
        rs[(a, b)] = difference(C[a], C[b])
        P(fmt_diff(f"{a} - {b}", rs[(a, b)]))
    v3 = ("confirmed" if all(equivalent(r) for r in rs.values()) else
          "failed" if any(differs(r) for r in rs.values()) else "not shown")
    P(f"  verdict: {v3}")
    for n, v in (("One", v1), ("Two", v2), ("Three", v3)):
        mac[f"VerdictHm{n}"] = v
    mac["HmOneDiff"] = f"{100 * r1['d']:+.1f}"
    # 3. E against C within each arm
    P("\n3. Closure derived (E) against closure given (C), paired, per arm")
    for a in ARMS:
        r = difference(E[a], C[a])
        P(fmt_diff(f"{a} E - C", r))
        mac[f"EminusC{NAME[a]}"] = f"{100 * r['d']:+.1f}"
    # 4. duplicate derivation
    P("\n4. Duplicate-derivation errors (classify_dup.py), wrong answers within "
      "tolerance of the double-counted value")
    for c in CONDS:
        for a in ARMS:
            r = cells[(a, c)]
            n = sum(x["dup_error"] for x in r.values())
            wrong = sum(not x["correct"] for x in r.values())
            P(f"  {a} {c}: {n} of {len(r)} answers ({wrong} wrong)")
            mac[f"Dup{NAME[a]}{c}"] = str(n)
            mac[f"Wrong{NAME[a]}{c}"] = str(wrong)
    # 5. measures
    P("\n5. Final programs: M5 (probability rules applied by hand) > 0 share, "
      "Halstead difficulty (median), seconds")
    for c in CONDS:
        for a in ARMS:
            r = cells[(a, c)]
            ms = [m for m in (program_measures(a, x) for x in r.values()) if m]
            m5 = np.mean([m["m5"] > 0 for m in ms]) if ms else float("nan")
            hd = statistics.median([m["halstead"] for m in ms]) if ms else float("nan")
            wall = statistics.median([float(x["seconds"]) for x in r.values()]) if r else float("nan")
            ev = [float(x["evaluate_seconds"]) for x in r.values()
                  if x.get("evaluate_seconds") is not None]
            P(f"  {a} {c}: M5>0 {f(m5)}, Halstead D {hd:.1f}, wall {wall:.1f} s, "
              f"final query {statistics.median(ev) if ev else float('nan'):.2f} s "
              f"(n={len(ms)})")
            mac[f"MFive{NAME[a]}{c}"] = f"{100 * m5:.0f}"
            mac[f"Halstead{NAME[a]}{c}"] = f"{hd:.1f}"
            mac[f"Wall{NAME[a]}{c}"] = f"{wall:.0f}"
    # 6. infrastructure
    P("\n6. Records with an error text or no answer")
    for c in CONDS:
        for a in ARMS:
            r = cells[(a, c)]
            P(f"  {a} {c}: {sum(x['value'] is None for x in r.values())} "
              f"without an answer of {len(r)}")
    (RES / "amend16_analysis.txt").write_text("\n".join(out) + "\n")
    lines = ["% generated by amend16.py; do not edit"]
    for k, v in sorted(mac.items()):
        lines.append(f"\\newcommand{{\\a{k}}}{{{v}}}")
    (RES / "amend16_macros.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main("--dev" in sys.argv)
