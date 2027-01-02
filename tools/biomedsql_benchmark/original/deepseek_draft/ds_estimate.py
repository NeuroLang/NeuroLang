"""DRAFT, NOT FROZEN. Cost estimate of a DeepSeek arm for the BiomedSQL original questions, with no model call.

    python deepseek_draft/ds_estimate.py [EARLIER]  # from original/; writes deepseek_draft/ds_estimate.txt

Token counts come from the stored Qwen (qwen-3.8-27b on ILAAS) records found on this machine:

* HARNESS: the unscored smoke records of this experiment (results/smoke-unscored/*/{N,S}*.jsonl): the same runner,
  prompts and arms as the scored run, but only 5 development items (5 of the 38 templates), repeated on 4 builds.
  No scored record of this experiment is on this machine (they are on the cluster).
* PROB: the records that plan.py already uses, from the probabilistic-question benchmark (../probquery/results/):
  the same SQL loop (arm S1E) and the same Datalog ReactAgent (arm QG, with guidance; arm Q0, without the
  benchmark's guidance), on other, harder questions. Used as an upper scenario.
* EARLIER (optional argument: the ``results`` folder of the earlier BiomedSQL probe runs, ``scratch/probe/results`` of
  the probe checkout): Datalog agent runs on the 160 items of ``B/items.json`` (40 templates; that folder's llm.yaml
  names claude-sonnet-5-5), an older harness with no SQL arm. Their token counts are not used; only, within each file
  covering at least 20 templates, the ratio of the mean input per question over all its templates to the mean over the
  5 templates of the smoke items. It says whether the smoke items are lighter than a typical question. A is scaled
  by the largest ratio (scenario A2).

``usage`` is probquery/arms.usage_of's: ``input`` counts all input tokens (cached included), ``output`` all output
tokens (reasoning included). Cached input is priced as input (an upper bound). Prices per million tokens: the pinned
host of OpenRouter (deepinfra/fp8) and OpenRouter's list price for deepseek/deepseek-v4.1-flash-1214.
"""

import glob
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent
PQ = ORIG.parent / "probquery"
N_QUESTIONS = 544
DEV_ITEMS = 5                       # the shake-down items of make_smoke.py
PRICES = {"pinned host deepinfra/fp8 ($0.098 in / $0.294 out)": (0.098, 0.294),
          "OpenRouter list price ($0.15 in / $0.60 out)": (0.15, 0.60)}
SMOKE_TEMPLATES = {"Q2", "Q11", "Q42", "Q49", "Q50"}   # of Q2.1774, Q11.1900, Q42.1300, Q49.48, Q50.184
EARLIER_FILES = ["bench/dev_?_?.jsonl", "strat/A_?.jsonl", "strat/S?.jsonl", "strat/S4_?.jsonl"]
ROUND = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200]
SOURCES = {
    ("HARNESS", "N"): [str(ORIG / "results/smoke-unscored/*/N*.jsonl")],
    ("HARNESS", "S"): [str(ORIG / "results/smoke-unscored/*/S*.jsonl")],
    ("PROB", "N"): [str(PQ / "results/qwen38-27b-ilaas-a19-qg/S2.jsonl"),
                    str(PQ / "results/qwen38-27b-ilaas-a19-q0/S2.jsonl")],
    ("PROB", "S"): [str(PQ / "results/qwen38-27b-ilaas-a19-s1e/S1.jsonl")],
}


def load(patterns):
    files = sorted(f for p in patterns for f in glob.glob(p))
    recs = [json.loads(l) for f in files for l in open(f) if l.strip()]
    return files, [r for r in recs if (r.get("usage") or {}).get("calls")]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def usd(n_in, n_out, price):
    return (n_in * price[0] + n_out * price[1]) / 1e6


def seconds_per_question_from_run_log():
    """Seconds per question and client of the Qwen scored run of the second freeze, from RUN_LOG.md's times."""
    text = (ORIG / "RUN_LOG.md").read_text()
    sec = lambda t: sum(int(x) * m for x, m in zip(t.split(":"), (3600, 60, 1)))  # noqa: E731
    start = re.search(r"started at (\d\d:\d\d:\d\d) UTC on engine e8c166cac", text).group(1)
    s_end, s_n = re.search(r"SQL arm ended at (\d\d:\d\d:\d\d) UTC with all (\d+) records", text).groups()
    n_end = re.search(r"Job 1090122 was cancelled at (\d\d:\d\d:\d\d) UTC", text).group(1)
    n_n = re.search(r"Records at cancellation: (\d+) in the \w+ arm", text).group(1)
    clients = 2
    return {"S": (sec(s_end) - sec(start)) * clients / int(s_n),
            "N": (sec(n_end) - sec(start)) * clients / int(n_n)}


def coverage_ratios(folder):
    """Per file of the earlier runs (at least 20 templates): mean input and mean calls per question over all
    templates, divided by the same over the smoke templates."""
    out = []
    for f in sorted(g for p in EARLIER_FILES for g in glob.glob(str(Path(folder) / p))):
        recs = [r for r in map(json.loads, open(f)) if r.get("usage")]
        sub = [r for r in recs if r["template"] in SMOKE_TEMPLATES]
        if len({r["template"] for r in recs}) < 20 or not sub:
            continue
        m = lambda rs, k: statistics.mean(k(r) for r in rs)  # noqa: E731
        out.append((str(Path(f).relative_to(folder)), len(recs), len({r["template"] for r in recs}), len(sub),
                    m(recs, lambda r: r["usage"]["input"]) / m(sub, lambda r: r["usage"]["input"]),
                    m(recs, lambda r: r.get("calls", 0)) / m(sub, lambda r: r.get("calls", 0))))
    return out


def main(earlier=None):
    L = ["# Written by deepseek_draft/ds_estimate.py (DRAFT, NOT FROZEN; no model call)",
         "# EARLIER records: " + ("given (scratch/probe/results of the probe checkout)" if earlier else "not given"), "",
         "## Records used (Qwen qwen-3.8-27b on ILAAS; tokens per question = one agent run)", "",
         "source | arm | records | distinct questions | mean input | mean output (of which reasoning) | "
         "p90 input | p90 output | max input | max output | mean calls | max calls | replies cut | mean s"]
    stats = {}
    for (src, arm), pats in SOURCES.items():
        files, recs = load(pats)
        ins = [r["usage"]["input"] for r in recs]
        outs = [r["usage"]["output"] for r in recs]
        reas = [r["usage"].get("reasoning", 0) or 0 for r in recs]
        calls = [r["usage"]["calls"] for r in recs]
        secs = [r["seconds"] for r in recs if r.get("seconds")]
        s = {"records": len(recs), "in": statistics.mean(ins), "out": statistics.mean(outs),
             "max_in": max(ins), "max_out": max(outs), "files": files}
        stats[src, arm] = s
        L.append(" | ".join(str(x) for x in (
            src, arm, len(recs), len({r["id"] for r in recs}), f"{s['in']:.0f}",
            f"{s['out']:.0f} ({statistics.mean(reas):.0f})", pct(ins, .9), pct(outs, .9), max(ins), max(outs),
            f"{statistics.mean(calls):.1f}", max(calls), sum(r["usage"].get("truncated", 0) for r in recs),
            f"{statistics.mean(secs):.0f}")))
    L += ["", "files:"]
    for (src, arm), s in stats.items():
        L += [f"  {src} {arm}: {Path(f).relative_to(ORIG.parent)}" for f in s["files"]]

    run = seconds_per_question_from_run_log()
    L += ["", "## Which source is closer (time per question and client, as a proxy for turns)", "",
          f"Qwen scored run of the second freeze (RUN_LOG.md times, 2 clients per arm): S {run['S']:.1f} s, "
          f"N {run['N']:.1f} s per question (N: records up to its stop)."]
    for arm in ("N", "S"):
        L.append(f"  {arm}: HARNESS records {statistics.mean(r['seconds'] for r in load(SOURCES['HARNESS', arm])[1]):.0f} s, "
                 f"PROB records {statistics.mean(r['seconds'] for r in load(SOURCES['PROB', arm])[1] if r.get('seconds')):.0f} s")
    L.append(f"At Qwen's pace with 2 clients per arm, the {N_QUESTIONS} questions take about "
             f"{N_QUESTIONS * run['N'] / 2 / 3600:.1f} h (N) and {N_QUESTIONS * run['S'] / 2 / 3600:.1f} h (S); "
             "DeepSeek's pace on OpenRouter is not known before it runs.")
    L.append("The scored run is nearer the HARNESS records than the PROB records in both arms: A (or A2) is the "
             "working estimate, B a conservative one.")

    ratios = coverage_ratios(earlier) if earlier else []
    L += ["", "## Are the smoke items lighter than a typical question? (EARLIER records, ratios only)", ""]
    if ratios:
        L.append("file (in the earlier results folder) | records | templates | records of the 5 smoke templates | "
                 "input ratio all / smoke templates | calls ratio")
        L += [f"{f} | {n} | {t} | {k} | {ri:.2f} | {rc:.2f}" for f, n, t, k, ri, rc in ratios]
        R = max(r[4] for r in ratios)
        L.append(f"Largest input ratio: {R:.2f}; scenario A2 scales A by it.")
    else:
        R = None
        L.append("No earlier records given: no scenario A2; the hard stop is then taken from B.")
    scen = {
        "A: HARNESS means": {a: (stats["HARNESS", a]["in"], stats["HARNESS", a]["out"]) for a in "NS"},
    }
    if R:
        scen["A2: A times the largest coverage ratio"] = {
            a: (R * stats["HARNESS", a]["in"], R * stats["HARNESS", a]["out"]) for a in "NS"}
    scen.update({
        "B: the larger of HARNESS and PROB means, per arm": {
            a: (max(stats["HARNESS", a]["in"], stats["PROB", a]["in"]),
                max(stats["HARNESS", a]["out"], stats["PROB", a]["out"])) for a in "NS"},
    })
    scen["C: B with twice the output (more reasoning at effort medium)"] = {
        a: (i, 2 * o) for a, (i, o) in scen["B: the larger of HARNESS and PROB means, per arm"].items()}
    scen["D (bound): every question as heavy as the heaviest record seen, either source"] = {
        a: (max(stats["HARNESS", a]["max_in"], stats["PROB", a]["max_in"]),
            max(stats["HARNESS", a]["max_out"], stats["PROB", a]["max_out"])) for a in "NS"}

    L += ["", f"## Cost of the scored run, {N_QUESTIONS} questions per arm, one run, OpenRouter V4.1 Flash", "",
          "scenario | arm | input M | output M | " + " | ".join(f"USD at {p}" for p in PRICES)]
    totals = {}
    for name, per_arm in scen.items():
        tot = [0.0, 0.0]
        for arm, (i, o) in per_arm.items():
            n_in, n_out = i * N_QUESTIONS, o * N_QUESTIONS
            tot[0] += n_in
            tot[1] += n_out
            L.append(f"{name} | {arm} | {n_in / 1e6:.2f} | {n_out / 1e6:.2f} | "
                     + " | ".join(f"{usd(n_in, n_out, p):.2f}" for p in PRICES.values()))
        totals[name] = [usd(tot[0], tot[1], p) for p in PRICES.values()]
        L.append(f"{name} | N+S | {tot[0] / 1e6:.2f} | {tot[1] / 1e6:.2f} | "
                 + " | ".join(f"{u:.2f}" for u in totals[name]))

    dev = {a: stats["HARNESS", a] for a in "NS"}
    dev_in = sum(DEV_ITEMS * d["in"] for d in dev.values())
    dev_out = sum(DEV_ITEMS * d["out"] for d in dev.values())
    L += ["", "## Shake-down on Albert (DeepSeek V4 Flash, deepseek-v4-flash-0731), development items only", "",
          f"{DEV_ITEMS} items x 2 arms at the HARNESS means: {dev_in / 1e3:.0f} k input, {dev_out / 1e3:.1f} k output; "
          "billed 0 USD (Albert). Rate limits 50 requests and 246,000 tokens per minute: the heaviest HARNESS question "
          f"({max(d['max_in'] for d in dev.values())} input tokens over its whole run) fits in one minute's tokens, so "
          "one client per arm stays under the limits if calls are a few seconds apart.",
          "If the same items were later run once on OpenRouter as a gate, at list price: "
          f"{usd(dev_in, dev_out, PRICES['OpenRouter list price ($0.15 in / $0.60 out)']):.3f} USD."]

    def stop(name):
        work = totals[name][1]
        return work, next((r for r in ROUND if r >= 1.5 * work), ROUND[-1])

    basis = "A2: A times the largest coverage ratio" if R else "B: the larger of HARNESS and PROB means, per arm"
    work, cap = stop(basis)
    b_work, b_cap = stop("B: the larger of HARNESS and PROB means, per arm")
    L += ["", "## Proposed hard stop", "",
          f"Basis: scenario {basis.split(':')[0]} at list price, {work:.2f} USD for both arms; 1.5 to 2 times that is "
          f"{1.5 * work:.2f} to {2 * work:.2f} USD. Proposed hard stop: **{cap} USD** in total for this arm, "
          "OpenRouter calls of both arms together (gate calls included), summed from a ledger before each call. "
          f"It is {cap / totals['A: HARNESS means'][1]:.1f} times A and {cap / work:.1f} times the basis.",
          f"Alternative, from the conservative scenario B ({b_work:.2f} USD at list price): {b_cap} USD, "
          f"{b_cap / totals['C: B with twice the output (more reasoning at effort medium)'][1]:.1f} times scenario C. "
          f"Scenario D ({totals['D (bound): every question as heavy as the heaviest record seen, either source'][1]:.2f} "
          "USD at list price) is a bound, not an expectation; if the run reaches the stop, the arm is partial: the "
          "questions done are a random subset of the 544 (the fixed order of seed 26)."]
    text = "\n".join(L) + "\n"
    (HERE / "ds_estimate.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
