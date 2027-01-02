"""DRAFT, NOT FROZEN. Cost estimate of a DeepSeek arm for the BiomedSQL original questions, with no model call.

    python deepseek_draft/ds_estimate.py            # from original/; writes deepseek_draft/ds_estimate.txt

Token counts come from the stored Qwen (qwen-3.8-27b on ILAAS) records found on this machine:

* HARNESS: the unscored smoke records of this experiment (results/smoke-unscored/*/{N,S}*.jsonl): the same runner,
  prompts and arms as the scored run, but only 5 development items (5 of the 38 templates), repeated on 4 builds.
  No scored record of this experiment is on this machine (they are on the cluster).
* PROB: the records that plan.py already uses, from the probabilistic-question benchmark (../probquery/results/):
  the same SQL loop (arm S1E) and the same Datalog ReactAgent (arm QG, with guidance; arm Q0, without the
  benchmark's guidance), on other, harder questions. Used as an upper scenario.

``usage`` is probquery/arms.usage_of's: ``input`` counts all input tokens (cached included), ``output`` all output
tokens (reasoning included). Cached input is priced as input (an upper bound). Prices per million tokens: the pinned
host of OpenRouter (deepinfra/fp8) and OpenRouter's list price for deepseek/deepseek-v4.1-flash-1214.
"""

import glob
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent
PQ = ORIG.parent / "probquery"
N_QUESTIONS = 544
DEV_ITEMS = 5                       # the shake-down items of make_smoke.py
PRICES = {"pinned host deepinfra/fp8 ($0.098 in / $0.294 out)": (0.098, 0.294),
          "OpenRouter list price ($0.15 in / $0.60 out)": (0.15, 0.60)}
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


def main():
    L = ["# Written by deepseek_draft/ds_estimate.py (DRAFT, NOT FROZEN; no model call)", "",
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
    L.append("The scored run is nearer the HARNESS records than the PROB records in both arms: scenario A is the working "
             "estimate, B a conservative one.")

    scen = {
        "A: HARNESS means": {a: (stats["HARNESS", a]["in"], stats["HARNESS", a]["out"]) for a in "NS"},
        "B: the larger of HARNESS and PROB means, per arm": {
            a: (max(stats["HARNESS", a]["in"], stats["PROB", a]["in"]),
                max(stats["HARNESS", a]["out"], stats["PROB", a]["out"])) for a in "NS"},
    }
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

    work = totals["B: the larger of HARNESS and PROB means, per arm"][1]
    lo, hi = 1.5 * work, 2.0 * work
    cap = next((r for r in ROUND if r >= lo), ROUND[-1])
    L += ["", "## Proposed hard stop", "",
          f"Conservative estimate (scenario B) at list price: {work:.2f} USD for both arms. 1.5 to 2 times that is "
          f"{lo:.2f} to {hi:.2f} USD. Proposed hard stop: **{cap} USD** in total for this arm, OpenRouter calls of "
          "both arms together (gate calls included), summed from a ledger before each call. "
          f"It is {cap / totals['A: HARNESS means'][1]:.1f} times the working estimate (A) at list price and "
          f"{cap / totals['C: B with twice the output (more reasoning at effort medium)'][1]:.1f} times scenario C. "
          f"Scenario D ({totals['D (bound): every question as heavy as the heaviest record seen, either source'][1]:.2f} "
          "USD at list price) is a bound, not an expectation; if the run reaches the stop, the arm is partial: the "
          "questions done are a random subset of the 544 (the fixed order of seed 26)."]
    text = "\n".join(L) + "\n"
    (HERE / "ds_estimate.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
