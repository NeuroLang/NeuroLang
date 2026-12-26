"""Cost and time plan of the scored runs, without any model call.

    python plan.py          # writes results/plan.txt

The price per question of each arm is the mean, priced by ``cost.py``, of
the closest existing records on the same route and harness: Sonnet 5.5 on
the Anthropic API, the SQL loop (``probquery`` arm S1E, Amendment 19) and
NeuroLang's ReactAgent (arm QG, Amendment 19), and the same arms with
qwen-3.8-27b on ILAAS (billed 0 USD). Those questions are probabilistic
and differ from BiomedSQL's; the figure is an estimate, and the run stops
at its budget whatever happens.
"""

import json
import statistics

from cost import usd
from orig_common import BENCH, HERE, RESULTS

SOURCES = {
    ("sonnet", "S"): "sonnet55-anthropic-a19-s1e/S1.jsonl",
    ("sonnet", "N"): "sonnet55-anthropic-a19-qg/S2.jsonl",
    ("qwen", "S"): "qwen38-27b-ilaas-a19-s1e/S1.jsonl",
    ("qwen", "N"): "qwen38-27b-ilaas-a19-qg/S2.jsonl",
}
BUDGET = 28.0       # USD, 14 per Sonnet arm; hard cap 30


def main():
    n = sum(q["scored"] for q in json.load(open(HERE / "questions.json")))
    lines = ["# Plan of the scored runs (plan.py; no model call)",
             f"questions: {n} per arm, one run, two arms, two models",
             "price per question: mean of the closest existing records, at "
             "Anthropic's list price with cache reads and writes (cost.py)"]
    total, price = 0.0, {}
    for (model, arm), f in SOURCES.items():
        rs = [json.loads(l) for l in open(BENCH / "probquery/results" / f)]
        c = statistics.mean(usd(r["usage"]) for r in rs)
        calls = statistics.mean(r["usage"].get("calls", 0) for r in rs)
        sec = statistics.mean(r["seconds"] for r in rs if r.get("seconds"))
        cost = c * n
        price[model, arm] = c
        if model == "sonnet":
            total += cost
        lines.append(
            f"  {model:6s} {arm}: {c:.4f} USD x {n} = {cost:6.2f} USD "
            f"{'(billed 0: ILAAS)' if model == 'qwen' else ''}; "
            f"{calls:.1f} calls and {sec:.0f} s per question, "
            f"{sec * n / 3600:.1f} h with one client ({f}, {len(rs)} records)")
    lines += [f"  sonnet both arms: {total:.2f} USD estimated; budget "
              f"{BUDGET:.0f} USD, 14 per arm (run.py stops an arm when its "
              "records reach it), hard cap 30 USD; at the estimated prices "
              f"the arms would stop near question {int(14 / price['sonnet', 'N'])} (N) "
              f"and {int(14 / price['sonnet', 'S'])} (S) of {n}",
              "  qwen: 0 USD; two clients, one per arm (ILAAS shared: "
              "concurrency 2)"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
