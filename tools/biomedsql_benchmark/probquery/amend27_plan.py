"""Amendment 27: the cost, the time and the precision to expect, from the files of Amendments 19 and 26. No model call.
uv run --no-sync python amend27_plan.py    # writes results/amend27_plan.txt"""
import json
from pathlib import Path

import numpy as np

from arms import PRICE
from score_lists import close

H = Path(__file__).resolve().parent
qs = json.load(open(H / "questions_n6.json"))
n, d = sum(q["split"] == "scored" for q in qs), sum(q["split"] == "dev" for q in qs)
gold = json.load(open(H / "gold_n5.json"))
read = lambda f: [json.loads(x) for x in open(H / "results" / f)]
mean = lambda rs, k: np.mean([r["usage"].get(k) or 0 for r in rs if r["usage"].get("calls")])
ARMS = {"SQL with the advice": ("s1ep", "s1e", "S1"), "NeuroLang": ("qgs", "qg", "S2")}
a26 = {a: [read(f"qwen38-27b-ilaas-a26-{a}-r{k}/{p}.jsonl") for k in (1, 2, 3)] for a, _, p in ARMS.values()}
out = [f"# Amendment 27, plan (amend27_plan.py; no model call): {n} scored and {d} development questions, two arms",
       f"Sonnet 5.5, list price {PRICE['input']:.0f} USD per million input tokens and {PRICE['output']:.0f} per million output tokens, no discount for cached input",
       "tokens per question = those of Qwen in Amendment 26 x (Sonnet / Qwen in Amendment 19, same arm); at most = those of Qwen in Amendment 26"]
expected = most = hours = 0
for name, (a, b, p) in ARMS.items():
    flat, son, qwen = sum(a26[a], []), read(f"sonnet55-anthropic-a19-{b}/{p}.jsonl"), read(f"qwen38-27b-ilaas-a19-{b}/{p}.jsonl")
    token = {k: mean(flat, k) for k in PRICE}
    e = sum(token[k] * mean(son, k) / mean(qwen, k) * PRICE[k] for k in PRICE) / 1e6
    m = sum(token[k] * PRICE[k] for k in PRICE) / 1e6
    expected, most = expected + e, most + m
    hours += np.mean([r.get("seconds", 900) for r in flat]) * (3 * n + d) / 3600
    out.append(f"  {name}: {e:.4f} USD per question expected, {m:.4f} at most")
for k in (1, 3):
    out.append(f"  development and {k} run{'s' * (k > 1)}: {expected * (d + n * k):.2f} USD expected, {most * (d + n * k):.2f} at most")
out.append(f"Qwen: billed 0 USD (ILAAS); three runs and development, {hours / 4:.1f} h with four clients")
kind = {i: gold[i]["kind"] for i in {r["id"] for r in a26["qgs"][0]}}
right = {a: [{r["id"]: float(bool(close(r["answer"], gold[r["id"]]["gold"]))) for r in rs} for rs in v] for a, v in a26.items()}
half = lambda x, y: 1.96 * np.sqrt(np.mean([np.var([x[i] - y[i] for i in kind if kind[i] == k], ddof=1) for k in set(kind.values())]) / n)
avg = lambda v: {i: np.mean([r[i] for r in v]) for i in kind}
out += ["Half-width of the 95% interval of NeuroLang minus SQL, from the spread of Qwen in Amendment 26:",
        f"  one run {np.mean([half(right['qgs'][k], right['s1ep'][k]) for k in range(3)]):.3f}, three runs {half(avg(right['qgs']), avg(right['s1ep'])):.3f}"]
(H / "results/amend27_plan.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
