"""Draft amendment 25: the cost, the time, the precision to expect and the ProvSQL check, from earlier result files.
No model call.  uv run --no-sync python amend25_plan.py"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from score_lists import close

H = Path(__file__).resolve().parent
qs = json.load(open(H / "questions_n4.json"))
n, d, RUNS = sum(q["split"] == "scored" for q in qs), sum(q["split"] == "dev" for q in qs), 3
read = lambda f: [json.loads(l) for l in open(H / "results" / f)]
mean = lambda v: sum(v) / len(v)
out = [f"# Draft amendment 25, plan (amend25_plan.py; no model call): {n} scored and {d} development questions"]
hours = 0
for arm, f, k in (("SQL", "qwen38-27b-ilaas-a23-s1e-r1/S1.jsonl", 2), ("NeuroLang", "qwen38-27b-ilaas-a23-qg-r1/S2.jsonl", 2)):
    s = mean([r["seconds"] for r in read(f)])
    h = s * k * (n * RUNS + d) / 3600
    hours += h
    out.append(f"  qwen {arm}: {k} arms x ({n} x {RUNS} + {d}) questions x {s:.0f} s = {h:.1f} h with one client   ({f})")
out.append(f"  qwen: billed 0 USD (ILAAS); {hours / 4:.1f} h with four clients")
total = 0
for arm, f in (("QG+", "sonnet55-anthropic-a19-qg/S2.jsonl"), ("S1E+", "sonnet55-anthropic-a19-s1e/S1.jsonl")):
    m = mean([r["usage"]["list_cost"] for r in read(f) if "list_cost" in r.get("usage", {})])
    total += m * n
    out.append(f"  sonnet {arm}: {m:.4f} USD x {n} = {m * n:.2f} USD, one run   ({f})")
out.append(f"  sonnet total: {total:.2f} USD, one run; proposed cap {5 * -(-total * 1.1 // 5):.0f} USD")
gold = {k: v["gold"] for k, v in json.load(open(H / "gold_n3.json")).items()}
share, level = {}, {}
for arm, name in (("QG", "qg"), ("S1E", "s1e")):
    for run in (1, 2, 3):
        for r in read(f"qwen38-27b-ilaas-a23-{name}-r{run}/{'S2' if name == 'qg' else 'S1'}.jsonl"):
            ok = r["answer"] is not None and close(r["answer"], gold[r["id"]])
            share.setdefault(arm, {}).setdefault(r["id"], []).append(ok)
            level[r["id"]] = r["level"]
v = {i: mean(share["QG"][i]) - mean(share["S1E"][i]) for i in level}
sd = np.sqrt(mean([np.var([v[i] for i in v if level[i] == k], ddof=1) for k in sorted(set(level.values()))]))
out.append(f"  precision to expect: amendment 23, NeuroLang minus SQL {mean(list(v.values())):+.3f}, standard deviation of a "
           f"question's difference within types {sd:.3f}; half-width of the 95% interval with {n} questions {1.96 * sd / n ** .5:.3f}")
(H / "results/amend25_plan.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))

rows = json.load(open(H / "results/amend25_provsql.json"))
n_way = Counter(r["way"] for r in rows)
right = Counter(r["way"] for r in rows if r["value"] is not None and close(r["value"], r["gold"]))
fail = Counter(r["way"] for r in rows if r["error"])
txt = ["# ProvSQL master c05680a60 on the 80 questions of amendment 23, no model (n3/provsql_n3.py, amend25_plan.py)"] + [
    f"  {w}: {right[w]} right of {n_way[w]}, {fail[w]} refused" for w in n_way]
(H / "results/amend25_provsql.txt").write_text("\n".join(txt) + "\n")
print("\n".join(txt))
