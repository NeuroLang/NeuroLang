"""Amendment 26: the cost, the time and the precision to expect, from the files of Amendment 25. No model call.
uv run --no-sync python amend26_plan.py    # writes results/amend26_plan.txt"""
import json
from pathlib import Path

import numpy as np

from score_lists import close

H = Path(__file__).resolve().parent
qs = json.load(open(H / "questions_n5.json"))
n, d, RUNS = sum(q["split"] == "scored" for q in qs), sum(q["split"] == "dev" for q in qs), 3
gold = json.load(open(H / "gold_n4.json"))
read = lambda arm, k: [json.loads(x) for x in open(H / f"results/qwen38-27b-ilaas-a25-{arm}-r{k}/{'S1' if arm == 's1ep' else 'S2'}.jsonl")]
recs = {a: [r for k in range(1, 4) for r in read(a, k)] for a in ("s1ep", "qgt")}
out = [f"# Amendment 26, plan (amend26_plan.py; no model call): {n} scored and {d} development questions"]
hours = 0
for name, arm, k in (("SQL with the advice", "s1ep", 1), ("NeuroLang", "qgt", 2)):
    s = np.mean([r.get("seconds", 900) for r in recs[arm]])
    hours += (h := s * k * (n * RUNS + d) / 3600)
    out.append(f"  {name}: {k} arms x ({n} x {RUNS} + {d}) questions x {s:.0f} s = {h:.1f} h with one client")
out.append(f"  billed 0 USD (ILAAS); {hours / 4:.1f} h with four clients")
share = {a: {i: np.mean([close(r["answer"], gold[i]["gold"]) if r["answer"] is not None else 0 for r in rs if r["id"] == i])
             for i in {r["id"] for r in rs}} for a, rs in recs.items()}
diff, kind = {i: share["qgt"][i] - share["s1ep"][i] for i in share["qgt"]}, {i: gold[i]["kind"] for i in share["qgt"]}
sd = np.sqrt(np.mean([np.var([v for i, v in diff.items() if kind[i] == k], ddof=1) for k in set(kind.values())]))
two = np.mean([v for i, v in share["qgt"].items() if kind[i] in ("twoplus", "expected")])
out += [f"  half-width of the 95% interval between NeuroLang and SQL with {n} questions, from the spread of Amendment 25: {1.96 * sd / n ** .5:.3f}",
        f"  counts and expected numbers: NeuroLang right on {two:.3f} of them in Amendment 25, so the overall share can rise by {(1 - two) / 6:.3f} at most through them"]
(H / "results/amend26_plan.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
