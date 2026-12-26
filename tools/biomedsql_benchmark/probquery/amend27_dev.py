"""Amendment 27: right answers on the 12 development questions, one run, a check of the files and not a result.
Writes results/amend27_dev.txt. No model call."""
import json
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n6.json"))
lines = ["# Amendment 27, written by amend27_dev.py: 12 development questions, one run, not a result"]
for tag, f, name in (("sonnet55-anthropic-a27-s1ep", "S1", "Sonnet 5.5, SQL with the advice"), ("sonnet55-anthropic-a27-qgs", "S2", "Sonnet 5.5, NeuroLang"),
                     ("qwen38-27b-ilaas-a27-s1ep", "S1", "qwen-3.8-27b, SQL with the advice"), ("qwen38-27b-ilaas-a27-qgs", "S2", "qwen-3.8-27b, NeuroLang")):
    rs = [json.loads(x) for x in open(H / f"results/{tag}/dev/{f}.jsonl")]
    ok = [r["id"] for r in rs if close(r.get("answer"), gold[r["id"]]["gold"])]
    none = [r["id"] for r in rs if r.get("answer") is None]
    wrong = [r["id"] for r in rs if r["id"] not in ok + none]
    lines.append(f"{name}: {len(ok)} of {len(rs)} right; wrong {', '.join(wrong) or 'none'}; no answer {', '.join(none) or 'none'}")
(H / "results/amend27_dev.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
