"""Amendment 26: right answers on the 24 development questions, one run, a check of the files and not a result.
Writes results/amend26_dev.txt. No model call."""
import json
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n5.json"))
lines = ["# Amendment 26, written by amend26_dev.py: 24 development questions, one run, not a result"]
for arm, f, name in (("s1ep", "S1", "SQL with the advice"), ("qgt", "S2", "NeuroLang, earlier syntax"),
                     ("qgs", "S2", "NeuroLang, // always given")):
    rs = [json.loads(x) for x in open(H / f"results/qwen38-27b-ilaas-a26-{arm}/dev/{f}.jsonl")]
    ok = [r["id"] for r in rs if close(r.get("answer"), gold[r["id"]]["gold"])]
    none = [r["id"] for r in rs if r.get("answer") is None]
    wrong = [r["id"] for r in rs if r["id"] not in ok + none]
    lines.append(f"{name}: {len(ok)} of {len(rs)} right; wrong {', '.join(wrong) or 'none'}; no answer {', '.join(none) or 'none'}")
(H / "results/amend26_dev.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
