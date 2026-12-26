"""Amendment 27b: the failures of NeuroLang so far, to be read during the runs. Reads only the NeuroLang records. No model call.
python amend27_failures.py [SEEN_FILE]    # prints those not in SEEN_FILE and adds them to it"""
import json
import sys
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n6.json"))
text = {q["id"]: q["question"] for q in json.load(open(H / "questions_n6.json"))}
seen = Path(sys.argv[1]) if len(sys.argv) > 1 else None
old = set(seen.read_text().splitlines()) if seen and seen.exists() else set()
for p in sorted(H.glob("results/*-a27-qgs-r*/S2.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line) if line.endswith("}") else None
        name = r and f"{p.parent.name} {r['id']}"
        if r and name not in old and not close(r["answer"], gold[r["id"]]["gold"]):
            print(f"\n## {name}: {r['answer']}, reference {gold[r['id']]['gold']:.6g}\n{text[r['id']]}\n{r.get('final_query')}\n{r.get('error') or ''}")
            if seen:
                seen.open("a").write(name + "\n")
