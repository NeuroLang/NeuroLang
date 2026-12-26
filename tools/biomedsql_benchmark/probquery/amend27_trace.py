"""The calls of one record: python amend27_trace.py RESULTS_FOLDER ID. No model call."""
import json
import sys
for line in open(f"results/{sys.argv[1]}/S2.jsonl"):
    r = json.loads(line)
    if r["id"] == sys.argv[2]:
        for s in r["log"]:
            print(f"--- {s['tool']}: {s['thought'][:600]}\n{json.dumps(s['arguments'], ensure_ascii=False)[:1500]}\n=> {s['result'][:900]}")
