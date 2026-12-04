"""The dev gate of PROTOCOL.md, Amendment 16 (as s10_devcheck.py, for every arm):
exits non-zero if the dev file is incomplete, a record holds a harness or model
exception, the probabilities changed (S3 records), or fewer than half the dev
questions were answered. Accuracy is not looked at.

    PQ_SET=mesh python a16_devcheck.py results/<tag>/dev/<ARM>.jsonl
"""
import json
import sys

from arms import qfile

recs = [json.loads(l) for l in open(sys.argv[1])]
dev = [q for q in json.load(open(qfile("questions"))) if q["split"] == "dev"]
problems = []
if {r["id"] for r in recs} != {q["id"] for q in dev}:
    problems.append(f"{len(recs)} records for {len(dev)} dev questions")
exc = [r["id"] for r in recs if any(k in (r.get("error") or "") for k in
       ("Traceback", "Error:", "Exception", "LLMError"))
       and not (r.get("error") or "").startswith(("final query", "no "))]
if exc:
    problems.append(f"harness or model errors: {exc}")
if any("probabilities_unchanged" in r for r in recs) and not all(
        r.get("probabilities_unchanged") for r in recs):
    problems.append("probabilities changed")
answered = sum(r["answer"] is not None for r in recs)
if answered < len(recs) / 2:
    problems.append(f"only {answered}/{len(recs)} answered")
print("dev check:", "OK" if not problems else problems,
      f"({answered}/{len(recs)} answered)")
sys.exit(1 if problems else 0)
