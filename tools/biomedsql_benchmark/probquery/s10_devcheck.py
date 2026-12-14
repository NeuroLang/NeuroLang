"""The dev gate of PROTOCOL.md, amendment 10: is the S3 harness working?
Exits non-zero (and the scored clients, dependent on the dev job, never
start) if the dev file is incomplete, a record holds a harness exception,
the probabilities changed, or fewer than half the questions were answered.
Accuracy is not looked at.

    python s10_devcheck.py results/<tag>/dev/S3.jsonl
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
if not all(r.get("probabilities_unchanged") for r in recs):
    problems.append("probabilities changed")
answered = sum(r["answer"] is not None for r in recs)
if answered < len(recs) / 2:
    problems.append(f"only {answered}/{len(recs)} answered")
print("dev check:", "OK" if not problems else problems,
      f"({answered}/{len(recs)} answered)")
sys.exit(1 if problems else 0)
