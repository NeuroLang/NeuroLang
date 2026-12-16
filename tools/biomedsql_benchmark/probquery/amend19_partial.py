"""Partial readout of the Amendment 19 scored cells (right / records per grid cell); writes results/amend19_partial.txt. No model call."""
import json
from collections import defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent
G = json.load(open(H / "gold_sweep.json")); Q = {q["id"]: q for q in json.load(open(H / "questions_sweep.json"))}
CELLS = [("qwen s1e", "qwen38-27b-ilaas-a19-s1e", "S1"), ("qwen s1x", "qwen38-27b-ilaas-a19-s1x", "S1X"), ("qwen q0", "qwen38-27b-ilaas-a19-q0", "S2"),
         ("qwen qg", "qwen38-27b-ilaas-a19-qg", "S2"), ("qwen s3", "qwen38-27b-ilaas-a19-s3", "S3"), ("sonnet s1e", "sonnet55-anthropic-a19-s1e", "S1"),
         ("sonnet qg", "sonnet55-anthropic-a19-qg", "S2"), ("sonnet s3", "sonnet55-anthropic-a19-s3", "S3")]
cells = sorted({q["template"] for q in Q.values() if q["split"] == "scored"}, key=lambda t: (t.split("-")[0], int(t.split("-")[1])))
out = ["# Amendment 19 partial readout: right / records per cell (scored questions; no answer = wrong)", f"{'cell':10s} " + " ".join(f"{c:>6s}" for c in cells)]
for label, d, f in CELLS:
    p = H / "results" / d / f"{f}.jsonl"
    if not p.exists():
        out.append(f"{label:10s} no records yet"); continue
    n, k = defaultdict(int), defaultdict(int)
    for r in map(json.loads, open(p)):
        q = Q.get(r["id"])
        if not q or q["split"] != "scored": continue
        n[q["template"]] += 1
        k[q["template"]] += r.get("answer") is not None and abs(float(r["answer"]) - G[r["id"]]["gold"]) <= 1e-3
    out.append(f"{label:10s} " + " ".join(f"{k[c]}/{n[c]}".rjust(6) for c in cells))

import re
from collections import Counter
out.append("")
out.append("# Outcomes of the no-answer and wrong records, NeuroLang arms (scored; counts by error class, grid cells F1-8 and above vs below)")
for label, d, f in CELLS:
    if label not in ("qwen q0", "qwen qg", "sonnet qg"): continue
    p = H / "results" / d / f"{f}.jsonl"
    if not p.exists(): continue
    c = {"low": Counter(), "high": Counter()}
    for r in map(json.loads, open(p)):
        q = Q.get(r["id"])
        if not q or q["split"] != "scored": continue
        hi = (q["family"] == "F1" and q["knob"] >= 8) or (q["family"] == "F2" and q["knob"] >= 6)
        ok = r.get("answer") is not None and abs(float(r["answer"]) - G[r["id"]]["gold"]) <= 1e-3
        e = "right" if ok else ("wall-clock stub" if r.get("wall_clock_stub") else ("wrong value" if r.get("answer") is not None else re.sub(r"\d+", "N", (r.get("error") or "no error text"))[:50]))
        c["high" if hi else "low"][e] += 1
    for k in ("low", "high"):
        out.append(f"{label:10s} {k:4s}: " + "; ".join(f"{e} x{n}" for e, n in c[k].most_common()))
(H / "results" / "amend19_partial.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
