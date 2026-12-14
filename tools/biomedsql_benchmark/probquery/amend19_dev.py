"""Amendment 19 dev gate, from the dev result files only (no model call).

    python amend19_dev.py   # writes results/amend19_dev.txt

Per cell: each dev question's outcome (right / wrong value / no answer + error),
and the gate: every arm answers (any numeric answer, right or wrong) at least half
of the dev questions of the lowest knob values (F1-2, F2-3, F3-2) without a harness
error. A wall-clock stub of the runner watchdog counts as no answer."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
GOLD = json.load(open(HERE / "gold_sweep.json"))
QS = {q["id"]: q for q in json.load(open(HERE / "questions_sweep.json"))}
DEV = [i for i, q in QS.items() if q["split"] == "dev"]
LOW = [i for i in DEV if QS[i]["template"] in ("F1-2", "F2-3", "F3-2")]
CELLS = [("qwen q0", "qwen38-27b-ilaas-a19-q0", "S2"), ("qwen qg", "qwen38-27b-ilaas-a19-qg", "S2"),
         ("qwen s1e", "qwen38-27b-ilaas-a19-s1e", "S1"), ("qwen s1x", "qwen38-27b-ilaas-a19-s1x", "S1X"),
         ("qwen s3", "qwen38-27b-ilaas-a19-s3", "S3"), ("sonnet s1e", "sonnet55-anthropic-a19-s1e", "S1"),
         ("sonnet qg", "sonnet55-anthropic-a19-qg", "S2"), ("sonnet s3", "sonnet55-anthropic-a19-s3", "S3")]
out = ["# Amendment 19 dev results (amend19_dev.py; dev questions never scored)",
       f"dev questions: {len(DEV)}; lowest-knob dev questions (gate): {', '.join(LOW)}"]
for label, folder, arm in CELLS:
    p = RES / folder / "dev" / f"{arm}.jsonl"
    if not p.exists():
        out.append(f"\n{label}: no dev file")
        continue
    recs = {r["id"]: r for r in map(json.loads, open(p))}
    out.append(f"\n{label}: {len(recs)} of {len(DEV)} dev records")
    ans_low = 0
    for i in DEV:
        r = recs.get(i)
        if r is None:
            out.append(f"  {i:9s} no record")
            continue
        g = GOLD[i]["gold"]
        a = r.get("answer")
        status = "no answer" if a is None else ("right" if abs(float(a) - g) <= 1e-3 else "wrong")
        if a is not None and i in LOW:
            ans_low += 1
        out.append(f"  {i:9s} {status:9s} answer {a} gold {g:.6f} steps {r.get('steps')} "
                   f"{(r.get('error') or '')[:70]}{' [wall-clock stub]' if r.get('wall_clock_stub') else ''}")
    out.append(f"  gate: answered {ans_low} of {len(LOW)} lowest-knob dev questions "
               f"-> {'OK' if 2 * ans_low >= len(LOW) else 'FAIL'}")
(RES / "amend19_dev.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
