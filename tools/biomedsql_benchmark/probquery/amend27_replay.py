"""Amendment 27, no model: the final NeuroLang programs of Amendment 26 again, on the engine of Amendment 27.

    PQ_SET=n6 PQ_N3_TABLES=T python amend27_replay.py    # in the engine's folder; writes results/amend27_replay.txt

What the corrections of the engine change on known programs, before any new run. Post hoc for Amendment 26."""
import json
import sys
from collections import Counter
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "n5"))
import n3_harness as h  # noqa: E402
import programs_n5 as g  # noqa: E402
from score_lists import close  # noqa: E402

gold, nl, done, moved, why = json.load(open(H / "gold_n5.json")), h.build(), {}, Counter(), Counter()
for k in (1, 2, 3):
    for r in map(json.loads, open(H / f"results/qwen38-27b-ilaas-a26-qgs-r{k}/S2.jsonl")):
        q, want = r.get("final_query"), gold[r["id"]]["gold"]
        before = "right" if close(r["answer"], want) else "wrong"
        if not q:
            moved[before, "no program"] += 1
            continue
        if q not in done:
            try:
                done[q] = g.answer(nl, q), ""
            except Exception as e:
                done[q] = None, f"{type(e).__name__}: {str(e)[:90]}"
        a, error = done[q]
        moved[before, "refused" if error else "right" if close(a, want) else "wrong"] += 1
        why[error] += bool(error)
out = ["# Amendment 27, written by amend27_replay.py: the final programs of Amendment 26, new syntax, on the new engine"]
out += [f"  {b} in Amendment 26, {a} now: {n}" for (b, a), n in sorted(moved.items())]
out += [f"  refused with {e}: {n}" for e, n in why.most_common() if n]
(H / "results/amend27_replay.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
