"""Amendment 25, post hoc (not in the protocol): the form of the wrong programs of the new NeuroLang. No model call.
Writes results/amend25_posthoc.txt.

In COUNT(x) >= k // a // b (and EXPECT[f // a // b]) the first // comes before the event and the second one before what is
known; in PROB[a // b] the only // comes before what is known. "Read as given": a final program with a count or an
expected value and one // alone, that chooses a study after it."""
import json
import re
from collections import Counter
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n4.json"))
form, right, wrong, by_type = Counter(), Counter(), Counter(), Counter()
for k in (1, 2, 3):
    for line in open(H / f"results/qwen38-27b-ilaas-a25-qgt-r{k}/S2.jsonl"):
        r = json.loads(line)
        q = " ".join((r["final_query"] or "").split())
        three = [c for c in re.findall(r"(?:PROB|EXPECT)\[[^\]]*\]", q) if "COUNT(" in c or c.startswith("EXPECT")]
        given = any(c.count("//") == 1 and "selected_study(" in c for c in three)
        f = ("count or expected value, one //, the study after it" if given else
             "count or expected value, other" if three else "PROB of an event")
        ok = close(r["answer"], gold[r["id"]]["gold"])
        (right if ok else wrong)[f] += 1
        if not ok and given:
            by_type[gold[r["id"]]["kind"]] += 1
n = sum(wrong.values())
out = [f"# Amendment 25, written by amend25_posthoc.py, post hoc: new NeuroLang, 288 final programs, {n} wrong"]
out += [f"{f}: {right[f]} right, {wrong[f]} wrong" for f in sorted({*right, *wrong}, key=lambda f: -wrong[f])]
out.append("wrong of the first form by type: " + ", ".join(f"{t} {c}" for t, c in by_type.most_common()))
(H / "results/amend25_posthoc.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
