"""Table of the STOP 1 report of Amendment 18 (Part A), from the files.

    python stop1_hard.py > results/amend18_stop1.txt

Per template: levers, the author's sentence, the lineage rows and the gold
range over its 9 instances, two example questions with their gold, and the
capability of the two engines (``results/amend18_check_lifted.txt``: the lifted
solvers; ``results/amend18_check_provsql.txt``: ProvSQL; first-run H14 errors
are superseded by the rerun block).
"""

import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVER_NAMES = {1: "shared lineage", 2: "large lineage", 3: "recursion",
               4: "negation/alternation", 5: "overlapping conditional",
               6: "comparison", 7: "paraphrase"}


def summary(path, third):
    out, on = {}, False
    for line in (HERE / path).read_text().splitlines():
        if line.startswith("SUMMARY"):
            on = True
            continue
        m = re.match(r"(H\d+): (\d+) / (\d+) / (\d+) / (\d+)", line)
        if on and m:
            out[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    return out


def main():
    import questions_hard

    Q = json.load(open(HERE / "questions_hard.json"))
    G = json.load(open(HERE / "gold_hard.json"))
    lifted = summary("results/amend18_check_lifted.txt", "refused")
    prov = summary("results/amend18_check_provsql.txt", "error")
    by = defaultdict(list)
    for q in Q:
        by[q["template"]].append(q)
    lever_count = defaultdict(list)
    for t, qs in by.items():
        levers, sentence = questions_hard.LEVER[t]
        for lv in levers:
            lever_count[lv].append(t)
        rows = [G[q["id"]]["lineage"] for q in qs]
        gold = [G[q["id"]]["gold"] for q in qs]
        print(f"{t}  levers {list(levers)}  rows {min(rows)}-{max(rows)}  "
              f"gold {min(gold):.2f}-{max(gold):.2f}")
        print(f"  {sentence}")
        for q in qs[:2]:
            print(f"  {q['id']} (gold {G[q['id']]['gold']:.6f}, "
                  f"{G[q['id']]['lineage']} rows): {q['question']}")
        l = lifted.get(t)
        p = prov.get(t)
        print("  lifted solvers (ok/wrong/refused/n): "
              + (" / ".join(map(str, l)) if l else "-")
              + "   ProvSQL (ok/wrong/error/n): "
              + (" / ".join(map(str, p)) if p else "-"))
    print()
    for lv, ts in sorted(lever_count.items()):
        print(f"lever {lv} ({LEVER_NAMES[lv]}): {len(ts)} templates: {', '.join(ts)}")


if __name__ == "__main__":
    main()
