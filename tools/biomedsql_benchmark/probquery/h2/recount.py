"""Post hoc: right answers from wrong programs, counted again with the 20 databases of tangled.py.

    python h2/recount.py        # labels/stored_tangled.jsonl.gz to right_by_luck_posthoc.json

Only tables of the MeSH hierarchy and of indications differ there, so only the stored programs on them ran again: those
labelled faithful on the first 81 databases (faithful.json). NeuroLang programs ran in the present syntax (given.py).
"""
import collections
import json
from pathlib import Path

from faithful import agree, answered
from posthoc import load

H = Path(__file__).resolve().parent


def main():
    first = json.load(open(H / "faithful.json"))
    gold, _ = load("tangled")
    _, val = load("stored_tangled")
    wrong = []
    for k, rec in sorted(val.items()):
        ok, n, _ = agree({d: r for d, r in answered(rec).items() if (k.split("|")[0], d) in gold}, gold, k.split("|")[0])
        assert n >= 10 and first[k] == "faithful", k
        if ok < n:
            wrong.append(k)
    out = collections.defaultdict(lambda: {"right answers": 0, "wrong programs, 81 databases": 0, "wrong programs, 101 databases": 0})
    changed = collections.defaultdict(list)
    for o in json.load(open(H / "candidates.json")):
        for lang, ps in o["programs"].items():
            for j, p in enumerate(ps):
                k = f"{o['id']}|{lang}|{j}"
                if p["right"] and k in first:
                    who = ("sonnet " if p["run"].startswith("sonnet") else "qwen ") + lang
                    out[who]["right answers"] += 1
                    out[who]["wrong programs, 81 databases"] += first[k] == "unfaithful"
                    out[who]["wrong programs, 101 databases"] += first[k] == "unfaithful" or k in wrong
                    if k in wrong:
                        changed[who].append(k)
    json.dump({"counts": out, "newly wrong": changed, "programs run again": len(val)},
              open(H / "right_by_luck_posthoc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
