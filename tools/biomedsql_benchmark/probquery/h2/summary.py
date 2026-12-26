"""How often a stored answer that was right on the stored tables is right for the question: labels of the stored programs.

    python h2/summary.py LABELS...      # faithful.json, right_by_luck.json
"""
import collections
import json
import sys
from pathlib import Path

from faithful import agree, answered, load

H = Path(__file__).resolve().parent


def main(*labels):
    gold, val = load(*labels)
    programs = {f"{o['id']}|{a}|{j}": (o, p) for o in json.load(open(H / "candidates.json"))
                for a, ps in o["programs"].items() for j, p in enumerate(ps)}
    label, table, errors = {}, collections.defaultdict(collections.Counter), collections.Counter()
    for k, rec in val.items():
        o, p = programs[k]
        q, lang, _ = k.split("|")
        rec = answered(rec)
        ok, n, err = agree(rec, gold, q)
        label[k] = "undecided" if n < 10 else "faithful" if ok == n else "unfaithful"
        who = "sonnet" if p["run"].startswith("sonnet") else "qwen"
        table[f"{who} {o['set']} {lang} {'right' if p['right'] else 'wrong' if p['answered'] else 'no answer'}"][label[k]] += 1
        if err and p["right"]:
            errors[lang, next(r["error"] for r in rec.values() if "error" in r)[:110]] += 1
    json.dump(label, open(H / "faithful.json", "w"), indent=0)
    json.dump(table, open(H / "right_by_luck.json", "w"), indent=1)
    for k in sorted(table):
        print(k, dict(table[k]))
    for e in errors.most_common(12):
        print(e)


if __name__ == "__main__":
    main(*sys.argv[1:])
