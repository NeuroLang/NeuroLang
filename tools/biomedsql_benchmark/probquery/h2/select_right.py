"""Choose the right programs: four questions per template and one faithful program per language for each.

    python h2/select_right.py     # faithful.json, candidates.json, repaired.json -> bases.json

The rule has no judgement in it. Questions are ranked by the number of languages in which the agent's own program is
faithful, ties by the order of the question files, and the first four are taken; edits.py plants errors in the first two. For each language the program is the
agent's own for that question if one is faithful (the first run), else the first faithful program of the template whose
constants can be replaced (``family.transplant``), else the repaired program of repaired.json. Comments are removed.
"""
import collections
import json
import re
from pathlib import Path

from family import transplant
from items import items

H = Path(__file__).resolve().parent
TEMPLATES = ("P2a P2c P3a P3b P3c P4a P4b P4c P4d P4e P5a P5b P5c P5d P6a P6b P6c P6d P7b P7c "
             "H1 H2 H3 H6 H7 H8 H12 H13 H14").split()        # those of mutants.py; P7a reads a wide table
LANGS = ("sql", "provsql", "neurolang")
PAIRED, EXTRA = 2, 2        # questions per template with planted errors, and with a right program only


def bare(text):
    text = re.sub(r"--[^\n]*", "", text)
    return "\n".join(l.rstrip() for l in text.strip().splitlines() if l.strip()).rstrip(";").rstrip()


def questions():
    out = collections.defaultdict(dict)
    for s, f in (("o", "questions.json"), ("f", "questions_fresh.json"), ("h", "questions_hard.json")):
        for q in json.load(open(H.parent / f)):
            if q["split"] == "scored" and q["level"] != "P1":
                out[q["template"]][f"{s}:{q['id']}"] = q
    return out


def main():
    run = {f"{o['id']}|{a}|{j}": p["run"] for o in json.load(open(H / "candidates.json"))
           for a, ps in o["programs"].items() for j, p in enumerate(ps)}
    text = {i["key"]: i["text"] for i in items}
    faithful = collections.defaultdict(list)            # (template, lang) -> [(question, key)]
    label = json.load(open(H / "faithful.json"))
    for k in (i["key"] for i in items if label.get(i["key"]) == "faithful" and run[i["key"]].startswith("qwen")):
        q, lang, _ = k.split("|")
        faithful[q.split(":")[1].split("-")[0], lang].append((q, k))
    repaired = json.load(open(H / "repaired.json")) if (H / "repaired.json").exists() else {}
    out = []
    for t, qs in questions().items():
        if t not in TEMPLATES:
            continue
        order = list(qs)
        own = lambda q: sum(any(a == q for a, _ in faithful[t, l]) for l in LANGS)
        for rank, q in enumerate(sorted(order, key=lambda q: (-own(q), order.index(q)))[:PAIRED + EXTRA]):
            for lang in LANGS:
                mine = [k for a, k in faithful[t, lang] if a == q]
                rec = {"question": q, "template": t, "lang": lang, "extra": rank >= PAIRED}
                if mine:
                    rec.update(origin="own", source=mine[0], text=bare(text[mine[0]]))
                else:
                    for a, k in faithful[t, lang]:
                        new = transplant(bare(text[k]), qs[a]["params"], qs[q]["params"])
                        if new:
                            rec.update(origin="transplanted", source=k, text=new)
                            break
                    else:
                        r = repaired.get(f"{t}|{lang}")
                        if r:
                            rec.update(origin="repaired", source=r["source"],
                                       text=transplant(r["text"], qs[r["question"]]["params"], qs[q]["params"]))
                out.append(rec)
    json.dump(out, open(H / "bases.json", "w"), indent=1)
    print(collections.Counter((r["lang"], r.get("origin", "none")) for r in out))
    print("none:", sorted({(r["template"], r["lang"]) for r in out if "origin" not in r}))


if __name__ == "__main__":
    main()
