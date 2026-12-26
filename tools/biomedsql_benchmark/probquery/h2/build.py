"""The items of the experiment: 58 questions, a right program and up to two planted errors in each language.

    python h2/build.py programs            # bases.json + edits.py -> test_items.json, to be run by label.py
    python h2/build.py reals STORED        # the real errors in NeuroLang, to be run again in the present syntax
    python h2/build.py items LABELS STORED # keeps what the runs confirm -> items.json, build.json (what was dropped)

A right program is kept if it equals the enumerated value of the question on every database, and a wrong one if it
equals the value of its event on every altered database and that event differs from the question on at least one. An error stays
only if it holds in the three languages, and a question only if its three right programs do, so the sets are matched.
"""
import collections
import json
import random
import sys
from pathlib import Path

from edits import PLANTED, apply
from given import given
from faithful import agree, answered, equal, load
from select_right import bare, questions

H = Path(__file__).resolve().parent
LANGS = ("sql", "provsql", "neurolang")


def written(lang, text):
    """The program as the checker reads it, and as it is run for its label."""
    return given(text) if lang == "neurolang" else text


def programs():
    out = []
    for b in json.load(open(H / "bases.json")):
        head = {"question": b["question"], "template": b["template"], "lang": b["lang"], "origin": b["origin"]}
        out.append({**head, "key": f"{b['question']}|{b['lang']}|right", "error": None, "text": written(b["lang"], b["text"])})
        for e, edit in PLANTED[b["question"], b["lang"]].items():
            text = apply(b["text"], edit)
            assert text != b["text"], (b["question"], b["lang"], e)
            out.append({**head, "key": f"{b['question']}|{b['lang']}|{e}", "error": e, "text": written(b["lang"], text)})
    json.dump(out, open(H / "test_items.json", "w"), indent=0)
    print(collections.Counter((i["lang"], bool(i["error"])) for i in out))


def real(*labels, per=30, seed=0):
    """Wrong programs that the author model wrote by itself: qwen's stored programs with a wrong value on at least one
    database. "real: wrong answer" was wrong on the stored tables, "real: right by luck" was right there. A random
    sample of at most *per* of each group and language, at most one per question and distinct in their text."""
    gold, val = load(*labels)
    text = {i["key"]: i["text"] for i in json.load(open(H / "stored_items.json"))}
    pool = collections.defaultdict(dict)
    for o in json.load(open(H / "candidates.json")):
        for lang, ps in o["programs"].items():
            for j, p in enumerate(ps):
                k = f"{o['id']}|{lang}|{j}"
                if k in text and p["answered"] and p["run"].startswith("qwen") and any(
                        "value" in r and gold[o["id"], db].get("gold") == gold[o["id"], db].get("gold") is not None
                        and not equal(r["value"], gold[o["id"], db]["gold"]) for db, r in val[k].items()):
                    group = "real: right by luck" if p["right"] else "real: wrong answer"
                    pool[group, lang].setdefault(o["id"], {
                        "item": k, "kind": "real", "lang": lang, "template": o["template"], "error": group,
                        "question": o["id"], "origin": "own", "question_text": o["question"], "text": written(lang, bare(text[k]))})
    rng = random.Random(seed)
    print({k: len(v) for k, v in sorted(pool.items())})
    return [i for k in sorted(pool) for i in rng.sample(list(pool[k].values()), min(per, len(pool[k])))]


def items(labels, stored):
    gold, val = load(labels)
    texts = {q: v["question"] for t in questions().values() for q, v in t.items()}
    progs = json.load(open(H / "test_items.json"))
    bad, holds = [], collections.defaultdict(set)
    for i in progs:
        q, e = i["question"], i["error"]
        rec = {db: r for db, r in answered(val[i["key"]]).items() if not (e and db == "db00")}
        # the stored rows of probability 1 break the odds p / (1 - p) of a derivation
        ok, n, err = agree(rec, gold, q, e or "gold")
        differs = not e or any(not equal(v[e], v["gold"]) for (k, db), v in gold.items()
                               if k == q and v and v["gold"] == v["gold"] and v[e] == v[e])
        if ok == n >= 10 and differs:
            holds[q, e].add(i["lang"])
        else:
            why = "same event on every database" if not differs else next(
                (r["error"][:160] for r in rec.values() if "error" in r), "value")
            bad.append({"key": i["key"], "equal": ok, "databases": n, "errors": err, "why": why})
    full = lambda q, e: len(holds[q, e]) == len(LANGS)
    keep = [i for i in progs if full(i["question"], None) and full(i["question"], i["error"])]
    keep = [{"item": i["key"], "kind": "planted" if i["error"] else "right", **{k: i[k] for k in (
        "lang", "template", "error", "question", "origin")}, "question_text": texts[i["question"]], "text": i["text"]} for i in keep]
    keep += real(*stored.split(","))
    was = load(*stored.split(","))[1]
    for i in keep:          # the rewritten programs have the values of the stored ones
        if i["kind"] == "real" and i["lang"] == "neurolang":
            new, old = answered(val[i["item"]]), was[i["item"]]
            both = [db for db in new if "value" in new[db] and "value" in old.get(db, {})]
            same = sum(equal(new[db]["value"], old[db]["value"]) for db in both)
            if same < len(both) or len(both) < 10:
                bad.append({"key": i["item"], "equal": same, "databases": len(both), "errors": 0, "why": "differs from the stored program"})
    json.dump(keep, open(H / "items.json", "w"), indent=0)
    counts = collections.Counter(f"{i['kind']} {i['lang']}" for i in keep)
    json.dump({"items": counts, "questions": len({i["question"] for i in keep}), "templates": len({i["template"] for i in keep}),
               "candidates": len(progs), "databases": len({db for _, db in gold}),
               "not confirmed": bad}, open(H / "build.json", "w"), indent=1)
    print(counts)
    for b in bad:
        print(b)


def reals(*stored):
    json.dump([{"key": i["item"], "lang": i["lang"], "text": i["text"]} for i in real(*stored) if i["lang"] == "neurolang"],
              open(H / "real_items.json", "w"), indent=0)


if __name__ == "__main__":
    {"programs": programs, "reals": reals, "items": items}[sys.argv[1]](*sys.argv[2:])
