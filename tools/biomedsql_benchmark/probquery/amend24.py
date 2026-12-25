"""Amendment 24: the reading that stops the runs, and the final program of each wrong answer. No model call.

    python amend24.py    # writes results/amend24_analysis.txt and results/amend24_wrong.txt

NeuroLang on master, run 1, against the mean of the three SQL runs of Amendment 23, and against its three NeuroLang runs.
95 % intervals from 10,000 draws of questions within types, seed 24. ``cause`` is that of amend23_posthoc.py.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from score_lists import close

H = Path(__file__).resolve().parent
qs = {q["id"]: q for q in json.load(open(H / "questions_n3.json")) if q["split"] == "scored"}
gold = json.load(open(H / "gold_n3.json"))
N = json.load(open(H / "results/amend23_build_schaefer400.json"))["n_train"]
ids = list(qs)
kind = np.array([gold[i]["kind"] for i in ids])


def cause(r):
    g, a = gold[r["id"]], r.get("answer")
    if close(a, g["gold"]):
        return "right"
    if a is None:
        return "no answer"
    if "selected_study" not in (r.get("final_query") or ""):
        return "no study chosen"
    joint = g["gold"] * g["n_train"] / N
    return "joint" if g["kind"] not in ("given", "reverse") and abs(a - joint) <= 0.05 * joint else "other"


def load(tag, f):
    rs = {r["id"]: r for r in map(json.loads, open(H / "results" / f"qwen38-27b-ilaas-{tag}" / f"{f}.jsonl"))}
    assert set(rs) == set(ids), (tag, len(rs))
    return [rs[i] for i in ids]


runs = {"master": [load("a24-qg-r1", "S2")], "nl23": [load(f"a23-qg-r{k}", "S2") for k in (1, 2, 3)],
        "sql23": [load(f"a23-s1e-r{k}", "S1") for k in (1, 2, 3)]}
right = {a: np.mean([[close(r.get("answer"), gold[r["id"]]["gold"]) for r in rs] for rs in v], 0) for a, v in runs.items()}
silent = {a: np.mean([[r.get("answer") is not None and not close(r["answer"], gold[r["id"]]["gold"]) for r in rs]
                      for rs in v], 0) for a, v in runs.items()}
rng = np.random.default_rng(24)
draws = np.concatenate([rng.choice(np.flatnonzero(kind == k), (10000, (kind == k).sum())) for k in dict.fromkeys(kind)], 1)


def ci(v):
    return f"{v.mean():+.3f} [{', '.join(f'{x:+.3f}' for x in np.percentile(v[draws].mean(1), [2.5, 97.5]))}]"


out = ["# Amendment 24, written by amend24.py: 64 questions, qwen-3.8-27b, NeuroLang master 05f4a6d09, run 1"]
for what, x in (("right", right), ("wrong number (silent)", silent)):
    out += [f"{what}: " + ", ".join(f"{n} {x[a].mean():.3f}" for a, n in (
        ("master", "NeuroLang master"), ("nl23", "NeuroLang of amendment 23"), ("sql23", "SQL of amendment 23"))),
        f"  master minus SQL {ci(x['master'] - x['sql23'])}", f"  master minus NeuroLang of amendment 23 {ci(x['master'] - x['nl23'])}"]
hi = np.percentile((right["master"] - right["sql23"])[draws].mean(1), 97.5)
out.append("reading: " + ("NeuroLang fails: nothing else is run" if hi < 0 else "NeuroLang does not fail"))
out.append("right by type: " + ", ".join(f"{k} {right['master'][kind == k].mean():.2f} (SQL {right['sql23'][kind == k].mean():.2f})"
                                         for k in dict.fromkeys(kind)))
c = Counter(cause(r) for r in runs["master"][0])
out.append("answers by cause: " + ", ".join(f"{k} {n}" for k, n in c.most_common()))
(H / "results/amend24_analysis.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
(H / "results/amend24_wrong.txt").write_text("\n\n".join(
    f"## {r['id']} ({cause(r)}): answer {r.get('answer')}, reference {gold[r['id']]['gold']:.6g}\n{qs[r['id']]['question']}\n"
    f"{(r.get('final_query') or r.get('query') or '').strip()}\n{r.get('error') or ''}".strip()
    for r in runs["master"][0] if cause(r) != "right") + "\n")
