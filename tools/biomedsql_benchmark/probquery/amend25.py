"""Amendment 25: the readings of PROTOCOL.md, from the result files only. No model call.

    uv run --no-sync --with duckdb --with radon python amend25.py    # writes results/amend25_analysis.txt, _wrong.txt

Right: score_lists.close; no answer is wrong. Intervals: 95 %, 10,000 draws of questions within types, the three runs of a
question kept together, seed 25. ``cause`` is that of amend23_posthoc.py.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import measures_code
from score_lists import close

H = Path(__file__).resolve().parent
import engine  # noqa: E402
engine.columns = dict    # table names count only for the constants (IS), which are not read here
ARMS = {"s1e": ("S1", "SQL"), "s1ep": ("S1", "SQL with the advice"), "qg": ("S2", "NeuroLang, old"),
        "qgt": ("S2", "NeuroLang, new guidance, warnings and corrections")}
NEW = ("either", "three", "giventwo", "twoconcepts")
WARNED = ("holds in every possible world", "is summed by EXPECT", "are summed by EXPECT")
qs = {q["id"]: q for q in json.load(open(H / "questions_n4.json")) if q["split"] == "scored"}
gold = json.load(open(H / "gold_n4.json"))
N = json.load(open(H / "results/amend23_build_schaefer400.json"))["n_train"]
ids = list(qs)
for i, n in json.load(open(H / "amend25/n_both.json")).items():    # two concepts: the studies about both
    gold[i]["n_train"] = n
kind = np.array([gold[i]["kind"] for i in ids])
kinds = list(dict.fromkeys(kind))
everything, new = np.ones(len(ids), bool), np.isin(kind, NEW)
out = []


def P(s=""):
    out.append(s)
    print(s)


def right(r):
    return close(r.get("answer"), gold[r["id"]]["gold"])


def cause(r):
    g, a = gold[r["id"]], r.get("answer")
    if right(r):
        return "right"
    if a is None:
        return "no answer"
    if r["arm"] == "S2" and "selected_study" not in (r.get("final_query") or ""):
        return "no study chosen"
    joint = g["gold"] * g["n_train"] / N
    return "joint" if g["kind"] not in ("given", "reverse", "giventwo") and abs(a - joint) <= 0.05 * joint else "other"


def warned(step):
    return any(w in str(step.get("result")) for w in WARNED)


def ci(v, among=everything):
    rng = np.random.default_rng(25)
    draws = np.concatenate([rng.choice(np.flatnonzero(kind == k), (10000, 8)) for k in kinds if among[kind == k].all()], 1)
    lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
    return v[among].mean(), lo, hi


def show(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


recs = {}
for a, (f, _) in ARMS.items():
    recs[a] = []
    for k in (1, 2, 3):
        rs = {r["id"]: r for r in map(json.loads, open(H / "results" / f"qwen38-27b-ilaas-a25-{a}-r{k}" / f"{f}.jsonl"))}
        assert set(rs) == set(ids), (a, k, len(rs))
        recs[a].append([rs[i] for i in ids])
R = {a: np.array([[right(r) for r in rs] for rs in v], float) for a, v in recs.items()}
S = {a: np.array([[r.get("answer") is not None and not right(r) for r in rs] for rs in v], float) for a, v in recs.items()}

P(f"# Amendment 25, written by amend25.py: {len(ids)} new questions, qwen-3.8-27b, three runs of each arm")
for a, (_, name) in ARMS.items():
    flat = [r for rs in recs[a] for r in rs]
    P(f"{name}: right {R[a].mean():.3f} [{", ".join(f'{x:.3f}' for x in ci(R[a].mean(0))[1:])}]; by run {', '.join(str(int(x)) for x in R[a].sum(1))} of {len(ids)}; "
      f"wrong number {S[a].mean():.3f}")
    P("  by type: " + ", ".join(f"{k} {R[a][:, kind == k].mean():.2f}" for k in kinds))
    P("  answers: " + ", ".join(f"{k} {n}" for k, n in Counter(map(cause, flat)).most_common()))
    m = [measures_code.measure(r, qs[r["id"]]["question"]) for r in flat]
    P(f"  final programs with a probability rule by hand: {sum(x['m5'] > 0 for x in m if x)} of {sum(map(bool, m))}")
    P(f"  per question: {np.mean([r.get('seconds', 900) for r in flat]):.0f} s, {np.mean([r['steps'] for r in flat]):.1f} replies; "
      f"billed {sum(r['usage'].get('cost') or 0 for r in flat):.2f} USD")
for title, x, y in (("Primary 1, new NeuroLang minus old", "qgt", "qg"), ("Primary 2, new NeuroLang minus SQL with the advice", "qgt", "s1ep"),
                    ("Secondary, SQL with the advice minus SQL", "s1ep", "s1e")):
    d = (R[x] - R[y]).mean(0)
    t = ci(d)
    P(f"{title}: right {show(t)}" + (": higher" if t[1] > 0 else ": lower" if t[2] < 0 else
                                     ": as accurate" if t[1] > -0.05 and x == "qgt" and y == "s1ep" else ": not settled"))
    P(f"  eight known types {show(ci(d, ~new))}; four new types {show(ci(d, new))}; wrong number {show(ci((S[x] - S[y]).mean(0)))}")
w = [r for rs in recs["qgt"] for r in rs if any(map(warned, r.get("log") or []))]
last = [[s for s in r["log"] if s["tool"] == "run_query"][-1] for r in w]
P(f"Warnings, new NeuroLang: shown in {len(w)} of {3 * len(ids)} records; the last query run is no longer warned of in "
  f"{sum(not warned(s) for s in last)}, of which {sum(right(r) for r, s in zip(w, last) if not warned(s))} are right")
(H / "results/amend25_analysis.txt").write_text("\n".join(out) + "\n")
(H / "results/amend25_wrong.txt").write_text("\n\n".join(
    f"## {a} run {k} {r['id']} ({cause(r)}): answer {r.get('answer')}, reference {gold[r['id']]['gold']:.6g}\n{qs[r['id']]['question']}\n"
    f"{(r.get('final_query') or r.get('query') or '').strip()}\n{r.get('error') or ''}".strip()
    for a in ("qgt", "s1ep") for k, rs in enumerate(recs[a], 1) for r in rs if not right(r)) + "\n")
