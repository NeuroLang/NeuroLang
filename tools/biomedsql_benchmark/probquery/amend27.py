"""Amendment 27: the readings of PROTOCOL.md, from the result files only. No model call.

    uv run --no-sync --with duckdb --with radon python amend27.py    # writes results/amend27_analysis.txt, _wrong.txt

Right: score_lists.close; no answer is wrong. Intervals: 95 %, 10,000 draws of questions within types, the three runs of a
question kept together, seed 27. The cells must be complete: a cell stopped at its cap is not read. ``cause`` is that of amend23_posthoc.py.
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
ARMS = {"sonnet-s1ep": ("sonnet55-anthropic-a27-s1ep", "S1", "Sonnet 5.5, SQL with the advice"),
        "sonnet-qgs": ("sonnet55-anthropic-a27-qgs", "S2", "Sonnet 5.5, NeuroLang"),
        "qwen-s1ep": ("qwen38-27b-ilaas-a27-s1ep", "S1", "qwen-3.8-27b, SQL with the advice"),
        "qwen-qgs": ("qwen38-27b-ilaas-a27-qgs", "S2", "qwen-3.8-27b, NeuroLang")}
NEW = ("twoplus", "expected")    # the two types that need a count or an expected value
WARNED = ("holds in every possible world", "is summed by EXPECT", "are summed by EXPECT")
qs = {q["id"]: q for q in json.load(open(H / "questions_n6.json")) if q["split"] == "scored"}
gold = json.load(open(H / "gold_n6.json"))
N = json.load(open(H / "results/amend23_build_schaefer400.json"))["n_train"]
ids = list(qs)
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
    rng = np.random.default_rng(27)
    draws = np.concatenate([rng.choice(np.flatnonzero(kind == k), (10000, 8)) for k in kinds if among[kind == k].all()], 1)
    lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
    return v[among].mean(), lo, hi


def show(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


recs = {}
for a, (tag, f, _) in ARMS.items():
    recs[a] = []
    for k in (1, 2, 3):
        rs = {r["id"]: r for r in map(json.loads, open(H / "results" / f"{tag}-r{k}" / f"{f}.jsonl"))}
        assert set(rs) == set(ids), (a, k, len(rs))
        recs[a].append([rs[i] for i in ids])
R = {a: np.array([[right(r) for r in rs] for rs in v], float) for a, v in recs.items()}
S = {a: np.array([[r.get("answer") is not None and not right(r) for r in rs] for rs in v], float) for a, v in recs.items()}

P(f"# Amendment 27, written by amend27.py: {len(ids)} new questions, three runs of each arm")
for a, (_, _, name) in ARMS.items():
    flat = [r for rs in recs[a] for r in rs]
    P(f"{name}: right {R[a].mean():.3f} [{", ".join(f'{x:.3f}' for x in ci(R[a].mean(0))[1:])}]; by run {', '.join(str(int(x)) for x in R[a].sum(1))} of {len(ids)}; "
      f"wrong number {S[a].mean():.3f}")
    P("  by type: " + ", ".join(f"{k} {R[a][:, kind == k].mean():.2f}" for k in kinds))
    P("  answers: " + ", ".join(f"{k} {n}" for k, n in Counter(map(cause, flat)).most_common()))
    m = [measures_code.measure(r, qs[r["id"]]["question"]) for r in flat]
    P(f"  final programs with a probability rule by hand: {sum(x['m5'] > 0 for x in m if x)} of {sum(map(bool, m))}")
    P(f"  per question: {np.mean([r.get('seconds', 900) for r in flat]):.0f} s, {np.mean([r['steps'] for r in flat]):.1f} replies; "
      f"billed {sum(r['usage'].get('cost') or 0 for r in flat):.2f} USD")
def reading(t):
    return "higher" if t[1] > 0 else "lower" if t[2] < 0 else "as accurate" if t[1] > -0.05 else "not settled"


for title, model in (("Primary 1, Sonnet 5.5", "sonnet"), ("Primary 2, qwen-3.8-27b", "qwen")):
    x, y = f"{model}-qgs", f"{model}-s1ep"
    d = (R[x] - R[y]).mean(0)
    P(f"{title}, NeuroLang minus SQL with the advice: right {show(ci(d))}: {reading(ci(d))}")
    P(f"  ten other types {show(ci(d, ~new))}; count and expected number {show(ci(d, new))}; wrong number {show(ci((S[x] - S[y]).mean(0)))}")
for arm, name in (("qgs", "NeuroLang"), ("s1ep", "SQL with the advice")):
    P(f"Secondary, Sonnet 5.5 minus qwen-3.8-27b, {name}: right {show(ci((R[f'sonnet-{arm}'] - R[f'qwen-{arm}']).mean(0)))}")
for a in ("sonnet-qgs", "qwen-qgs"):
    flat = [r for rs in recs[a] for r in rs]
    steps = [str(s.get("result")) for r in flat for s in r.get("log") or []]
    P(f"{ARMS[a][2]}: calls refused for the earlier form {sum('needs the event' in s for s in steps)}, for a name of exists used outside of it "
      f"{sum('is another variable than the' in s for s in steps)}; warnings shown in {sum(any(map(warned, r.get('log') or [])) for r in flat)} of {len(flat)} records")
(H / "results/amend27_analysis.txt").write_text("\n".join(out) + "\n")
(H / "results/amend27_wrong.txt").write_text("\n\n".join(
    f"## {a} run {k} {r['id']} ({cause(r)}): answer {r.get('answer')}, reference {gold[r['id']]['gold']:.6g}\n{qs[r['id']]['question']}\n"
    f"{(r.get('final_query') or r.get('query') or '').strip()}\n{r.get('error') or ''}".strip()
    for a in ARMS for k, rs in enumerate(recs[a], 1) for r in rs if not right(r)) + "\n")
