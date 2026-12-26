"""Power of the primary reading, by simulation from stored files. No model call.

    uv run --no-project --with pandas --with pyarrow python power.py            # writes results/power.txt, .json
    uv run --no-project --with pandas --with pyarrow python power.py a27        # the agents err as in Amendment 27, once
                                                    # its Qwen records are complete: results/power_a27.txt, .json

One replicate: N questions, equal in number over the types, taken from 1,200 drawn with seed 2028, not the protocol's
questions; the answers of each arm; the interval of the protocol, with 400 draws. The held-out outcomes are the real
ones, so the power is that of new questions on these held-out studies.
Agent + NeuroLang: each question takes the three answers of one question of Amendment 26 of a like type (new syntax):
the reference where the record was right, else the reference moved by the same distance on the logit scale.
  recorded   as they are
  corrected  the answers whose program reuses a name of exists(...) are left out: the corrected engine refuses them
             (results/amend27_replay.txt); the agent is assumed to do then as well as on its other questions
Model alone:
  recorded   the three answers of a question of a like type in Amendment 23, unchanged
  sd s       the reference with a normal error of sd s on the logit scale, once per question: a better forecaster
  type       the constant of the question type; free: the training share without the concept. No model does better
             without the tables unless it knows the literature on the concept
"""
import json
import sys
from collections import defaultdict

from events import *

MODE = sys.argv[1] if sys.argv[1:] else ""      # a27: Qwen's answers of Amendment 27; sonnet: those of Sonnet 5.5; sonnet1: one run of each arm
assert MODE in ("", "a27", "sonnet", "sonnet1"), sys.argv
RUNS = 1 if MODE == "sonnet1" else 3
A27, WHO = MODE != "", "sonnet55-anthropic" if MODE.startswith("sonnet") else "qwen38-27b-ilaas"
GOLD, NLTAG, SQLTAG, WHICH = (("gold_n6", "a27-qgs", "a27-s1ep", "27") if A27 else ("gold_n5", "a26-qgs", "a26-s1ep", "26"))
REPS, DRAWS, NS = 300, 400, (48, 64, 96, 128, 192)
LIKE = {"any": "any", "twoconcepts": "any", "one": None, "expected": None, "twoplus": None, "three": "both", "giventwo": "given"}
close = lambda a, g: a is not None and abs(a - g) <= min(max(.05 * g, 1e-4), .01)
logit = lambda p: np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP)))
expit = lambda x: 1 / (1 + np.exp(-x))
read = lambda t, k, p, who=WHO: {r["id"]: r for r in map(json.loads, open(PQ / f"results/{who}-{t}-r{k}/{p}.jsonl"))}


def shifts(tag, prog, corrected=False):
    """type -> list of three logit shifts, nan for a missing answer"""
    gold, runs, out, left = json.load(open(PQ / f"{GOLD}.json")), [read(tag, k, prog) for k in (1, 2, 3)], defaultdict(list), 0
    want = {q["id"] for q in json.load(open(PQ / f"{GOLD.replace('gold', 'questions')}.json")) if q["split"] == "scored"}
    assert all(set(r) == want for r in runs), f"{tag}: records not complete, {[len(r) for r in runs]} of {len(want)}"
    for i in runs[0]:
        t = LIKE.get(gold[i]["kind"], gold[i]["kind"])
        if t is None:
            continue
        v = []
        for r in runs:
            a, g = r[i]["answer"], gold[i]["gold"]
            if corrected and reuses(r[i]["final_query"]):
                left += 1
                continue
            v.append(np.nan if a is None else 0.0 if close(a, g) else float(logit(np.clip(a, 0, 1)) - logit(g)))
        if v:
            out[t].append((v * 3)[:3])
    return out, left


N_REUSE = sum(reuses(r["final_query"]) for k in (1, 2, 3) for r in read(NLTAG, k, "S2").values())
s0 = defaultdict(list)
g3, r3 = json.load(open(PQ / "gold_n3.json")), [read("a23-s0", k, "S0", "qwen38-27b-ilaas") for k in (1, 2, 3)]
for i in r3[0]:
    t = LIKE.get(g3[i]["kind"], g3[i]["kind"])
    if t:
        s0[t].append([np.nan if r[i]["answer"] is None else min(max(r[i]["answer"], 0), 1) for r in r3])
s0["either"] = s0["any"]

q = draw(np.random.default_rng(2028), 150)
B = Boot(q, DRAWS)
typ_of, kind, conc = np.array([x["type"] for x in q]), np.array([x["kind"] for x in q]), np.array([x["concept"] for x in q])
g, f = (np.array([x[k] for x in q]) for k in ("gold", "free"))
tc = np.array([f[typ_of == t].mean() for t in typ_of])
cs, inv = np.unique(conc, return_inverse=True)
NL = {"recorded": shifts(NLTAG, "S2"), "corrected": shifts(NLTAG, "S2", True)}
SQL = shifts(SQLTAG, "S1")
rng = np.random.default_rng(28)


def agent(table, ix):
    e = np.array([table[k][rng.integers(len(table[k]))] for k in kind[ix]]).T[:RUNS]
    p = expit(logit(g[ix]) + e)
    p = np.where(e == 0, g[ix], p)
    return np.where(np.isnan(e), tc[ix], p)


def alone(s, ix):
    if s == "recorded":
        a = np.array([s0[k][rng.integers(len(s0[k]))] for k in kind[ix]]).T[:RUNS]
        return np.where(np.isnan(a), tc[ix], a)
    if s in ("type", "free"):
        return (tc if s == "type" else f)[ix][None]
    return expit(logit(g[ix]) + rng.normal(0, s, len(ix)))[None]


def interval(ix, p1, p2):
    k = rng.multinomial(len(cs), np.ones(len(cs)) / len(cs), DRAWS)
    k = np.vstack([np.ones(len(cs)), k])[:, inv[ix]]
    m = B.m[:, ix]
    d = np.mean([brier(r, m) for r in p1], 0) - np.mean([brier(r, m) for r in p2], 0)
    x = (k * d).sum(1) / np.maximum(k.sum(1), 1)
    return x[0], *np.percentile(x[1:], [2.5, 97.5])


S0S = ["recorded", 2.0, 1.5, 1.25, 1.0, 0.75, 0.5, "type", "free"]
tab, res = defaultdict(list), {}
for N in NS:
    for _ in range(REPS):
        ix = np.concatenate([rng.choice(np.flatnonzero(typ_of == t), N // len(TYPES), replace=False) for t in TYPES])
        ag = {"perfect": g[ix][None], "SQL": agent(SQL[0], ix)} | {v: agent(NL[v][0], ix) for v in NL}
        for s in S0S:
            a = alone(s, ix)
            rm = np.sqrt(np.mean((a - B.m[0][ix]) ** 2))
            for v, p in ag.items():
                tab[N, s, v].append((*interval(ix, p, a), rm, np.sqrt(np.mean((p - B.m[0][ix]) ** 2))))
        tab[N, "x", "nl-sql"].append((*interval(ix, ag["corrected"], ag["SQL"]), 0, 0))
L = [f"# power.py: {REPS} replicates per cell, 95 % interval on the Brier difference, agent minus model alone; no model call",
     f"{NL['corrected'][1]} of the stored NeuroLang answers of Amendment {WHICH} (types used here) reuse a name of exists(...) and are left out in 'corrected'; {N_REUSE} of 288 in all types",
     "share of replicates with the whole interval below 0 (success) | in brackets, whole interval above 0"]
for v in ("perfect", "corrected", "recorded", "SQL"):
    L += ["", f"## agent: {v}; rms error of its answers {np.mean([np.mean([r[4] for r in tab[96, s, v]]) for s in S0S]):.3f}",
          f"{'model alone':14s}{'its rms error':>14s}{'mean diff x 1000':>18s}{'half-width, 96':>16s}" + "".join(f"{'N=' + str(N):>14s}" for N in NS)]
    for s in S0S:
        x = np.array(tab[96, s, v])
        cells = []
        for N in NS:
            y = np.array(tab[N, s, v])
            win, lose = np.mean(y[:, 2] < 0), np.mean(y[:, 1] > 0)
            res[f"{v}|{s}|{N}"] = [win, lose]
            cells.append(f"{win:.2f} [{lose:.2f}]")
        name = s if isinstance(s, str) else f"sd {s}"
        L.append(f"{name:14s}{x[:, 3].mean():>14.3f}{x[:, 0].mean() * 1e3:>+18.2f}{(x[:, 2] - x[:, 1]).mean() / 2 * 1e3:>16.2f}" + "".join(f"{c:>14s}" for c in cells))
L += ["", "NeuroLang corrected minus SQL: " + "; ".join(f"N={N} below 0 {np.mean(np.array(tab[N, 'x', 'nl-sql'])[:, 2] < 0):.2f}" for N in NS)]
(OUT / f"power{MODE and '_' + MODE}.txt").write_text("\n".join(L) + "\n")
json.dump(res, open(OUT / f"power{MODE and '_' + MODE}.json", "w"), indent=1)
print("\n".join(L))
