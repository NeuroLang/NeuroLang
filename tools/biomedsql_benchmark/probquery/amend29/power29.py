"""Power and cost of the follow-up to Amendment 28, from stored answers of Sonnet 5.5. No model call.

    PY power29.py      # writes results/power29.txt

Questions of the design of Amendment 28, drawn with another seed; the held-out outcomes of these trial questions are read, as in
power.py there. Errors are shifts on the logit scale, drawn per question type from the stored answers:
  NeuroLang      Amendments 27 and 28 (one run in 28, three in 27)
  SQL            Amendment 27, three runs
  told the rate  not known. Amendment 28 has the LLM alone, whose answers are too high. Here its mean error of each type is
                 removed, as if the base rate corrected it in full, and it then moves a share L from the base rate to
                 its own estimate: L = 0 repeats the base rate, L = 1 keeps its own differences between questions
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE, A28 = Path(__file__).resolve().parent, Path.home() / "claude/calibration-a28"
sys.path.insert(0, str(A28))
from events import *  # noqa: E402

REPS, DRAWS, NS = 300, 400, (192, 256, 320)
MARGINS = (1.0, 1.5, 2.0)          # x 1000, for "as calibrated as SQL"
LIKE = {"twoconcepts": "any", "three": "both", "giventwo": "given"}
logit = lambda p: np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP)))
expit = lambda x: 1 / (1 + np.exp(-x))
close = lambda a, g: abs(a - g) <= min(max(.05 * g, 1e-4), .01)
rows = lambda f: {r["id"]: r for r in map(json.loads, open(f))}
g27, g28 = json.load(open(PQ / "gold_n6.json")), json.load(open(A28 / "gold_n28.json"))
R27 = lambda arm, p, k: rows(PQ / f"results/sonnet55-anthropic-a27-{arm}-r{k}/{p}.jsonl")
R28 = lambda arm, p: rows(A28 / f"results/sonnet55-anthropic-a28-{arm}-r1/{p}.jsonl")

rng = np.random.default_rng(29)
q = draw(np.random.default_rng(3029), 150)
B = Boot(q, DRAWS)
typ, kind, conc = (np.array([x[k] for x in q]) for k in ("type", "kind", "concept"))
g, free = (np.array([x[k] for x in q]) for k in ("gold", "free"))
const = np.array([free[typ == t].mean() for t in typ])
inv = np.unique(conc, return_inverse=True)[1]
NC = inv.max() + 1


def shift(a, gold):
    return 0.0 if a is not None and close(a, gold) else np.nan if a is None else float(logit(a) - logit(gold))


err = {"NeuroLang": defaultdict(list), "SQL": defaultdict(list)}
for name, arm, p in (("NeuroLang", "qgs", "S2"), ("SQL", "s1ep", "S1")):
    for k in (1, 2, 3):
        for i, r in R27(arm, p, k).items():
            t = LIKE.get(g27[i]["kind"], g27[i]["kind"])
            if t in set(kind):
                err[name][t].append(shift(r["answer"], g27[i]["gold"]))
for i, r in R28("nl", "S2").items():
    err["NeuroLang"][g28[i]["kind"]].append(shift(r["answer"], g28[i]["gold"]))
own = defaultdict(list)
for i, r in R28("alone", "S0").items():
    own[g28[i]["type"]].append(float(logit(r["answer"]) - logit(g28[i]["gold"])))
own = {t: np.array(v) - np.mean(v) for t, v in own.items()}


def answers(name, ix):
    if name.startswith("L"):
        s = np.array([rng.choice(own[t]) for t in typ[ix]])
        return expit(logit(const[ix]) + float(name[1:]) * (logit(g[ix]) + s - logit(const[ix])))
    e = np.array([rng.choice(err[name][k]) for k in kind[ix]])
    return np.where(np.isnan(e), const[ix], np.where(e == 0, g[ix], expit(logit(g[ix]) + e)))


def interval(ix, p1, p2):
    k = np.vstack([np.ones(NC), rng.multinomial(NC, np.ones(NC) / NC, DRAWS)])[:, inv[ix]]
    m = B.m[:, ix]
    x = (k * (np.mean([brier(r, m) for r in p1], 0) - np.mean([brier(r, m) for r in p2], 0))).sum(1) / np.maximum(k.sum(1), 1)
    return np.array([x[0], *np.percentile(x[1:], [2.5, 97.5])]) * 1e3


Ls = ["L0", "L0.25", "L0.5", "L1"]
out = [f"# power29.py: {REPS} simulated tests per cell; Brier differences x 1000; no model call",
       "wrong answers stored, of the types used: " + ", ".join(f"{n} {sum(x != 0 for v in e.values() for x in v)} of {sum(map(len, e.values()))}" for n, e in err.items())]
for runs in (1, 3):
    tab = defaultdict(list)
    for N in NS:
        for _ in range(REPS):
            ix = np.concatenate([rng.choice(np.flatnonzero(typ == t), N // len(TYPES), replace=False) for t in TYPES])
            A = {n: [answers(n, ix) for _ in range(runs)] for n in ["NeuroLang", "SQL"] + Ls}
            for n in ["SQL"] + Ls:
                tab[N, n].append(interval(ix, A["NeuroLang"], A[n]))
            for n in Ls:
                tab[N, n, "rms"].append(np.sqrt(np.mean([(a - B.m[0][ix]) ** 2 for a in A[n]])))
    out.append(f"\n## {runs} run{'s' * (runs > 1)} per arm")
    out.append("NeuroLang minus the LLM told the base rate: share of tests with the interval wholly below 0 [wholly above 0]")
    for n in Ls:
        out.append(f"  {n:6s} rms error {np.mean(tab[192, n, 'rms']):.3f}, mean difference {np.mean([x[0] for x in tab[192, n]]):+.2f}: "
                   + ", ".join(f"N={N} {np.mean([x[2] < 0 for x in tab[N, n]]):.2f} [{np.mean([x[1] > 0 for x in tab[N, n]]):.2f}]" for N in NS))
    out.append(f"NeuroLang minus SQL: mean difference {np.mean([x[0] for x in tab[192, 'SQL']]):+.2f}")
    for N in NS:
        x = np.array(tab[N, "SQL"])
        out.append(f"  N={N}: median half-width {np.median(x[:, 2] - x[:, 1]) / 2:.2f}; below 0 {np.mean(x[:, 2] < 0):.2f}, above 0 {np.mean(x[:, 1] > 0):.2f}; inside the margin "
                   + ", ".join(f"{m}: {np.mean((x[:, 1] > -m) & (x[:, 2] < m)):.2f}" for m in MARGINS))

usd = lambda rs: sum(r["usage"]["cost"] for r in rs.values()) / len(rs)
c = {"LLM alone": usd(R28("alone", "S0")), "NeuroLang": usd(R28("nl", "S2")), "SQL": np.mean([usd(R27("s1ep", "S1", k)) for k in (1, 2, 3)])}
c["LLM told the base rate"] = c["LLM alone"]
out.append("\n## Cost, USD, Sonnet 5.5\nper question: " + ", ".join(f"{k} {v:.4f}" for k, v in c.items()) + " (the LLM told the base rate is taken as the LLM alone)")
for N in NS:
    out.append(f"  {N} questions and 16 for development, four arms: one run {sum(c.values()) * (N + 16):.2f}, three runs {sum(c.values()) * (3 * N + 16):.2f}")

earlier = {(k["kind"], k["concept"], tuple(sorted(k["A"]))) for f in [PQ / f"gold_{s}.json" for s in ("n3", "n4", "n5", "n6")] + [A28 / "gold_n28.json"]
           for k in json.load(open(f)).values()}
out.append("\n## New questions, none with the event, concept and first area of an earlier one")
for N in NS:
    try:
        x = draw(np.random.default_rng(4029), N // len(TYPES), earlier=earlier)
        out.append(f"  {N}: {len(x)} drawn, {len({y['concept'] for y in x})} concepts")
    except Exception as e:  # noqa: BLE001
        out.append(f"  {N}: not enough, {type(e).__name__} {e}")
(HERE / "results/power29.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
