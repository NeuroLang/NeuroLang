"""Feasibility: on held-out studies, does the reference (closed form on the training studies) beat constants? No model call.

    uv run --no-project --with pandas --with pyarrow python feasibility.py     # writes results/feasibility.txt, .json

Questions: PER per type, drawn by events.draw with seed 1028, which is NOT the seed of the protocol's questions (28).
Baselines without a model, all from the training studies:
  one      a single number: the mean over the questions of the same event with the concept left out
  type     one number per question type, in the same way
  free     the same event with the concept left out, a number per question (reverse: the share of studies on the concept)
"""
import json

from events import *

PER = 100
q = draw(np.random.default_rng(1028), PER)
kind = np.array([x["type"] for x in q])
g, f = (np.array([x[k] for x in q]) for k in ("gold", "free"))
one = np.full(len(q), f.mean())
typ = np.array([f[kind == k].mean() for k in kind])
P = {"reference": g, "one": one, "type": typ, "free": f}
B = Boot(q)
m = B.m[0]
L = [f"# feasibility.py: {len(q)} questions, {PER} for each of {len(TYPES)} types, {len(set(B.c))} concepts, {N_HELD} held-out studies; no model",
     f"reference from the training studies: median {np.median(g):.3f}, 10 % to 90 % {np.quantile(g, .1):.3f} to {np.quantile(g, .9):.3f}; "
     f"mean stated {g.mean():.4f}, mean outcome {m.mean():.4f}, ratio {fmt((B.k * g).sum(1) / (B.k * B.m).sum(1), 1, 3)}",
     "", "Differences of score, baseline minus reference: above 0 the reference is better. 95 % interval, 2,000 draws of concepts and of held-out studies",
     f"{'':12s}{'Brier x 1000':>28s}{'log score x 1000':>30s}{'share of the squared error of the baseline removed':>54s}"]
res = {"n": len(q)}
for b in ("one", "type", "free"):
    d, l = B.diff(brier, P[b], g), B.diff(logloss, P[b], g)
    share = 1 - ((g - m) ** 2).mean() / ((P[b] - m) ** 2).mean()
    res[b] = dict(brier=ci(d), log=ci(l), share=share)
    L.append(f"{b:12s}{fmt(d, 1e3):>28s}{fmt(l, 1e3):>30s}{share:>30.2f}")
L += ["", "By type, Brier x 1000, baseline minus reference"]
for t in TYPES:
    s = kind == t
    BT = Boot([x for x in q if x["type"] == t], 1000)
    L.append(f"{t:14s}mean outcome {m[s].mean():.3f}  one {fmt(BT.diff(brier, one[s], g[s]), 1e3):>24s}  type {fmt(BT.diff(brier, typ[s], g[s]), 1e3):>24s}  free {fmt(BT.diff(brier, f[s], g[s]), 1e3):>24s}")
L += ["", "Calibration: logistic slope and intercept at slope 1; stated and observed mean in five equal-count bins"]
for n, p in P.items():
    if n == "one":
        continue
    S = np.array([slope(p, B.m[i], B.k[i]) for i in range(501)])
    L.append(f"{n:12s}slope {fmt(S[:, 1])}  intercept {fmt(S[:, 0])}  " + "  ".join(f"{a:.3f}/{b:.3f}" for _, a, b in bins(p, m)))
L += ["", f"Skill over the concept-free share, total Brier: {fmt(1 - B.mean(brier(g, B.m)) / B.mean(brier(f, B.m)), 1, 4)}; over one number: {fmt(1 - B.mean(brier(g, B.m)) / B.mean(brier(one, B.m)), 1, 4)}"]
OUT.mkdir(exist_ok=True)
(OUT / "feasibility.txt").write_text("\n".join(L) + "\n")
json.dump(res, open(OUT / "feasibility.json", "w"), indent=1)
print("\n".join(L))
