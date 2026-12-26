"""Exploratory: the stored answers of Amendments 23 and 26 (qwen-3.8-27b, three runs) scored on the held-out studies.
No model call; these questions are used up and enter no test of the new protocol.

    uv run --no-project --with pandas --with pyarrow python pilot.py     # writes results/pilot.txt
"""
import json

from events import *

OUT.mkdir(exist_ok=True)
L = ["# pilot.py: stored answers scored on held-out studies, qwen-3.8-27b, post hoc; expected numbers left out",
     "A missing answer takes the mean, over the questions of its type, of the training share without the concept; answers are cut to [0, 1]"]
FAR = 0.2
read = lambda t, k, p: {r["id"]: r["answer"] for r in map(json.loads, open(PQ / f"results/qwen38-27b-ilaas-{t}-r{k}/{p}.jsonl"))}
for name, gf, arms, base in (("Amendment 23", "gold_n3", {"model alone": ("a23-s0", "S0"), "SQL": ("a23-s1e", "S1"), "NeuroLang of then": ("a23-qg", "S2")}, "model alone"),
                             ("Amendment 26", "gold_n5", {"SQL with the advice": ("a26-s1ep", "S1"), "NeuroLang, new syntax": ("a26-qgs", "S2")}, "SQL with the advice")):
    runs = {a: [read(t, k, p) for k in (1, 2, 3)] for a, (t, p) in arms.items()}
    gold = json.load(open(PQ / f"{gf}.json"))
    ids = [i for i in gold if i in runs[base][0] and gold[i]["kind"] != "expected"]
    qs = [gold[i] for i in ids]
    held = [wq("held", x["kind"], x["concept"], x["A"], x.get("B") or (), x.get("D") or (), x.get("concept2")) for x in qs]
    ok = [w.sum() >= 1 for w, _ in held]
    drop = len(ids) - sum(ok)
    ids, qs, held = ([v for v, o in zip(z, ok) if o] for z in (ids, qs, held))
    kind = np.array([x["kind"] for x in qs])
    g = np.array([x["gold"] for x in qs])
    tr = [value("train", x["kind"], x["concept"], x["A"], x.get("B") or (), x.get("D") or (), x.get("concept2")) for x in qs]
    assert np.allclose(tr, g, atol=1e-6), "closed forms differ from the stored reference"
    free = np.array([value("train", x["kind"], x["concept"], x["A"], x.get("B") or (), x.get("D") or (), x.get("concept2"), free=True) for x in qs])
    typ = np.array([free[kind == k].mean() for k in kind])
    P = {a: np.array([[np.clip(typ[j] if r[i] is None else r[i], 0, 1) for j, i in enumerate(ids)] for r in rs]) for a, rs in runs.items()}
    P |= {"reference": g[None], "one number": np.full((1, len(g)), free.mean()), "one number per type": typ[None], "concept left out": free[None]}
    B = Boot(qs, WQ=held)
    m = B.m[0]
    L += ["", f"## {name}: {len(ids)} questions, {len(set(B.c))} concepts; {drop} dropped, less than one held-out study expected to meet the condition; mean outcome {m.mean():.3f}",
          f"{'':24s}{'root mean sq. error':>20s}{'Brier x 1000 minus ' + base:>40s}{'log x 1000 minus ' + base:>44s}{'slope':>8s}{'missing':>9s}{'answer 0':>9s}"]
    for a, p in P.items():
        raw = runs.get(a)
        S = np.mean([slope(r, m, np.ones(len(m)))[1] for r in p]) if np.ptp(p) > 0 else float("nan")
        L.append(f"{a:24s}{np.sqrt(((p - m) ** 2).mean()):>20.3f}{fmt(B.diff(brier, p, P[base]), 1e3):>40s}{fmt(B.diff(logloss, p, P[base]), 1e3, 1):>44s}{S:>8.2f}"
                 f"{(sum(r[i] is None for r in raw for i in ids) if raw else 0):>9d}{int((p == 0).sum()):>9d}")
    L.append("stated/observed in five equal-count bins: " + "; ".join(f"{a}: " + " ".join(f"{x:.3f}/{y:.3f}" for _, x, y in bins(p.ravel(), np.tile(m, len(p)))) for a, p in P.items() if a in arms or a == "reference"))
gold = json.load(open(PQ / "gold_n5.json"))
L += ["", f"## Amendment 26, all probability questions: answers more than {FAR} away from the reference"]
for a, t, p in (("SQL with the advice", "a26-s1ep", "S1"), ("NeuroLang, new syntax", "a26-qgs", "S2")):
    rs = [r for k in (1, 2, 3) for r in map(json.loads, open(PQ / f"results/qwen38-27b-ilaas-{t}-r{k}/{p}.jsonl")) if gold[r["id"]]["kind"] != "expected"]
    far = [r for r in rs if r["answer"] is not None and abs(r["answer"] - gold[r["id"]]["gold"]) > FAR]
    L.append(f"{a}: {len(far)} of {len(rs)}" + (f"; {sum(reuses(r['final_query']) for r in far)} of them reuse a name of exists(...), which the corrected engine refuses" if p == "S2" else ""))
(OUT / "pilot.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
