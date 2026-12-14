"""Amendment 18: the readings of PROTOCOL.md, from the result files only.

    python amend18.py            # writes results/amend18_analysis.txt and
                                 # results/amend18_macros.tex

Reads results/qwen38-27b-ilaas-a18-<arm>/ (run 1), ...-rep2/, ...-rep3/ for the
arms s1, s1e, s1x, s3, q0, qg; results/sonnet55-anthropic-a18-<arm>/ for s1e,
s3, qg; results/amend18_selection.txt (kept templates) and
results/amend18_capability.txt (strata); gold_hard.json. No model call, and no
number is typed here. Right is |answer - gold| <= 1e-3; no answer is wrong.
Verdicts use run 1 only (the repeats are read separately). Intervals: question
bootstrap (questions resampled inside each template, 10,000 draws, seed 5),
and a two-stage template bootstrap printed beside it (qualifies, never vetoes).
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
Q = "qwen38-27b-ilaas-a18-"
S = "sonnet55-anthropic-a18-"
ARMS = ["s1", "s1e", "s1x", "s3", "q0", "qg"]
FILE = {"s1": "S1", "s1e": "S1", "s1x": "S1X", "s3": "S3", "q0": "S2", "qg": "S2"}
CONTRASTS = [("R1", "qg", "s1e"), ("R2", "qg", "s3"), ("R3", "s3", "s1e"),
             ("R4", "s1x", "s1e"), ("R5", "s1x", "qg"), ("R6", "s1x", "s3"),
             ("R7", "qg", "q0")]
DRAWS, SEED = 10000, 5
GOLD = json.load(open(HERE / "gold_hard.json"))


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def template(i):
    return i.split("-")[0]


def load(folder):
    """{id: right (bool)} and {id: record} of the scored questions; {} if the
    folder is missing."""
    path = None
    for f in RES.glob(folder + "/*.jsonl"):
        path = f
    if path is None:
        return {}, {}
    recs = {}
    for l in open(path):
        r = json.loads(l)
        recs[r["id"]] = r
    right = {i: r["answer"] is not None and abs(r["answer"] - gold(i)) <= 1e-3
             for i, r in recs.items()}
    return right, recs


def selection():
    kept, text = set(), (RES / "amend18_selection.txt").read_text()
    for m in re.finditer(r"^(H\d+)\s+[ABC]\s*\|.*\| (KEPT|DROPPED)", text, re.M):
        if m.group(2) == "KEPT":
            kept.add(m.group(1))
    return kept


def strata():
    out = {}
    for m in re.finditer(r"^(H\d+)\s+\S+\s+([ABC])\s", (RES / "amend18_capability.txt").read_text(), re.M):
        out[m.group(1)] = m.group(2)
    return out


def interval(xs, level=95):
    lo, hi = np.percentile(xs, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def paired(a, b, ids, rng):
    """Mean difference a - b over *ids* (paired), the question bootstrap and
    the two-stage template bootstrap (arrays of 10,000 draws), and exact
    McNemar on the discordant pairs."""
    ids = [i for i in ids if i in a and i in b]
    if not ids:
        return None
    by = defaultdict(list)
    for i in ids:
        by[template(i)].append(int(a[i]) - int(b[i]))
    templates = sorted(by)
    d = np.array([x for t in templates for x in by[t]], float)
    point = float(d.mean())
    qb = np.empty(DRAWS)
    tb = np.empty(DRAWS)
    for k in range(DRAWS):
        qb[k] = np.mean(np.concatenate([rng.choice(by[t], len(by[t])) for t in templates]))
        picked = rng.choice(len(templates), len(templates))
        tb[k] = np.mean(np.concatenate([rng.choice(by[templates[j]], len(by[templates[j]])) for j in picked]))
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n01 = sum(1 for i in ids if b[i] and not a[i])
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n)
    return {"n": len(ids), "point": point, "q95": interval(qb), "q90": interval(qb, 90),
            "t95": interval(tb), "p": p, "n10": n10, "n01": n01}


def sign(r):
    lo, hi = r["q95"]
    return "+" if lo > 0 else "-" if hi < 0 else "0"


def f(x):
    return f"{x:+.3f}"


def line(label, r):
    if r is None:
        return f"  {label}: no common questions yet"
    return (f"  {label}: {f(r['point'])} q95 [{f(r['q95'][0])}, {f(r['q95'][1])}] "
            f"t95 [{f(r['t95'][0])}, {f(r['t95'][1])}] (n {r['n']}, "
            f"McNemar {r['n10']}/{r['n01']} p {r['p']:.3f})")


def accuracy(right, ids):
    ids = [i for i in ids if i in right]
    return (sum(right[i] for i in ids), len(ids))


def main():
    kept, strat = selection(), strata()
    rng = np.random.default_rng(SEED)
    out, macros = [], []
    emit = out.append

    cells = {a: load(Q + a)[0] for a in ARMS}
    recs = {a: load(Q + a)[1] for a in ARMS}
    sets = {"kept": lambda i: template(i) in kept, "all 20": lambda i: True}
    for s in "ABC":
        sets[f"stratum {s} kept"] = lambda i, s=s: template(i) in kept and strat[template(i)] == s
        sets[f"stratum {s} all"] = lambda i, s=s: strat[template(i)] == s
    all_ids = sorted({i for c in cells.values() for i in c})

    emit("# Amendment 18: scored readings (qwen-3.8-27b run 1; from the result files)")
    emit(f"kept templates ({len(kept)}): " + ", ".join(sorted(kept, key=lambda t: int(t[1:]))))
    emit("")
    emit("## Accuracy, run 1: right / questions with a record (no answer is wrong)")
    for name, pick in sets.items():
        emit(f"{name}:")
        for a in ARMS:
            c, n = accuracy(cells[a], [i for i in all_ids if pick(i)])
            emit(f"  {a:4s} {c}/{n}" + (f" = {c / n:.3f}" if n else ""))
            macros.append((f"AEighteenAcc{a.upper()}{re.sub('[^A-Za-z]', '', name.title())}",
                           f"{c / n:.3f}" if n else "n/a"))
    emit("")
    emit("## No answers by arm (run 1)")
    for a in ARMS:
        r = recs[a]
        none = [i for i, x in r.items() if x["answer"] is None]
        emit(f"  {a}: {len(none)}/{len(r)} no answer")
    emit("")

    emit("## Contrasts, run 1, paired by question (q95: question bootstrap; t95: template bootstrap)")
    verdicts = {}
    for name, x, y in CONTRASTS:
        emit(f"{name}: {x} - {y}")
        res = {}
        for sname, pick in sets.items():
            ids = [i for i in all_ids if pick(i)]
            res[sname] = paired(cells[x], cells[y], ids, rng)
            emit(line(sname, res[sname]))
        k, a20 = res["kept"], res["all 20"]
        if k and a20:
            sk, sa = sign(k), sign(a20)
            verdict = ("difference " + sk if sk == sa and sk != "0" else
                       "no difference shown on either set" if sk == sa == "0" else
                       "inconclusive (the sets disagree)")
            emit(f"  verdict (both sets must agree): {verdict}")
            verdicts[name] = verdict
        if name == "R2":
            for sname in ("stratum A kept", "stratum A all"):
                r = res[sname]
                if r:
                    lo, hi = r["q90"]
                    tost = "equivalent (90% interval inside +-0.05)" if -0.05 < lo and hi < 0.05 else \
                        "failed (point outside +-0.05, 95% interval excludes 0)" \
                        if abs(r["point"]) > 0.05 and sign(r) != "0" else "not shown"
                    emit(f"  tie, {sname}: {tost} [90%: {f(lo)}, {f(hi)}]")
        emit("")

    emit("## Repeats (qwen, runs 1-3; the verdicts above use run 1)")
    runs = {a: [load(Q + a + s)[0] for s in ("", "-rep2", "-rep3")] for a in ARMS}
    for a in ARMS:
        accs = []
        for r in runs[a]:
            c, n = accuracy(r, all_ids)
            accs.append(f"{c}/{n}" if n else "-")
        common = [i for i in all_ids if all(i in r for r in runs[a])]
        flips = sum(1 for i in common if len({r[i] for r in runs[a]}) > 1)
        emit(f"  {a:4s} accuracy by run {accs}; status differs across runs on "
             f"{flips}/{len(common)} questions with all three")
    emit("  contrast by run (all 20 templates):")
    for name, x, y in CONTRASTS:
        vals = []
        for k in range(3):
            ids = [i for i in all_ids if i in runs[x][k] and i in runs[y][k]]
            vals.append(f(np.mean([int(runs[x][k][i]) - int(runs[y][k][i]) for i in ids])) if ids else "-")
        emit(f"    {name} {x}-{y}: {vals}")
    emit("")

    emit("## Sonnet 5.5, one run (S1E, S3, QG), the same questions")
    sc = {a: load(S + a)[0] for a in ("s1e", "s3", "qg")}
    srecs = {a: load(S + a)[1] for a in ("s1e", "s3", "qg")}
    for sname in ("kept", "all 20"):
        for a, r in sc.items():
            c, n = accuracy(r, [i for i in all_ids if sets[sname](i)])
            emit(f"  {sname:7s} {a:4s} {c}/{n}" + (f" = {c / n:.3f}" if n else ""))
    for x, y in (("qg", "s1e"), ("qg", "s3"), ("s3", "s1e")):
        for sname in ("kept", "all 20"):
            emit(line(f"Sonnet {x} - {y}, {sname}",
                      paired(sc[x], sc[y], [i for i in all_ids if sets[sname](i)], rng)))
    spend = {a: sum(r["usage"].get("list_cost", 0) for r in rr.values()) for a, rr in srecs.items()}
    emit("  list-price cost so far by cell (USD): " +
         ", ".join(f"{a} {v:.2f}" for a, v in spend.items()))
    emit("")
    emit("## Per template, run 1 (right of 6)")
    emit("  " + " ".join(f"{a:>5}" for a in ARMS) + "   stratum kept")
    for t in sorted({template(i) for i in all_ids}, key=lambda t: int(t[1:])):
        row = []
        for a in ARMS:
            c, n = accuracy(cells[a], [i for i in all_ids if template(i) == t])
            row.append(f"{c}/{n}" if n else "-")
        emit(f"  {t:4s}" + " ".join(f"{x:>5}" for x in row) +
             f"   {strat.get(t, '?')} {'kept' if t in kept else 'dropped'}")

    (RES / "amend18_analysis.txt").write_text("\n".join(out) + "\n")
    (RES / "amend18_macros.tex").write_text(
        "% written by amend18.py from the result files\n" +
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros))
    print("\n".join(out))


if __name__ == "__main__":
    main()
