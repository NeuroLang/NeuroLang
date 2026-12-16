"""Amendment 19: the readings of PROTOCOL.md, from the result files only.

    uv run --no-sync --with duckdb --with numpy python amend19.py
    # writes results/amend19_analysis.txt and results/amend19_macros.tex

Reads results/qwen38-27b-ilaas-a19-<arm>/ and results/sonnet55-anthropic-a19-<arm>/
(arms s1e, s1x, s3, q0, qg; steps50 folders for the sensitivity), questions_sweep.json
and gold_sweep.json. No model call, and no number is typed here. Right is
|answer - gold| <= 1e-3; every other record is "no answer" or "wrong value", with its
own outcome category. Intervals: question bootstrap (10,000 draws, seed 19, questions
resampled inside each knob cell). Missing cells (S3 before its jobs end) print "no records".
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
G = json.load(open(HERE / "gold_sweep.json"))
Q = {q["id"]: q for q in json.load(open(HERE / "questions_sweep.json"))}
SCORED = [i for i, q in Q.items() if q["split"] == "scored"]
FAMILIES = ["F1", "F2", "F3"]
KNOBS = {f: sorted({Q[i]["knob"] for i in SCORED if Q[i]["family"] == f}) for f in FAMILIES}
CELLS = {  # label: (folder, file)
    "qwen s1e": ("qwen38-27b-ilaas-a19-s1e", "S1"), "qwen s1x": ("qwen38-27b-ilaas-a19-s1x", "S1X"),
    "qwen s3": ("qwen38-27b-ilaas-a19-s3", "S3"), "qwen q0": ("qwen38-27b-ilaas-a19-q0", "S2"),
    "qwen qg": ("qwen38-27b-ilaas-a19-qg", "S2"), "sonnet s1e": ("sonnet55-anthropic-a19-s1e", "S1"),
    "sonnet s3": ("sonnet55-anthropic-a19-s3", "S3"), "sonnet qg": ("sonnet55-anthropic-a19-qg", "S2")}
CONTRASTS = [("qwen", "qg", "s1e"), ("qwen", "qg", "s3"), ("qwen", "s3", "s1e"),
             ("sonnet", "qg", "s1e"), ("sonnet", "qg", "s3"), ("sonnet", "s3", "s1e")]
DRAWS, SEED = 10000, 19
out = []


def emit(s=""):
    out.append(s)
    print(s)


def load(folder, fname):
    p = RES / folder / f"{fname}.jsonl"
    recs = {}
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            if r["id"] in Q and Q[r["id"]]["split"] == "scored":
                recs[r["id"]] = r
    return recs


def right(r):
    a = r.get("answer")
    return a is not None and abs(float(a) - G[r["id"]]["gold"]) <= 1e-3


def outcome(r):
    """Category of a record: right, wrong value, or one of the no-answer kinds."""
    if right(r):
        return "right"
    if r.get("answer") is not None:
        return "wrong value"
    if r.get("wall_clock_stub"):
        return "no answer: wall clock (watchdog, 900 s)"
    e = (r.get("error") or "")
    if "steps" in e and ("no final" in e or "no answer after" in e):
        return "no answer: step cap"
    if "rows, not one" in e or "several named" in e:
        return "no answer: not one row"
    if "no query ran" in e or "No valid query" in e:
        return "no answer: no valid query"
    return "no answer: other (" + re.sub(r"\d+", "N", e)[:30] + ")"


DATA = {k: load(*v) for k, v in CELLS.items()}


def acc(recs, ids):
    n = [i for i in ids if i in recs]
    return sum(right(recs[i]) for i in n), len(n)


def boot_diff(a, b, ids, rng):
    """Mean paired difference right(a) - right(b) with a question bootstrap within knob cells."""
    ids = [i for i in ids if i in a and i in b]
    if not ids:
        return None
    d = np.array([int(right(a[i])) - int(right(b[i])) for i in ids], float)
    cell = defaultdict(list)
    for j, i in enumerate(ids):
        cell[Q[i]["template"]].append(j)
    draws = np.empty(DRAWS)
    for k in range(DRAWS):
        idx = np.concatenate([rng.choice(v, len(v)) for v in cell.values()])
        draws[k] = d[idx].mean()
    return d.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5), len(ids), \
        int(((d > 0)).sum()), int((d < 0).sum())


def boot_acc(recs, ids, rng):
    ids = [i for i in ids if i in recs]
    if not ids:
        return None
    v = np.array([int(right(recs[i])) for i in ids], float)
    cell = defaultdict(list)
    for j, i in enumerate(ids):
        cell[Q[i]["template"]].append(j)
    draws = np.array([v[np.concatenate([rng.choice(c, len(c)) for c in cell.values()])].mean()
                      for _ in range(DRAWS)])
    return v.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5), len(ids)


def main():
    rng = np.random.default_rng(SEED)
    emit("# Amendment 19: the difficulty sweep (qwen-3.8-27b and Sonnet 5.5), readings from the result files")
    emit(f"scored questions {len(SCORED)}; families F1 (each of n genes), F2 (at least ceil(n/2) of n), "
         "F3 (hierarchy, closed form); knob grids from the realized grid.")
    emit()
    emit("## Records per cell (scored; a missing cell has not run)")
    for k, r in DATA.items():
        emit(f"  {k:11s} {len(r):3d} of {len(SCORED)} records, {sum(right(x) for x in r.values())} right")

    emit()
    emit("## R1 Accuracy per cell of the grid: right / questions with a record")
    cols = [f"{f}-{n}" for f in FAMILIES for n in KNOBS[f]]
    emit(f"  {'cell':11s} " + " ".join(f"{c:>6s}" for c in cols))
    for k, r in DATA.items():
        if not r:
            emit(f"  {k:11s} no records")
            continue
        row = []
        for f in FAMILIES:
            for n in KNOBS[f]:
                a, m = acc(r, [i for i in SCORED if Q[i]["template"] == f"{f}-{n}"])
                row.append(f"{a}/{m}".rjust(6))
        emit(f"  {k:11s} " + " ".join(row))
    emit()
    emit("  Per family, all knob values pooled (question bootstrap, 95%):")
    for k, r in DATA.items():
        for f in FAMILIES:
            b = boot_acc(r, [i for i in SCORED if Q[i]["family"] == f], rng)
            if b:
                emit(f"  {k:11s} {f}: {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}] (n {b[3]})")

    emit()
    emit("## R1b Second axis: accuracy by realized lineage (rows) of the instance, all families pooled")
    bins = [(1, 20), (21, 60), (61, 150), (151, 300), (301, 600)]
    emit(f"  {'cell':11s} " + " ".join(f"{lo}-{hi}".rjust(11) for lo, hi in bins))
    for k, r in DATA.items():
        if not r:
            continue
        row = []
        for lo, hi in bins:
            a, m = acc(r, [i for i in SCORED if lo <= G[i]["lineage"] <= hi])
            row.append(f"{a}/{m}".rjust(11))
        emit(f"  {k:11s} " + " ".join(row))
    emit("  datasets touched (of 28): " + ", ".join(
        f"{Q[i]['template']}: {G[i]['datasets']}" for i in SCORED[:0]) + "see results/amend19_realized_grid.txt")

    emit()
    emit("## R2 Knob value at which accuracy first falls below half its value at the lowest knob")
    for k, r in DATA.items():
        if not r:
            continue
        for f in FAMILIES:
            accs = []
            for n in KNOBS[f]:
                a, m = acc(r, [i for i in SCORED if Q[i]["template"] == f"{f}-{n}"])
                accs.append(a / m if m else None)
            if not accs or accs[0] in (None, 0):
                emit(f"  {k:11s} {f}: lowest-knob accuracy {accs[0]}: not defined")
                continue
            hit = next((KNOBS[f][j] for j, v in enumerate(accs) if v is not None and v < 0.5 * accs[0]), None)
            emit(f"  {k:11s} {f}: lowest {accs[0]:.2f}; first below half at " + (f"n/m = {hit}" if hit else "not reached"))

    emit()
    emit("## R3 Outcome categories per cell (all scored records)")
    for k, r in DATA.items():
        if not r:
            continue
        c = Counter(outcome(x) for x in r.values())
        emit(f"  {k:11s} " + "; ".join(f"{e} x{n}" for e, n in c.most_common()))
    emit("  Same, NeuroLang arms and S3, split at the low knob (F1 n<8, F2 n<6, F3) and the high knob:")
    for k in ("qwen q0", "qwen qg", "qwen s3", "sonnet qg", "sonnet s3"):
        r = DATA[k]
        for part in ("low", "high"):
            ids = [i for i in r if (((Q[i]["family"] == "F1" and Q[i]["knob"] >= 8) or
                                     (Q[i]["family"] == "F2" and Q[i]["knob"] >= 6)) == (part == "high"))]
            c = Counter(outcome(r[i]) for i in ids)
            if c:
                emit(f"  {k:11s} {part:4s}: " + "; ".join(f"{e} x{n}" for e, n in c.most_common()))

    emit()
    emit("## R4 Paired contrasts (a - b), per family. 'refusals as wrong': all questions with both records;")
    emit("   'common subset': only questions where neither arm ended in a no-answer category.")
    for model, a, b in CONTRASTS:
        ra, rb = DATA[f"{model} {a}"], DATA[f"{model} {b}"]
        if not ra or not rb:
            emit(f"  {model} {a} - {b}: no records yet")
            continue
        for f in FAMILIES:
            ids = [i for i in SCORED if Q[i]["family"] == f]
            d = boot_diff(ra, rb, ids, rng)
            common = [i for i in ids if i in ra and i in rb and not outcome(ra[i]).startswith("no answer")
                      and not outcome(rb[i]).startswith("no answer")]
            c = boot_diff(ra, rb, common, rng)
            fmt = lambda x: "no questions" if x is None else (
                f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] (n {x[3]}, McNemar {x[4]}/{x[5]})")
            emit(f"  {model} {a} - {b}, {f}: refusals as wrong {fmt(d)}; common subset {fmt(c)}")

    emit()
    emit("## R5 Method of the correct SQL answers on the sweep (S1E, S1X; audit_a18_run1 classes)")
    try:
        import audit_a18_run1 as au
        from sql_agent import Database
        au_db = Database()
        au.QUESTIONS = {i: {"question": Q[i]["question"]} for i in Q}
        au.GOLD = G
        for k in ("qwen s1e", "qwen s1x", "sonnet s1e"):
            c = Counter()
            for i, r in DATA[k].items():
                if right(r):
                    c[au.method(r, au_db)] += 1
            emit(f"  {k:11s} right {sum(c.values())}: " + "; ".join(f"{m} x{n}" for m, n in c.most_common()))
    except Exception as e:  # the audit module needs duckdb and the tables
        emit(f"  not computed here: {type(e).__name__}: {e}")

    emit()
    emit("## R6 Step-cap sensitivity (25 vs 50 steps, only the questions whose 25-step record ended at the cap;")
    emit("   the 900 s watchdog of the runner applies to both)")
    for k, (folder, f) in {"qwen q0": ("qwen38-27b-ilaas-a19-q0", "S2"), "qwen qg": ("qwen38-27b-ilaas-a19-qg", "S2"),
                           "sonnet qg": ("sonnet55-anthropic-a19-qg", "S2")}.items():
        r50 = load(folder + "-steps50", f)
        if not r50:
            emit(f"  {k:11s} no steps50 records")
            continue
        c = Counter(outcome(x) for x in r50.values())
        emit(f"  {k:11s} {len(r50)} capped questions re-run at 50 steps: " + "; ".join(
            f"{e} x{n}" for e, n in c.most_common()))
        cost = sum((x.get("usage") or {}).get("list_cost", 0) for x in r50.values())
        emit(f"  {'':11s} list cost of the re-run {cost:.2f} USD")

    emit()
    emit("## Cost (list price, USD, from the usage field of the records)")
    for k, r in DATA.items():
        cs = [x["usage"]["list_cost"] for x in r.values() if isinstance(x.get("usage"), dict)]
        if cs:
            emit(f"  {k:11s} total {sum(cs):7.2f} over {len(cs)} records, mean {np.mean(cs):.3f}")

    (RES / "amend19_analysis.txt").write_text("\n".join(out) + "\n")
    tex = ["% generated by amend19.py"]
    for k, r in DATA.items():
        for f in FAMILIES:
            a, m = acc(r, [i for i in SCORED if Q[i]["family"] == f])
            name = re.sub(r"[^A-Za-z]", "", k.title()) + f
            tex.append(f"\\newcommand{{\\ampnd{name}}}{{{a}/{m}}}" if m else f"% {k} {f}: no records")
    (RES / "amend19_macros.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
