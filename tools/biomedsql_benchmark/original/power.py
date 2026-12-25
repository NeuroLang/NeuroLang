"""Power of the paired N - S comparison on the 544 questions, without any
model call.

    python power.py          # writes results/power.txt and results/power.json

There is no SQL arm and no EX in the existing records: they hold one arm
(NeuroLang, Sonnet 5.5) under several conditions and runs, scored by the
judge. Pairs of single runs on the same items stand in for the N - S pair:

* **floor**: two runs of one condition (truly equal arms);
* **between conditions**: two conditions, run k against run k (arms that
  differ in their prompt, closer to two arms that differ in language).

Records: ``B/results/test_answers.jsonl`` (80 items, 20 templates; A, B, C,
3 runs) and ``B/strategies/results/answers.jsonl`` (160 items, 40
templates; A 3 runs, S1, S2). An item is 1 when the judge says correct.

For a pair, d is the per-item difference, centred on its mean (the arms
truly equal). A synthetic 544-question set takes, for each of the 38
templates of the sample with its real size m (1 to 16), a donor template of
the pair at random and m of the donor's d with replacement. Its 95%
interval for the mean of d over questions is computed (a) by a bootstrap
over templates (the 38 templates resampled with all their questions) and
(b) by a bootstrap over questions. Over SETS synthetic sets: the median
half-width, and the margin with 80% power: the 80th percentile of minus
the lower bound (the margin M such that the lower bound lies above -M in
80% of sets of truly equal arms).
"""

import collections
import json

import numpy as np

from orig_common import BENCH, HERE, RESULTS

SETS, DRAWS, SEED = 400, 2000, 26


def load(path, key):
    out = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        out[f"{r[key]}{r['run']}"][r["id"]] = (r["template"],
                                                r.get("judge") == "correct")
    return out


def pairs():
    test = load(BENCH / "results/test_answers.jsonl", "condition")
    strat = load(BENCH / "strategies/results/answers.jsonl", "condition")
    out = []
    for c in "ABC":
        for i, j in ((1, 2), (1, 3), (2, 3)):
            out.append(("floor", f"test {c}{i}-{c}{j}", test[f"{c}{i}"],
                        test[f"{c}{j}"]))
    for i, j in ((1, 2), (1, 3), (2, 3)):
        out.append(("floor", f"strategies A{i}-A{j}", strat[f"A{i}"],
                    strat[f"A{j}"]))
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        for k in (1, 2, 3):
            out.append(("between", f"test {a}{k}-{b}{k}", test[f"{a}{k}"],
                        test[f"{b}{k}"]))
    for k in (1, 2, 3):
        for s in ("S11", "S21"):
            out.append(("between", f"strategies A{k}-{s[:2]}",
                        strat[f"A{k}"], strat[s]))
    out.append(("between", "strategies S1-S2", strat["S11"], strat["S21"]))
    return out


def donors(x, y):
    """The centred d of each template of the pair, as arrays."""
    ids = sorted(set(x) & set(y))
    d = np.array([float(x[i][1]) - float(y[i][1]) for i in ids])
    d -= d.mean()
    by = collections.defaultdict(list)
    for i, v in zip(ids, d):
        by[x[i][0]].append(v)
    return [np.array(v) for v in by.values()], len(ids)


def simulate(templates, sizes, rng):
    """(half-width, -lower bound) of the two bootstraps over SETS sets."""
    sizes = np.asarray(sizes)
    n, g = sizes.sum(), len(sizes)
    out = {"templates": [], "questions": []}
    for _ in range(SETS):
        picks = rng.integers(len(templates), size=g)
        values = [rng.choice(templates[p], size=m) for p, m in zip(picks, sizes)]
        sums = np.array([v.sum() for v in values])
        flat = np.concatenate(values)
        # (a) templates with their questions
        idx = rng.integers(g, size=(DRAWS, g))
        boot = sums[idx].sum(1) / sizes[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out["templates"].append(((hi - lo) / 2, -lo))
        # (b) questions
        qidx = rng.integers(n, size=(DRAWS, n))
        boot = flat[qidx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out["questions"].append(((hi - lo) / 2, -lo))
    return {k: (float(np.median([h for h, _ in v])),
                float(np.percentile([m for _, m in v], 80)))
            for k, v in out.items()}


def main():
    qs = json.load(open(HERE / "questions.json"))
    sizes = list(collections.Counter(
        q["template"] for q in qs if q["scored"]).values())
    rng = np.random.default_rng(SEED)
    rows = []
    for family, name, x, y in pairs():
        templates, n = donors(x, y)
        sd = float(np.concatenate(templates).std(ddof=1))
        res = simulate(templates, sizes, rng)
        rows.append({"family": family, "pair": name, "items": n,
                     "templates": len(templates), "sd_d": sd,
                     **{f"{k}_halfwidth": 100 * v[0] for k, v in res.items()},
                     **{f"{k}_margin80": 100 * v[1] for k, v in res.items()}})
        print(name, rows[-1], flush=True)
    summary = {}
    for family in ("floor", "between"):
        rs = [r for r in rows if r["family"] == family]
        summary[family] = {
            k: {"median": float(np.median([r[k] for r in rs])),
                "max": float(np.max([r[k] for r in rs]))}
            for k in ("templates_halfwidth", "templates_margin80",
                      "questions_halfwidth", "questions_margin80")}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "power.json").write_text(json.dumps(
        {"sets": SETS, "draws": DRAWS, "seed": SEED, "questions": sum(sizes),
         "templates": len(sizes), "pairs": rows, "summary": summary},
        indent=1) + "\n")
    lines = [
        "# Power of the paired N - S difference on the 544 questions "
        "(power.py; no model call)",
        f"{sum(sizes)} questions in {len(sizes)} templates (sizes "
        f"{min(sizes)} to {max(sizes)}); {SETS} synthetic sets of truly "
        f"equal arms, {DRAWS} bootstrap draws each, seed {SEED}",
        "stand-in pairs: NeuroLang (Sonnet 5.5) runs and conditions scored "
        "by the judge; no SQL arm and no EX exist in the records",
        "percentage points; half-width = median half-width of the 95% "
        "interval; margin80 = margin that the lower bound clears in 80% of "
        "sets",
        "",
        f"{'family':8s} {'statistic':22s} {'median':>7s} {'max':>7s}",
    ]
    for family, s in summary.items():
        for k, v in s.items():
            lines.append(f"{family:8s} {k:22s} {v['median']:7.1f} "
                         f"{v['max']:7.1f}")
    lines += ["", "per pair: items, templates, sd of d, half-width and "
              "margin80 by templates / by questions"]
    for r in rows:
        lines.append(
            f"  {r['family']:8s} {r['pair']:24s} {r['items']:4d} "
            f"{r['templates']:3d} sd {r['sd_d']:.3f}  templates "
            f"{r['templates_halfwidth']:5.1f} / {r['templates_margin80']:5.1f}"
            f"  questions {r['questions_halfwidth']:5.1f} / "
            f"{r['questions_margin80']:5.1f}")
    (RESULTS / "power.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
