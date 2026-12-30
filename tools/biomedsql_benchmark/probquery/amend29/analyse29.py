"""Amendment 29: the readings of the protocol, from the records of the four arms. No model call.

    chmod 700 ~/claude/calibration-a29-outcomes      # only once every run has ended
    uv run --no-project --with pandas --with pyarrow python analyse29.py [--model sonnet]    # writes results/amend29_analysis.txt
    ... analyse29.py --results DIR --outcomes FILE --made-up                                 # test on made-up records

The records must be complete; nothing is read while STOP exists. A missing answer takes the constant of its question type in
every arm; an answer outside of [0, 1] is cut to it; both are counted. The runs of a question stay together. Intervals: 95 %,
10,000 draws of concepts and of held-out studies, crossed, seed 29; the calibration slope uses the first 1,000.
"""
import argparse
import json

from events import *

HERE = Path(__file__).resolve().parent
NAMES = {"alone": "LLM alone", "alonebase": "LLM told the base rate", "nl": "NeuroLang", "sql": "SQL"}
PROG = {"alone": "S0", "alonebase": "S0", "nl": "S2", "sql": "S1"}
FAR = 0.2


def reading(x):
    _, lo, hi = ci(x)
    return "SUCCESS, better calibrated" if hi < 0 else "FAILURE, worse calibrated" if lo > 0 else "NOT SETTLED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "sonnet"], default="sonnet")
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--outcomes", type=Path, default=HOME / "claude/calibration-a29-outcomes/outcomes_n29.npz")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--made-up", action="store_true")
    a = ap.parse_args()
    assert a.made_up == (a.results != HERE / "results"), "--made-up goes with another --results, and only with it"
    assert a.made_up or not (HERE / "STOP").exists(), "stopped: these records give no reading"
    tag, runs, arms = ("qwen38-27b-ilaas-a29-", (1, 2, 3), list(NAMES)) if a.model == "qwen" else ("sonnet55-anthropic-a29-", (1,), list(NAMES))
    gold = json.load(open(HERE / "gold_n29.json"))
    ids = [q["id"] for q in json.load(open(HERE / "questions_n29.json")) if q["split"] == "scored"]
    recs = {}
    for arm in arms:
        recs[arm] = []
        for k in runs:
            rs = [json.loads(x) for x in open(a.results / f"{tag}{arm}-r{k}" / f"{PROG[arm]}.jsonl")]
            assert len(rs) == len(ids) and {r["id"] for r in rs} == set(ids), f"{arm} run {k}: {len(rs)} records of {len(ids)}"
            by = {r["id"]: r for r in rs}
            recs[arm].append([by[i] for i in ids])
    z = np.load(a.outcomes)
    assert list(z["ids"]) == ids
    g, typ, one, free = (np.array([gold[i][k] for i in ids]) for k in ("gold", "type_constant", "one_constant", "free"))
    kind = np.array([gold[i]["type"] for i in ids])
    B = Boot([gold[i] for i in ids], a.draws, 29, list(zip(z["w"], z["q"])))
    m = B.m[0]
    assert (z["w"].sum(1) > 0).all(), "a question that no held-out study can answer"
    raw = {arm: [[r["answer"] for r in rs] for rs in v] for arm, v in recs.items()}
    X = {arm: np.array([[typ[j] if x is None else min(max(x, 0), 1) for j, x in enumerate(r)] for r in v]) for arm, v in raw.items()}
    base = {"one number per type": typ[None], "one number": one[None], "concept left out": free[None], "reference": g[None]}
    out = [f"# {'MADE-UP RECORDS, a test, not a result. ' if a.made_up else ''}Amendment 29, analyse29.py, {a.model}: {len(ids)} questions, "
           f"{len(set(B.c))} concepts, runs {len(runs)}; differences in Brier score x 1000", ""]
    P = out.append
    for label, x in (("PRIMARY", "nl"), ("ATTRIBUTION", "sql")):
        d = B.diff(brier, X[x], X["alonebase"])
        P(f"{label}, {NAMES[x]} minus {NAMES['alonebase']}: {fmt(d, 1e3)}: {reading(d)}")
    P("\nSecondary, Brier score x 1000")
    for x, y in (("nl", "sql"), ("alonebase", "alone"), ("nl", "alone"), ("sql", "alone")):
        if x in X and y in X:
            P(f"  {NAMES[x]} minus {NAMES[y]}: {fmt(B.diff(brier, X[x], X[y]), 1e3)}")
    for x in X:
        for y in base:
            P(f"  {NAMES[x]} minus {y}: {fmt(B.diff(brier, X[x], base[y][0]), 1e3)}")
    P("Secondary, log score x 1000, probabilities cut to [0.001, 0.999]")
    for y in [k for k in X if k != "nl"]:
        P(f"  NeuroLang minus {NAMES[y]}: {fmt(B.diff(logloss, X['nl'], X[y]), 1e3, 1)}")
    P(f"\n{'':24s}{'rms error':>10s}{'slope':>22s}{'intercept at slope 1':>24s}{'reliability':>13s}{'resolution':>12s}   stated/observed in five equal-count bins")
    n = 1 + min(1000, a.draws)
    for name, p in [(NAMES[k], v) for k, v in X.items()] + list(base.items()):
        flat, obs = p.ravel(), np.tile(m, len(p))
        if np.ptp(flat) == 0:
            P(f"{name:24s}{np.sqrt(((p - m) ** 2).mean()):>10.3f}")
            continue
        sl = np.array([slope(flat, np.tile(B.m[i], len(p)), np.tile(B.k[i], len(p))) for i in range(n)])
        bn = bins(flat, obs)
        rel, res = (sum(c * v for c, v in w) / len(flat) for w in ([(c, (s - o) ** 2) for c, s, o in bn], [(c, (o - obs.mean()) ** 2) for c, s, o in bn]))
        P(f"{name:24s}{np.sqrt(((p - m) ** 2).mean()):>10.3f}{fmt(sl[:, 1]):>22s}{fmt(sl[:, 0]):>24s}{rel:>13.5f}{res:>12.5f}   " + " ".join(f"{s:.3f}/{o:.3f}" for _, s, o in bn))
    P("\nAnswers: missing, outside of [0, 1], equal to 0, more than 0.2 from the reference, within the tolerance of Amendment 27")
    for arm, v in raw.items():
        flat = [(x, g[j]) for r in v for j, x in enumerate(r)]
        have = [(x, y) for x, y in flat if x is not None]
        P(f"  {NAMES[arm]}: {len(flat) - len(have)}, {sum(not 0 <= x <= 1 for x, _ in have)}, {sum(x == 0 for x, _ in have)}, {sum(abs(x - y) > FAR for x, y in have)}, "
          f"{sum(abs(x - y) <= min(max(.05 * y, 1e-4), .01) for x, y in have)} of {len(flat)}")
    P("\nBy question type, NeuroLang minus LLM told the base rate, Brier x 1000, no interval: "
      + ", ".join(f"{t} {1e3 * np.mean((((X['nl'] - m) ** 2).mean(0) - ((X['alonebase'] - m) ** 2).mean(0))[kind == t]):+.2f}" for t in TYPES))
    P(f"Billed: {sum(r['usage'].get('cost') or 0 for v in recs.values() for rs in v for r in rs):.2f} USD")
    f = a.results / "amend29_analysis.txt"
    f.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
