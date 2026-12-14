"""The readings of PROTOCOL.md, amendment 12 (qwen-3.8-27b on ILAAS: the SQL
arms S1 and S1E and the Datalog arms Q0 and QG, fresh and original sets).
Written before any scored run.

    uv run --no-sync --with duckdb python amend12.py [--dev]

Cells (``results/qwen38-27b-ilaas-a12-<arm>-<set>/``, arm s1, s1e, q0 or qg,
set fresh or original; ``-r`` folders hold the last questions of a cell run
by a second client, ``-rerun`` folders the questions rerun once after an
infrastructure failure, whose records replace the failed ones). The Datalog
cells of the ORIGINAL set are amendment 11's (``qwen38-27b-ilaas-q0-original``,
``qwen38-27b-ilaas-qg-original`` and its ``-r``), reused, not rerun. Amendment
11's S1 and QG fresh cells are loaded as replicates, never in a reading.
``--dev``: the 44 dev questions of the fresh set (``<cell>/dev/``).

Correct, intervals, pairing: as amend8.py (|answer - gold| <= 1e-3, P7 1%; no
answer wrong; 95% percentile intervals of 10,000 draws of the templates, seed
5; a paired difference is the mean over the questions of both cells).
Self-contained (SQL): classify_sql.classify. Declarative (Datalog):
classify_queries.classify. Both are "verifiable" in the sense of the
protocol; the two checks differ.
"""

import argparse
from collections import Counter

import numpy as np

import amend8
import amend9
from amend8 import load_cell, mean_ci, paired
from amend9 import load_sql, pair_levels
from score import LEVELS
from sql_agent import Database

T = "qwen38-27b-ilaas-"
A12 = T + "a12-"
SETN = {"fresh": "fresh", "original": "orig"}
ARMS = ("s1", "s1e", "q0", "qg")
NAMES = {"s1": "S1", "s1e": "S1E", "q0": "Q0", "qg": "QG"}
HARD = {"P4", "P5", "P6", "P7"}
P567 = {"P5", "P6", "P7"}


def verifiable(r):
    return r["selfc"] if "selfc" in r else r["declarative"]


def load(arm, st, db, dev=False):
    """One cell of this amendment; Datalog on the original set: amendment 11's."""
    if arm in ("s1", "s1e"):
        recs = load_sql(f"{A12}{arm}-{st}", SETN[st], db, dev)
    elif st == "original" and not dev:
        recs = load_cell(f"{T}{arm}-original", "orig")
    else:
        recs = load_cell(f"{A12}{arm}-{st}", SETN[st], dev)
    for r in recs.values():
        r["verif"] = verifiable(r)
        qs = r.get("query_size") or {}
        r["qlines"] = qs.get("lines", np.nan)
    return recs


def table(title, cells, rng):
    print(f"\n{title}")
    print(f"{'cell':<18}{'n':>4}{'correct':>18}{'verifiable':>18}{'calls':>7}"
          f"{'lines':>7}{'none':>6}")
    for name, recs in cells.items():
        if not recs:
            continue
        ids = sorted(recs)
        out = []
        for key in ("correct", "verif"):
            m, lo, hi = mean_ci({i: float(recs[i][key]) for i in ids}, ids,
                                recs, rng)
            out.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        have = [i for i in ids if np.isfinite(recs[i]["qlines"])]
        lines = np.mean([recs[i]["qlines"] for i in have]) if have else np.nan
        none = sum(recs[i]["answer"] is None for i in ids)
        print(f"{name:<18}{len(ids):>4} {out[0]:>17} {out[1]:>17}"
              f"{np.mean([recs[i]['calls'] for i in ids]):>7.1f}{lines:>7.1f}"
              f"{none:>6}")


def per_level(cells):
    for label, f in (("correct / n", lambda rs: f"{sum(r['correct'] for r in rs):>3}/{len(rs):<3}"),
                     ("verifiable", lambda rs: f"{sum(r['verif'] for r in rs):>3}/{len(rs):<3}"),
                     ("mean final-query lines", lambda rs: f"{np.nanmean([r['qlines'] for r in rs]) if any(np.isfinite(r['qlines']) for r in rs) else float('nan'):>7.1f}"),
                     ("mean model calls", lambda rs: f"{np.mean([r['calls'] for r in rs]):>7.1f}")):
        print(f"\nPer level: {label}")
        print(f"{'cell':<18}" + "".join(f"{lv:>9}" for lv in LEVELS))
        for name, recs in cells.items():
            row = ""
            for lv in LEVELS:
                rs = [r for r in recs.values() if r["level"] == lv]
                row += f"{f(rs):>9}" if rs else " " * 9
            print(f"{name:<18}{row}")


def cross(cells, rng, st):
    """Cross-arm readings of one set: accuracy and verifiable share, paired."""
    pairs = [("s1e", "s1"), ("qg", "q0"), ("s1e", "qg"), ("s1e", "q0"),
             ("s1", "qg"), ("s1", "q0")]
    for a, b in pairs:
        ca, cb = cells[a], cells[b]
        print(f"\n {st}: {NAMES[a]} - {NAMES[b]}")
        paired(ca, cb, "correct", rng, "accuracy, all levels")
        pair_levels(ca, cb, "correct", rng, HARD, "accuracy P4-P7")
        pair_levels(ca, cb, "correct", rng, P567, "accuracy P5-P7")
        for lv in LEVELS:
            pair_levels(ca, cb, "correct", rng, {lv}, f"accuracy {lv}")
        paired(ca, cb, "verif", rng, "verifiable share, all levels")
        pair_levels(ca, cb, "verif", rng, HARD, "verifiable share P4-P7")


def prediction_9(fresh, rng):
    """Amendment 9's four predictions, as amend9.py, on this model."""
    s1, s1e = fresh["s1"], fresh["s1e"]
    for r in list(s1.values()) + list(s1e.values()):
        r["selfc"] = r["cls"] == "self-contained"
    print("\nAmendment 9's readings, S1E - S1, fresh (primary)")
    pf = amend9.readings("fresh", s1, s1e, rng)
    m, lo, hi = pf["selfc"]
    print(f"1. self-contained share S1E - S1 = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]: "
          + ("CONFIRMED" if m >= 0.30 and lo > 0 else
             "FAILED" if m <= 0 else "NOT SHOWN"))
    ma, loa, hia = pf["correct47"]
    ms = pf["selfc47"][0]
    print(f"2. P4-P7: accuracy diff {ma:+.3f} [{loa:+.3f}, {hia:+.3f}], "
          f"self-contained diff {ms:+.3f}: " + ("CONFIRMED" if ma < ms else "FAILED")
          + (" (accuracy falls)" if ma < 0 else " (accuracy does not fall)"))
    means = []
    for lv in LEVELS:
        v = [r["qlines"] for r in s1e.values()
             if r["level"] == lv and np.isfinite(r["qlines"])]
        means.append(np.mean(v) if v else np.nan)
    print("   S1E mean lines by level: " + "  ".join(
        f"{lv} {m:.1f}" for lv, m in zip(LEVELS, means)))
    rank = lambda x: np.argsort(np.argsort(x))
    ok = np.isfinite(means)
    rho = np.corrcoef(rank(np.array(means)[ok]), rank(np.arange(7)[ok]))[0, 1]
    hard = np.nanmean([r["qlines"] for r in s1e.values() if r["level"] in HARD])
    easy = np.nanmean([r["qlines"] for r in s1e.values() if r["level"] in ("P1", "P2")])
    print(f"3. S1E lines (fresh) P4-P7 / P1-P2 = {hard / easy:.2f}, Spearman "
          f"with level {rho:.2f}: "
          + ("CONFIRMED" if hard / easy >= 2 and rho >= 0.7 else
             "FAILED" if hard / easy < 1.5 or rho < 0.3 else "NOT SHOWN"))
    wins = []
    for arm in ("q0", "qg"):
        sel = lambda r: {i: x for i, x in r.items() if x["level"] in P567}
        a, b = sel(s1e), sel(fresh[arm])
        ids = sorted(set(a) & set(b))
        wins.append(float(np.mean([a[i]["correct"] for i in ids])) <
                    float(np.mean([b[i]["correct"] for i in ids])))
    print(f"4. S1E below Q0 / QG on P5-P7 (fresh, point estimates): {wins}: "
          + ("CONFIRMED" if all(wins) else "FAILED" if not any(wins) else "PARTLY"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    db = Database()
    fresh = {a: load(a, "fresh", db, args.dev) for a in ARMS}
    if args.dev:
        cells = {f"{NAMES[a]} fresh dev": fresh[a] for a in ARMS}
        table("Dev questions of the fresh set", cells, rng)
        per_level(cells)
        for name, recs in cells.items():
            print(f"{name}: " + str(dict(Counter(r["cls"] for r in recs.values()))))
        return
    orig = {a: load(a, "original", db) for a in ARMS}
    cells = {f"{NAMES[a]} fresh": fresh[a] for a in ARMS}
    cells |= {f"{NAMES[a]} original": orig[a] for a in ARMS}
    table("Per cell (mean [95% CI over templates]); verifiable = self-contained "
          "(SQL) or declarative (Datalog)", cells, rng)
    per_level(cells)
    for name, recs in cells.items():
        print(f"{name:<18}" + str(dict(Counter(r["cls"] for r in recs.values()))))

    print("\n" + "=" * 60 + "\nPRIMARY readings, fresh set")
    prediction_9(fresh, rng)
    print("\nAmendment 8's primary readings, QG - Q0, fresh")
    paired(fresh["qg"], fresh["q0"], "correct", rng, "accuracy")
    paired(fresh["qg"], fresh["q0"], "declarative", rng, "declarative share")
    print("\nCross-arm readings, fresh")
    cross(fresh, rng, "fresh")

    print("\n" + "=" * 60 + "\nSECONDARY readings, original set "
          "(Q0, QG: amendment 11's runs, not same-run controls)")
    for r in list(orig["s1"].values()) + list(orig["s1e"].values()):
        r["selfc"] = r["cls"] == "self-contained"
    amend9.readings("original", orig["s1"], orig["s1e"], rng)
    print("\nAmendment 8's readings, QG - Q0, original")
    paired(orig["qg"], orig["q0"], "correct", rng, "accuracy")
    paired(orig["qg"], orig["q0"], "declarative", rng, "declarative share")
    print("\nCross-arm readings, original")
    cross(orig, rng, "original")

    print("\n" + "=" * 60 + "\nEXPLORATORY: qwen-3.8-27b minus Qwen3.6-27B "
          "(no prediction; Q0, QG: amendment 8's cells; S1: the old run)")
    for st in ("fresh", "original"):
        cur = fresh if st == "fresh" else orig
        for arm in ("q0", "qg"):
            old = load_cell(f"qwen36-27b-g-{arm}-{SETN[st]}", SETN[st])
            print(f"\n {NAMES[arm]} {st}: 3.8 - 3.6")
            paired(cur[arm], old, "correct", rng, "accuracy")
            paired(cur[arm], old, "declarative", rng, "declarative share")
            paired(cur[arm], old, "calls", rng, "model calls")
    old = load_sql("qwen36-27b", "orig", db)
    print("\n S1 original: 3.8 (a12) - 3.6 (the old run)")
    paired(orig["s1"], old, "correct", rng, "accuracy")
    paired(orig["s1"], old, "selfc", rng, "self-contained share")
    print("\n (S1E and the fresh S1 have no Qwen3.6 run: amendment 9 never ran.)")

    print("\n" + "=" * 60 + "\nREPLICATES: amendment 11's runs of the same "
          "configuration (S1 both sets, QG fresh), against this amendment's")
    for st, arm in (("fresh", "s1"), ("original", "s1")):
        rep = load_sql(f"{T}s1-{st}", SETN[st], db)
        for r in rep.values():
            r["verif"] = r["selfc"]
            r["qlines"] = np.nan
        cur = fresh if st == "fresh" else orig
        print(f"\n S1 {st}: a12 - a11")
        paired(cur[arm], rep, "correct", rng, "accuracy")
        paired(cur[arm], rep, "selfc", rng, "self-contained share")
    rep = load_cell(f"{T}qg-fresh", "fresh")
    print("\n QG fresh: a12 - a11")
    paired(fresh["qg"], rep, "correct", rng, "accuracy")
    paired(fresh["qg"], rep, "declarative", rng, "declarative share")


if __name__ == "__main__":
    main()
