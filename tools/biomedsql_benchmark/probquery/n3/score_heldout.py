"""Amendment 23, part A: calibration of the support on held-out studies. No language model.

    python score_heldout.py --tables ~/claude/n3/schaefer400 [--areas AGENT_TABLES] --out ../results/amend23_heldout_schaefer400.json

For each definition of activation (half: main; integrated; count) and each event:
  one      region r is active                       (all regions)
  both     regions or areas r and r' are both active (areas with --areas, else all pairs of regions)
  any      at least one parcel of an area is active  (with --areas)
  reverse  the study is about c, given that the area (region) is active; held-out studies weighted by
           their probability that it is
the support is the event's probability for a training study about c, and each held-out study about c gives the
outcome q, the event's probability in that study under the same definition. Scores in expectation over worlds.
  gap    mean support / mean outcome
  rece   sum over ten equal-count bins of the support of |sum p - sum q|, over sum q (ECE / base rate)
  ece5   the ECE with the five bins of the paper
  skill  1 - Brier / Brier of the concept-free share (the same event over all training studies)
Intervals: 95 %, 2,000 draws of held-out studies, the same draws for every definition.
Primary: rece(half) - rece(count) for one and for both, Schaefer 400, against the margin 0.05.
Common outcome: half and count both scored against the count's outcome (AUC, by n1_neurostore.paired_ci).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H / "n2" / "n1"))
import n1_neurostore as m  # noqa: E402

DEFS, MARGIN, DRAWS, SEED = ["half", "integrated", "count"], 0.05, 2000, 23
EDGES5 = np.array([0.1, 0.25, 0.5, 0.75])


def matrices(tables, col, studies, regions):
    t = pd.read_parquet(tables / "tuples.parquet", columns=["study", "region", col])
    t = t[t.study.isin(studies)]
    P = np.zeros((len(studies), len(regions)))
    P[t.study.map(studies).to_numpy(), t.region.map(regions).to_numpy()] = t[col].to_numpy()
    return P


def noisy_or(P, groups):
    with np.errstate(divide="ignore"):
        L = np.log1p(-P)
    return np.stack([1 - np.exp(L[:, g].sum(1)) for g in groups], 1)


def stats(S, S0, Qrow, pairs, w=None):
    """Per held-out study sums; pairs: (study row, concept row). S[c, item], Qrow(i) -> q over items."""
    pred = np.concatenate([S[c] for _, c in pairs])
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, 11)[1:-1]))
    k = len(edges) + 1
    out = {}
    for i, c in pairs:
        p, q = S[c], Qrow(i, c)
        wt = np.ones_like(p) if w is None else w(i)
        b, b5 = np.searchsorted(edges, p, side="left"), np.searchsorted(EDGES5, p, side="left")
        p0 = S0[c] if S0.ndim == 2 else S0
        v = np.concatenate([np.bincount(b, wt * p, k), np.bincount(b, wt * q, k), np.bincount(b5, wt * p, 5), np.bincount(b5, wt * q, 5),
                            [(wt * ((p - q) ** 2 + q * (1 - q))).sum(), (wt * ((p0 - q) ** 2 + q * (1 - q))).sum(), wt.sum()]])
        out[i] = out.get(i, 0) + v
    return k, np.stack([out[i] for i in sorted(out)])


def scores(k, M):
    """M: draws x stats"""
    sp, sq, s5p, s5q = M[:, :k], M[:, k:2 * k], M[:, 2 * k:2 * k + 5], M[:, 2 * k + 5:2 * k + 10]
    b, b0, n = M[:, -3], M[:, -2], M[:, -1]
    tot = sq.sum(1)
    return {"base_rate": tot / n, "gap": sp.sum(1) / tot, "rece": np.abs(sp - sq).sum(1) / tot,
            "ece5": np.abs(s5p - s5q).sum(1) / n, "skill": 1 - b / b0}


def summary(x):
    return {"point": float(x[0]), "ci": [float(v) for v in np.percentile(x[1:], [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--areas", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    st = pd.read_parquet(a.tables / "studies.parquet")
    con = pd.read_parquet(a.tables / "concept_of.parquet")
    reg = pd.read_parquet(a.tables / "regions.parquet").region.tolist()
    regions = {r: j for j, r in enumerate(reg)}
    tr, he = ({s: i for i, s in enumerate(sorted(st[st.held == h].study))} for h in (False, True))
    concepts = {c: j for j, c in enumerate(sorted(con.concept.unique()))}
    T, U = np.zeros((len(tr), len(concepts))), np.zeros((len(he), len(concepts)))
    for X, idx in ((T, tr), (U, he)):
        k = con[con.study.isin(idx)]
        X[k.study.map(idx).to_numpy(), k.concept.map(concepts).to_numpy()] = 1
    pairs = [(int(i), int(c)) for i, c in np.argwhere(U)]
    n = T.sum(0)[:, None]
    groups = None
    if a.areas:
        lab = pd.read_parquet(a.areas / "region_label.parquet").groupby("name").region.apply(list)
        groups = [[regions[r] for r in v] for v in lab if 2 <= len(v) <= 20]
    rng = np.random.default_rng(SEED)
    # the same draws of held-out studies everywhere (every held-out study has a concept, so all have rows)
    W = np.vstack([np.ones(len(he))] + [np.bincount(rng.integers(0, len(he), len(he)), minlength=len(he)) for _ in range(DRAWS)])
    res = {"tables": a.tables.name, "n_train": len(tr), "n_heldout": len(he), "n_concepts": len(concepts), "margin": MARGIN,
           "n_study_concept_pairs": len(pairs), "events": {}}
    raw, keep = {}, {}
    for d in DEFS:
        Pt, Ph = matrices(a.tables, d, tr, regions), matrices(a.tables, d, he, regions)
        At, Ah = (noisy_or(X, groups) if groups else X for X in (Pt, Ph))
        iu = np.triu_indices(At.shape[1], 1)
        ev = {"one": ((T.T @ Pt) / n, Pt.mean(0), lambda i, c, X=Ph: X[i], None)}
        if groups:
            ev["any"] = ((T.T @ At) / n, At.mean(0), lambda i, c, X=Ah: X[i], None)
        Sb = np.stack([((At * T[:, [c]]).T @ At)[iu] / n[c, 0] for c in range(len(concepts))])
        ev["both"] = (Sb, (At.T @ At)[iu] / len(tr), lambda i, c, X=Ah: X[i][iu[0]] * X[i][iu[1]], None)
        Sr = (T.T @ At) / At.sum(0)
        rate = np.repeat(T.mean(0)[:, None], At.shape[1], 1)
        for name, (S, S0, Q, w) in ev.items():
            k, M = stats(S, S0, Q, pairs)
            raw[name, d] = scores(k, W @ M)
        allp = [(i, c) for i in range(len(he)) for c in range(len(concepts))]
        k, M = stats(Sr, rate, lambda i, c: np.full(At.shape[1], U[i, c]), allp, w=lambda i, X=Ah: X[i])
        raw["reverse", d] = scores(k, W @ M)
        keep[d] = (ev["one"][0], Ph)
    for (name, d), s in raw.items():
        res["events"].setdefault(name, {})[d] = {x: summary(v) for x, v in s.items()}
    for name in res["events"]:
        for d in ("half", "integrated"):
            diff = summary(raw[name, d]["rece"] - raw[name, "count"]["rece"])
            lo, hi = diff["ci"]
            diff["reading"] = ("as well calibrated as the count" if hi < MARGIN else "worse calibrated than the count" if lo > MARGIN else "not settled")
            res["events"][name][d]["rece_minus_count"] = diff
    y = np.concatenate([keep["count"][1][i] for i, _ in pairs])
    cl = np.repeat([i for i, _ in pairs], len(reg))
    p1, p2 = (np.concatenate([keep[d][0][c] for _, c in pairs]) for d in ("half", "count"))
    res["common_outcome_half_minus_count"] = m.paired_ci(p1, p2, y, cl, 200, np.random.default_rng(SEED))
    json.dump(res, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
