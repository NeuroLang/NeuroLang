"""Amendment 19 (draft): draw the difficulty-sweep instances. No model call.

    uv run --no-sync --with duckdb --with numpy --with pandas --with pyarrow --with dd \
        python draw_sweep.py

Writes questions_sweep.json, gold_sweep.json, results/amend19_realized_grid.txt.
Families F1, F2, F3 and their knob grids are frozen here (PROTOCOL19_DRAFT.md).
An instance is admissible when: exact gold (BDD for F3; a 2^n dynamic programme for F1/F2, checked against the BDD where the lineage is at most 35 rows), answer in [0.02, 0.98], lineage
<= MAX_LINEAGE rows, Monte Carlo within 3 standard errors of the gold. A grid cell
needs SCORED admissible instances, else it is dropped here, before any model call.
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

import questions_hard as qh
from gold import Unit, all_, any_, row
from gold_hard import HardDB, ev, success
from hard_algebra import at_least, exact_bdd, lineage_of, monte_carlo

HERE = Path(__file__).resolve().parent
GRID = {"F1": [2, 4, 8, 12, 16, 24], "F2": [3, 4, 6, 8, 12, 16], "F3": [2, 4, 8, 16, 32]}
SCORED, DEV = 6, 2          # per cell; dev instances only drawn for the lowest and highest knob
MAX_LINEAGE, LOW, HIGH = 600, 0.02, 0.98
TRY = 400                   # candidate instances tried per cell
MC_N, SEED = 10**6, 19
BDD_CHECK_MAX_LINEAGE = 35   # the BDD blows up on shared datasets beyond this; the DP below is the gold


def names(gs):
    return ", ".join(gs[:-1]) + " and " + gs[-1]


def text(fam, p):
    if fam == "F1":
        return (f"What is the probability that each of the {len(p['genes'])} genes {names(p['genes'])} "
                f"has evidence for {qh.DISEASE[p['D']]} in a reliable QTL dataset "
                "(not necessarily the same dataset for every gene)?")
    if fam == "F2":
        n = len(p["genes"])
        return (f"What is the probability that at least {math.ceil(n / 2)} of the {n} genes "
                f"{names(p['genes'])} have evidence for {qh.DISEASE[p['D']]} in a reliable QTL dataset "
                "(not necessarily the same dataset for each gene)?")
    return qh.TEXT["H6"].format(x=p["x"], H=p["H"])


def units(db, fam, p):
    if fam == "F1":
        return [Unit(all_(*[ev(db, g, p["D"]) for g in p["genes"]]))]
    if fam == "F2":
        return [Unit(at_least(math.ceil(len(p["genes"]) / 2), *[ev(db, g, p["D"]) for g in p["genes"]]))]
    return [Unit(any_(*success(db, p["x"], p["H"])))]


def dp_gold(db, p, k):
    """Exact P(at least k of the genes have reliable evidence for D), or P(all) when
    k = len(genes): dynamic programme over the 2^n subsets of satisfied genes.
    Datasets are independent; a reliable dataset adds each of its genes with its own
    evidence probability (independent rows). All terms are positive (no cancellation)."""
    genes, D = p["genes"], p["D"]
    n = len(genes)
    index = {g: i for i, g in enumerate(genes)}
    by_ds = defaultdict(list)
    for g in genes:
        for d in db.E_by[(g, D)]:
            by_ds[d].append(g)
    S = np.zeros(2 ** n)
    S[0] = 1.0
    for d in sorted(by_ds):
        X = S.copy()
        for g in by_ds[d]:
            i, q = index[g], db.prob[("E", d, g, D)]
            V = X.reshape(-1, 2, 2 ** i)
            a = V[:, 0, :].copy()
            V[:, 1, :] = V[:, 1, :] + q * a
            V[:, 0, :] = (1 - q) * a
        r = db.prob[("R", d)]
        S = (1 - r) * S + r * X
    pop = np.zeros(2 ** n, dtype=np.int8)
    for i in range(n):
        pop += ((np.arange(2 ** n) >> i) & 1).astype(np.int8)
    return float(S[pop >= k].sum())


def gene_pools(db):
    out = {}
    for D in qh.DISEASE:
        by = defaultdict(set)
        for (g, dis), ds in db.E_by.items():
            if dis == D and g not in qh.JUNK:
                for d in ds:
                    by[d].add(g)
        out[D] = [sorted(v) for _, v in sorted(by.items())]
    return out


def drug_headings(db):
    """{(drug, heading): m}: m indicated headings (rows of I) at or below heading."""
    parents = defaultdict(list)
    for h, cs in db.children.items():
        for c in cs:
            parents[c].append(h)
    by_drug = defaultdict(set)
    for k in db.prob:
        if k[0] == "I":
            by_drug[k[1]].add(k[2])
    out = {}
    for x, inds in by_drug.items():
        cover = defaultdict(set)
        for m in inds:
            seen, todo = {m}, [m]
            while todo:
                for p in parents.get(todo.pop(), []):
                    if p not in seen:
                        seen.add(p)
                        todo.append(p)
            for h in seen:
                cover[h].add(m)
        for h, ms in cover.items():
            out[(x, h)] = len(ms)
    return out


def candidates(db, fam, knob, rng, pools, dh):
    if fam == "F3":
        pairs = sorted(k for k, m in dh.items() if m == knob)
        rng.shuffle(pairs)
        return [dict(x=x, H=h) for x, h in pairs[:TRY]]
    out, Ds = [], sorted(qh.DISEASE)
    for i in range(TRY):
        D = Ds[i % len(Ds)]
        ok = [p for p in pools[D] if len(p) >= knob]
        if ok:
            out.append(dict(genes=sorted(rng.sample(rng.choice(ok), knob)), D=D))
    return out


def admissible(db, fam, p, mc_rng):
    us = units(db, fam, p)
    lin = set()
    for u in us:
        lin |= set(lineage_of(u))
    if not 2 <= len(lin) <= MAX_LINEAGE:
        return None, f"lineage {len(lin)}"
    if fam == "F3":
        g = sum(exact_bdd(u, db.prob) for u in us)
    else:
        n = len(p["genes"])
        g = dp_gold(db, p, n if fam == "F1" else math.ceil(n / 2))
        if len(lin) <= BDD_CHECK_MAX_LINEAGE:
            b = sum(exact_bdd(u, db.prob) for u in us)
            if abs(b - g) > 1e-9:
                return None, "DP and BDD disagree"
    if not LOW <= g <= HIGH:
        return None, "answer out of range"
    est = se2 = 0.0
    for u in us:
        e, s = monte_carlo(u, db.prob, mc_rng, n=MC_N, chunk=10**5)
        est, se2 = est + e, se2 + s * s
    se = float(np.sqrt(se2))
    ok = abs(est - g) <= 3 * max(se, 1e-7)
    if not ok:
        return None, "monte carlo disagrees"
    return {"gold": g, "lineage": len(lin),
            "datasets": sum(1 for k in lin if k[0] == "R"),
            "mc": {"estimate": est, "se": se, "ok": True}}, ""


def main():
    db = HardDB()
    pools, dh = gene_pools(db), drug_headings(db)
    mc_rng = np.random.default_rng(SEED)
    questions, golds, log = [], {}, []
    log.append("# Amendment 19 realized grid (draw_sweep.py; no model call)")
    log.append(f"seed {SEED}; admissible: BDD gold, answer in [{LOW}, {HIGH}], lineage <= {MAX_LINEAGE}, MC within 3 se")
    log.append(f"{'cell':8s} {'tried':>5s} {'admiss':>6s} {'kept':>5s}  lineage (min/med/max)   datasets (min/med/max)   rejected")
    for fam, grid in GRID.items():
        for knob in grid:
            rng = random.Random(f"a19-{fam}-{knob}")
            want = SCORED + (DEV if knob in (grid[0], grid[-1]) else 0)
            cand = candidates(db, fam, knob, rng, pools, dh)
            kept, seen, rej = [], [], defaultdict(int)
            for p in cand:
                key = json.dumps(p, sort_keys=True)
                if key in seen:
                    continue
                seen.append(key)
                g, why = admissible(db, fam, p, mc_rng)
                print(f"{fam}-{knob} try {len(seen)}: {why or 'ok'}", flush=True)
                if g is None:
                    rej[why] += 1
                    continue
                kept.append((p, g))
                if len(kept) == want:
                    break
            ok = len(kept) >= SCORED
            ls = sorted(g["lineage"] for _, g in kept) or [0]
            ds = sorted(g["datasets"] for _, g in kept) or [0]
            log.append(f"{fam}-{knob:<4d} {len(seen):5d} {len(kept):6d} {'yes' if ok else 'DROPPED':>7s}"
                       f"  {ls[0]}/{ls[len(ls) // 2]}/{ls[-1]}   {ds[0]}/{ds[len(ds) // 2]}/{ds[-1]}   "
                       + ", ".join(f"{k} x{v}" for k, v in sorted(rej.items())))
            if not ok:
                continue
            for n, (p, g) in enumerate(kept):
                qid = f"{fam}-{knob}-{n}"
                questions.append({"id": qid, "family": fam, "knob": knob, "template": f"{fam}-{knob}",
                                  "level": f"{fam}-{knob}", "params": p,
                                  "split": "scored" if n < SCORED else "dev",
                                  "question": text(fam, p)})
                golds[qid] = g
    json.dump(questions, open(HERE / "questions_sweep.json", "w"), indent=1)
    json.dump(golds, open(HERE / "gold_sweep.json", "w"), indent=1)
    n_scored = sum(q["split"] == "scored" for q in questions)
    log.append(f"{n_scored} scored and {len(questions) - n_scored} dev questions in "
               f"{len({q['template'] for q in questions})} cells")
    (HERE / "results" / "amend19_realized_grid.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
