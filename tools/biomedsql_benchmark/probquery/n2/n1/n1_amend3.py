"""N1, Amendment 3: analyses as units, Cognitive Atlas concepts as terms,
6 mm kernel tuples on Schaefer 400 + Tian, supports computed by NeuroLang.

  python n1_amend3.py --data data --out amend3 --boot 1000
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import n1_neurostore as m  # noqa: E402

KERNEL_MM = 6.0
MIN_TRAIN_STUDIES = 30
HELDOUT_MAX_SHARE = 0.25


def norm(s):
    s = re.sub(r"[-_]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_list(raw):
    try:
        v = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return v if isinstance(v, list) else [v]


def study_concepts(path, cogat):
    cols = [c for c in pq.read_schema(path).names if c.endswith(".Concepts")]
    a = pd.read_parquet(path, columns=["study_id"] + cols)
    frames = []
    for c in cols:
        v = a[["study_id", c]].dropna()
        v = v.assign(concept=v[c].map(parse_list))[["study_id", "concept"]]
        frames.append(v.explode("concept"))
    L = pd.concat(frames).dropna()
    L["concept"] = L.concept.map(norm)
    L = L[L.concept.isin(cogat)].drop_duplicates()
    return L


def neurolang_support(reg, con, train_analyses):
    """support(c, r, PROB) by NeuroLang, lifted solvers only."""
    from neurolang.frontend import NeurolangPDL
    from neurolang.probabilistic import (
        dalvi_suciu_lift, small_dichotomy_theorem_based_solver)
    nl = NeurolangPDL()
    nl.probabilistic_solvers = (
        small_dichotomy_theorem_based_solver.solve_succ_query,
        dalvi_suciu_lift.solve_succ_query)
    nl.probabilistic_marg_solvers = (
        small_dichotomy_theorem_based_solver.solve_marg_query,
        dalvi_suciu_lift.solve_marg_query)
    nl.add_probabilistic_facts_from_tuples(
        reg[["p", "region", "analysis"]].itertuples(index=False, name=None),
        name="region_in")
    nl.add_tuple_set(con[["concept", "analysis"]].itertuples(
        index=False, name=None), name="concept")
    nl.add_uniform_probabilistic_choice_over_set(
        [(x,) for x in train_analyses], name="sel")
    with nl.scope:
        res = nl.execute_datalog_program(
            "support(c, r, PROB) :- (region_in(r, a) & sel(a) & concept(c, a))"
            " // (sel(a) & concept(c, a))\n"
            "ans(c, r, p) :- support(c, r, p)")
    df = res.as_pandas_dataframe() if hasattr(res, "as_pandas_dataframe") \
        else pd.DataFrame(res)
    df.columns = ["concept", "region", "support"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("amend3"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rel = a.data / "2026-11"
    log = {}
    t0 = time.time()

    years = pd.read_parquet(a.data / "2026-11-studies.parquet")[
        ["study_id", "year"]].dropna()
    years = years[years.year >= 1990].drop_duplicates("study_id")
    years["year"] = years.year.astype(int)
    vc = years.year.value_counts().sort_index()
    share = vc[::-1].cumsum()[::-1] / vc.sum()
    Y = int(share[share <= HELDOUT_MAX_SHARE].index.min())
    log["cutoff_year"] = Y
    year = years.set_index("study_id").year

    # concepts per study
    s = Path(a.data / "cogat.v2.owl").read_text(encoding="utf8")
    cogat = {norm(x) for x in re.findall(
        r"<rdfs:label[^>]*>([^<]+)</rdfs:label>", s) if x.strip()}
    sc = study_concepts(rel / "annotations.parquet", cogat)
    sc = sc[sc.study_id.isin(year.index)]
    sc["held"] = year.loc[sc.study_id].to_numpy() >= Y
    ntr = sc[~sc.held].groupby("concept").study_id.nunique()
    kept = set(ntr[ntr >= MIN_TRAIN_STUDIES].index)
    sc = sc[sc.concept.isin(kept)]
    log["n_concepts"] = len(kept)

    # analyses and their kernel tuples
    coords = pd.read_parquet(rel / "coordinates.parquet",
                             columns=["id", "study_id", "x", "y", "z", "space"])
    coords = coords.dropna(subset=["x", "y", "z"])
    coords = coords[coords.study_id.isin(set(sc.study_id))]
    an_study = coords.drop_duplicates("id").set_index("id").study_id
    c2 = coords.drop(columns="study_id").rename(columns={"id": "study_id"})
    reg = pd.concat([m.kernel_on_atlas(c2, a.data / p, off, KERNEL_MM)
                     for p, off in m.ATLASES["schaefer400_tian"]])
    reg = reg.groupby(["study_id", "region"], as_index=False).p.max()
    reg = reg.rename(columns={"study_id": "analysis"})
    analyses = np.array(sorted(set(reg.analysis)))
    st = an_study.loc[analyses].to_numpy()
    held_an = year.loc[st].to_numpy() >= Y
    log["n_analyses"] = int(len(analyses))
    log["n_analyses_heldout"] = int(held_an.sum())
    log["n_studies"] = int(len(set(st)))
    log["n_studies_heldout"] = int(len(set(st[held_an])))
    regions = np.sort(reg.region.unique())
    log["n_regions"] = int(len(regions))

    con = pd.DataFrame({"analysis": analyses, "study_id": st}).merge(
        sc[["study_id", "concept"]], on="study_id")
    train = set(analyses[~held_an])
    con_tr = con[con.analysis.isin(train)]
    reg_tr = reg[reg.analysis.isin(train)]
    log["n_facts_train"] = int(len(reg_tr))
    log["n_concept_rows_train"] = int(len(con_tr))
    log["prep_seconds"] = round(time.time() - t0, 1)

    # supports by NeuroLang
    t1 = time.time()
    sup = neurolang_support(reg_tr, con_tr, sorted(train))
    log["neurolang_seconds"] = round(time.time() - t1, 1)
    log["neurolang_rows"] = int(len(sup))
    # closed form E[k]/n
    n = con_tr.groupby("concept").analysis.nunique()
    k = con_tr.merge(reg_tr, on="analysis").groupby(
        ["concept", "region"]).p.sum()
    cf = (k / n.reindex(k.index.get_level_values(0)).to_numpy()).rename(
        "closed").reset_index()
    chk = sup.merge(cf, on=["concept", "region"], how="outer").fillna(0)
    log["max_abs_diff_neurolang_closed_form"] = float(
        (chk.support - chk.closed).abs().max())
    log["n_pairs_compared"] = int(len(chk))
    sup.to_parquet(a.out / "supports_neurolang.parquet", index=False)

    # term-free baseline, drift
    tr_with = sorted(set(con_tr.analysis))
    rr = reg_tr[reg_tr.analysis.isin(set(tr_with))].groupby("region").p.sum() \
        / len(tr_with)
    held_set = set(analyses[held_an])
    con_h = con[con.analysis.isin(held_set)]
    h_with = sorted(set(con_h.analysis))
    log["mean_outcome_train"] = float(
        reg_tr[reg_tr.analysis.isin(set(tr_with))].p.sum()
        / (len(tr_with) * len(regions)))
    reg_h = reg[reg.analysis.isin(set(h_with))]
    log["mean_outcome_heldout"] = float(reg_h.p.sum()
                                        / (len(h_with) * len(regions)))

    # held-out predictions, compact arrays
    ridx = {r: j for j, r in enumerate(regions)}
    hidx = {x: i for i, x in enumerate(h_with)}
    Q = np.zeros((len(h_with), len(regions)), np.float32)
    Q[reg_h.analysis.map(hidx).to_numpy(), reg_h.region.map(ridx).to_numpy()] \
        = reg_h.p.to_numpy()
    concepts = sorted(kept)
    cidx = {c: i for i, c in enumerate(concepts)}
    S = np.zeros((len(concepts), len(regions)), np.float32)
    S[sup.concept.map(cidx).to_numpy(), sup.region.map(ridx).to_numpy()] = \
        sup.support.to_numpy()
    Kany = np.zeros_like(S)
    anyk = con_tr.merge(reg_tr[reg_tr.p > 0], on="analysis")[
        ["concept", "region"]].drop_duplicates()
    Kany[anyk.concept.map(cidx).to_numpy(), anyk.region.map(ridx).to_numpy()] = 1
    RR = rr.reindex(regions).fillna(0).to_numpy(np.float32)

    pa = con_h.analysis.map(hidx).to_numpy()
    pc = con_h.concept.map(cidx).to_numpy()
    study_code = pd.factorize(an_study.loc[np.array(h_with)].to_numpy())[0]
    cl = np.repeat(study_code[pa], len(regions))
    y = Q[pa].ravel()
    cols = {"support": S[pc].ravel(), "yes_no": Kany[pc].ravel(),
            "region_rate": np.tile(RR, len(pa))}
    log["n_predictions"] = int(len(y))
    log["n_analysis_concept_pairs"] = int(len(pa))

    rng = np.random.default_rng(a.seed)
    res = {"log": log}
    for c, p in cols.items():
        res[c] = {}
        for name, msk in (("all", None), ("support_gt0", cols["support"] > 0)):
            pp, yy, cc = (p, y, cl) if msk is None else (p[msk], y[msk], cl[msk])
            point, ci = m.cluster_ci(pp.astype(float), yy.astype(float), cc,
                                     a.boot, rng)
            res[c][name] = {"n": int(len(pp)), "positives": float(yy.sum()),
                            **point, "ci": ci}
    res["paired_support_minus_region_rate"] = m.paired_ci(
        cols["support"].astype(float), cols["region_rate"].astype(float),
        y.astype(float), cl, a.boot, np.random.default_rng(a.seed + 1))
    sp = cols["support"]
    msk = sp > 0
    b = m.bins(sp[msk].astype(float), "paper")
    res["reliability_gt0"] = [
        {"bin": int(i), "n": int((b == i).sum()),
         "pred": float(sp[msk][b == i].mean()),
         "obs": float(y[msk][b == i].mean())} for i in np.unique(b)]
    # log-binned reliability for the figure (support and term-free baseline)
    edges = np.concatenate([[0], np.logspace(-3, 0, 13)])
    res["reliability_log"] = {}
    for c in ("support", "region_rate"):
        p = cols[c].astype(float)
        bi = np.digitize(p, edges[1:-1], right=True)
        res["reliability_log"][c] = [
            {"n": int((bi == i).sum()), "pred": float(p[bi == i].mean()),
             "obs": float(y[bi == i].mean())}
            for i in np.unique(bi) if (bi == i).sum() > 0]
    json.dump(res, open(a.out / "n1_scores.json", "w"), indent=2)
    print(json.dumps(res["log"], indent=1))


if __name__ == "__main__":
    main()
