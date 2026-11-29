"""Synthetic tuple-independent tables with the schema of ../probquery.

    python gen_data.py OUT_DIR            # the nine sizes and the micro instances

Writes ``OUT_DIR/n<N>/<table>.csv`` (``N`` = rows of ``test_evidence``) and
``OUT_DIR/micro<seed>/<table>.csv``.  Everything is drawn from the histograms
of ``degrees.json`` (the real tables), with fixed seeds:

* ``test_evidence(dataset, gene, disease, prob)``: ``N`` rows; the rows per
  gene, the (dataset, disease) pairs and the three probability bins follow the
  real table.  A gene has each (dataset, disease) at most once.
* ``snp_causal(snp, gene, disease, prob)``: ``round(N * 23671/5979)`` rows;
  rows per gene, diseases and bins as the real table; the genes are drawn from
  those of ``test_evidence``; a snp is shared by several genes as often as in
  the real table.
* ``snp_flag(snp, prob)``, ``gene_marker(gene, prob)``: one row per snp / per
  gene of ``snp_causal``, ``prob`` 0.5 (the two unary tables of the #P-hard
  query U1).
* ``dataset_reliable(dataset, prob)``, ``dataset_organ(dataset, organ)``: the
  real 28 rows, whatever ``N``.
* ``drug_target(drug, gene)``: ``round(0.346 G)`` drugs (``G`` genes of
  ``test_evidence``), the targets per drug as in the real table, the target
  genes drawn with the real popularity (resampled drugs-per-target
  histogram), among the genes of ``test_evidence``.  (In the real data only 4%
  of the target genes have an evidence row, so a join would be nearly empty.)

Scaling of the probabilities: the real bins are multiplied by
``min(1, 10 / rows)`` in ``test_evidence`` and in ``snp_causal``, so that the
expected number of true rows of a table stays about 3 at every size and the
answers stay inside (0, 1) instead of saturating at 1.  The micro instances
(brute-force check) keep the real bins.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEG = json.load(open(HERE / "degrees.json"))
SIZES = [100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000]
MICRO_SEEDS = list(range(1, 13))
TABLES = [
    "test_evidence", "dataset_reliable", "snp_causal", "snp_flag",
    "gene_marker", "drug_target", "dataset_organ",
]


def choice(rng, hist, size):
    keys = list(hist)
    p = np.array([hist[k] for k in keys], float)
    return rng.choice(len(keys), size=size, p=p / p.sum()), keys


def draw_counts(rng, hist, total):
    """Draw degrees from a histogram until their sum reaches total; trim."""
    out = []
    while sum(out) < total:
        idx, keys = choice(rng, hist, 256)
        out.extend(int(keys[i]) for i in idx)
    cum = np.cumsum(out)
    out = out[: int(np.searchsorted(cum, total)) + 1]
    out[-1] -= sum(out) - total
    return [k for k in out if k > 0]


def generate(n_e, seed, datasets=None, diseases=None, scale=True, n_c=None):
    rng = np.random.default_rng(seed)
    te, sc, dt = DEG["test_evidence"], DEG["snp_causal"], DEG["drug_target"]
    pairs = {
        k: v for k, v in te["dataset_disease"].items()
        if (datasets is None or k.split("|")[0] in datasets)
        and (diseases is None or k.split("|")[1] in diseases)
    }
    pair_p = np.array(list(pairs.values()), float)
    pair_p /= pair_p.sum()
    pair_keys = list(pairs)
    bins = [float(b) for b in te["prob"]]
    bin_p = np.array(list(te["prob"].values()), float)
    bin_p /= bin_p.sum()
    # test_evidence
    rows = []
    for g, k in enumerate(draw_counts(rng, te["rows_per_gene"], n_e)):
        k = min(k, len(pair_keys))
        for i in rng.choice(len(pair_keys), size=k, replace=False, p=pair_p):
            d, s = pair_keys[i].split("|")
            rows.append((d, f"g{g}", s, float(rng.choice(bins, p=bin_p))))
    evidence = pd.DataFrame(rows, columns=["dataset", "gene", "disease", "prob"])
    genes = sorted(evidence.gene.unique(), key=lambda x: int(x[1:]))
    if scale:
        evidence["prob"] *= min(1.0, 10 / len(evidence))
    # snp_causal
    n_c = n_c or round(n_e * sc["rows"] / te["rows"])
    sdis = [d for d in sc["disease"] if diseases is None or d in diseases]
    sdis_p = np.array([sc["disease"][d] for d in sdis], float)
    sdis_p /= sdis_p.sum()
    sbins = [float(b) for b in sc["prob"]]
    sbin_p = np.array(list(sc["prob"].values()), float)
    sbin_p /= sbin_p.sum()
    rows, seen_snp = [], 0
    for k in draw_counts(rng, sc["rows_per_gene"], n_c):
        g = genes[rng.integers(len(genes))]
        ds = rng.choice(sdis, size=k, p=sdis_p)
        for s in ds:
            if seen_snp and rng.random() < sc["snp_reuse"]:
                snp = f"s{rng.integers(seen_snp)}"
            else:
                snp, seen_snp = f"s{seen_snp}", seen_snp + 1
            rows.append((snp, g, s, float(rng.choice(sbins, p=sbin_p))))
    snp = pd.DataFrame(rows, columns=["snp", "gene", "disease", "prob"])
    snp = snp.drop_duplicates(["snp", "gene", "disease"])
    if scale:
        snp["prob"] *= min(1.0, 10 / len(snp))
    flag = pd.DataFrame({"snp": sorted(snp.snp.unique()), "prob": 0.5})
    marker = pd.DataFrame({"gene": sorted(snp.gene.unique()), "prob": 0.5})
    # drug_target
    n_drugs = max(2, round(dt["drugs_per_gene_of_evidence"] * len(genes)))
    pop = rng.choice(
        [int(k) for k in dt["drugs_per_target"]], size=len(genes),
        p=np.array(list(dt["drugs_per_target"].values()), float)
        / sum(dt["drugs_per_target"].values()),
    ).astype(float)
    pop /= pop.sum()
    rows = []
    idx, keys = choice(rng, dt["targets_per_drug"], n_drugs)
    for x, i in enumerate(idx):
        k = min(int(keys[i]), len(genes))
        for g in rng.choice(len(genes), size=k, replace=False, p=pop):
            rows.append((f"x{x}", genes[g]))
    target = pd.DataFrame(rows, columns=["drug", "gene"])
    rel = pd.DataFrame(DEG["dataset_reliable"].items(), columns=["dataset", "prob"])
    org = pd.DataFrame(DEG["dataset_organ"].items(), columns=["dataset", "organ"])
    if datasets is not None:
        rel = rel[rel.dataset.isin(datasets)]
        org = org[org.dataset.isin(datasets)]
    return {
        "test_evidence": evidence, "dataset_reliable": rel, "snp_causal": snp,
        "snp_flag": flag, "gene_marker": marker, "drug_target": target,
        "dataset_organ": org,
    }


def micro_datasets():
    organ = DEG["dataset_organ"]
    used = {k.split("|")[0] for k in DEG["test_evidence"]["dataset_disease"]}
    by = {}
    for d in sorted(used):
        by.setdefault(organ[d], []).append(d)
    return by["brain"][:2] + by["blood"][:1] + [by["liver"][0]]


def write(tables, path):
    path.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(path / f"{name}.csv", index=False)


def main(out):
    out = Path(out)
    for i, n in enumerate(SIZES):
        tables = generate(n, seed=1000 + i)
        write(tables, out / f"n{n}")
        print(n, {k: len(v) for k, v in tables.items()}, flush=True)
    for s in MICRO_SEEDS:
        tables = generate(
            8, seed=s, datasets=micro_datasets(), diseases=["AD", "PD"],
            scale=False, n_c=6,
        )
        write(tables, out / f"micro{s}")
        print("micro", s, {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main(sys.argv[1])
