"""Summarise the real uncertain tables of ../probquery/data as histograms.

    ../../../.venv/bin/python build_degrees.py     # writes degrees.json

``gen_data.py`` draws the synthetic tables from these histograms only, so it
runs without the (git-ignored) real data.  The file is committed.
"""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "probquery" / "data"


def read(name):
    return pd.read_parquet(DATA / f"{name}.parquet")


def counts(series):
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def main():
    te, sc = read("test_evidence"), read("snp_causal")
    dt, rel, org = read("drug_target"), read("dataset_reliable"), read("dataset_organ")
    out = {
        "test_evidence": {
            "rows": len(te),
            "rows_per_gene": counts(te.groupby("gene").size()),
            "dataset_disease": {
                f"{d}|{s}": int(v)
                for (d, s), v in te.groupby(["dataset", "disease"]).size().items()
            },
            "prob": counts(te.prob),
        },
        "snp_causal": {
            "rows": len(sc),
            "rows_per_gene": counts(sc.groupby("gene").size()),
            "disease": counts(sc.disease),
            "prob": counts(sc.prob),
            "snp_reuse": 1 - sc.snp.nunique() / len(sc),
        },
        "drug_target": {
            "rows": len(dt),
            "targets_per_drug": counts(dt.groupby("drug").size()),
            "drugs_per_target": counts(dt.groupby("gene").size()),
            "drugs_per_gene_of_evidence": len(dt.drug.unique()) / te.gene.nunique(),
        },
        "dataset_reliable": {r.dataset: float(r.prob) for r in rel.itertuples()},
        "dataset_organ": {r.dataset: r.organ for r in org.itertuples()},
    }
    json.dump(out, open(HERE / "degrees.json", "w"), indent=1, sort_keys=True)
    print({k: (v["rows"] if "rows" in v else len(v)) for k, v in out.items()})


if __name__ == "__main__":
    main()
