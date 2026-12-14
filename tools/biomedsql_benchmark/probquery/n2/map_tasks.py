"""N8: candidate map from the release's free-text task names (``TaskExtractor...TaskName``) to
Cognitive Atlas task classes, by SPECTER2 similarity (the model of the NeuroStore abstract
embeddings of the engine). Writes task_candidates.parquet: one row per distinct task name with its
nearest class, similarity, and runner-up. A map is registered only after hand review of a
threshold; nothing here is used by an arm.

    python map_tasks.py --data DATA --tables n2_tables --specter DIR --out task_candidates.parquet
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rdflib
import torch
from rdflib import OWL, RDFS
from transformers import AutoModel, AutoTokenizer

COL = "TaskExtractor.BehavioralTasks[0].TaskName"


def embed(texts, tok, model, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64,
                    return_tensors="pt")
            out.append(model(**b).last_hidden_state[:, 0])          # CLS, as SPECTER2
    e = torch.cat(out).numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def task_classes(path):
    g = rdflib.Graph()
    g.parse(path)
    frag = lambda u: str(u).rsplit("#", 1)[-1]
    rows = {}
    for s, o in g.subject_objects(RDFS.label):
        if not isinstance(s, rdflib.URIRef):
            continue
        for b in g.objects(s, RDFS.subClassOf):
            if isinstance(b, rdflib.BNode) and str(g.value(b, OWL.onProperty) or "").endswith("has_contrast"):
                rows.setdefault(frag(s), []).append(str(o))
    return {k: sorted(v) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--specter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ann = pd.read_parquet(a.data / "2026-11/annotations.parquet", columns=["id", "study_id", COL]).dropna()
    ann["name"] = ann[COL].str.strip()
    ans = pd.read_parquet(a.tables / "analysis_study.parquet")
    ann["train_analysis"] = ann.id.isin(set(ans.analysis))
    print("annotation ids that are training analyses:", int(ann.train_analysis.sum()), "of", len(ann))
    names = ann.groupby("name").agg(rows=("id", "size"), train=("train_analysis", "sum")).reset_index()
    tc = task_classes(a.data / "cogat.v2.owl")
    labels = [(c, l) for c, ls in tc.items() for l in ls]
    tok = AutoTokenizer.from_pretrained(a.specter)
    model = AutoModel.from_pretrained(a.specter).eval()
    E = embed(names.name.tolist(), tok, model)
    L = embed([l for _, l in labels], tok, model)
    S = E @ L.T
    best = S.argmax(1)
    S2 = S.copy()
    S2[np.arange(len(S)), best] = -1
    second = S2.argmax(1)
    names["class"] = [labels[i][0] for i in best]
    names["label"] = [labels[i][1] for i in best]
    names["sim"] = S[np.arange(len(S)), best]
    names["label2"] = [labels[i][1] for i in second]
    names["sim2"] = S[np.arange(len(S)), second]
    names["exact"] = [re.sub(r"\s+", " ", n.lower()) == l.lower() for n, l in zip(names.name, names.label)]
    names.sort_values("train", ascending=False).to_parquet(a.out, index=False)
    print(len(names), "distinct names;", int(names.exact.sum()), "exact;",
          "train analyses covered at sim>=0.95:", int(names[names.sim >= .95].train.sum()),
          " >=0.9:", int(names[names.sim >= .9].train.sum()))
    print(names.sort_values("train", ascending=False).head(40)[["name", "train", "label", "sim"]].to_string())


if __name__ == "__main__":
    main()
