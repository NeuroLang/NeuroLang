"""Altered databases for the labels of the checker experiment: a faithful program must equal the enumerated gold on
the stored database and on every altered one.

    python h2/altered.py OUT [N]     # OUT/db00 (the stored tables) and OUT/db01 .. OUT/dbNN

Seed = the number of the database. Every probability is drawn anew, from U(0.05, 0.95) if the
seed is odd and from 0.1, 0.3, 0.6 and 0.9 if it is even; the organs of the datasets
are redrawn (brain 50%, blood 30%, liver 20%); a quarter of the uncertain rows and a fifth of the drug-gene pairs are deleted; rows are added at the genes,
drugs and headings that the questions name; 30% of the approvals are deleted. A tenth of the edges of the MeSH hierarchy
are deleted and headings without children are moved under the headings that the questions name and under their children;
the table (SQL, ProvSQL) and the ontology file (NeuroLang) hold the same edges.
"""
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
from gold_hard import HardDB  # noqa: E402

DATA = H.parent / "data"
SMALL = ("test_evidence", "dataset_reliable", "dataset_organ", "drug_target", "drug_approved", "indication_success",
         "snp_causal", "mesh_parent")


def pools(questions, db):
    """The genes, drugs, headings and (drug, heading) pairs that the questions name."""
    genes, drugs, heads, pairs = set(), set(), set(), set()
    for q in questions:
        p = q["params"]
        vals = {k: v for k, v in p.items() if isinstance(v, str)}
        g = {v for v in vals.values() if any(k[0] == v for k in db.E_by) or any(k[0] == v for k in db.C_by)}
        x = {v for v in vals.values() if v in db.T or v in db.I_by}
        m = {v for v in vals.values() if v in db.children or v in db.drugs_of}
        genes |= g
        drugs |= x
        heads |= m
        pairs |= {(a, b) for a in x for b in m}
        for a in x:
            genes |= set(db.T.get(a, []))
        for h in m:
            drugs |= set(db.drugs_of.get(h, []))
    return sorted(genes), sorted(drugs), sorted(heads), sorted(pairs)


def ontology(edges, headings, path):
    """The edges as rdfs:subClassOf, in the form of ``build_mesh.py``."""
    iri = lambda s: f"<http://probquery.example/mesh/{quote(s, safe=',')}>"
    with open(path, "w") as f:
        f.write("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
        f.writelines(f"{iri(h)} rdfs:label {json.dumps(h)} .\n" for h in headings)
        f.writelines(f"{iri(c)} rdfs:subClassOf {iri(p)} .\n" for c, p in edges)


def alter(seed, questions, out):
    rng = np.random.default_rng(seed)
    db = HardDB()
    t = {n: pd.read_parquet(DATA / f"{n}.parquet") for n in SMALL}
    genes, drugs, heads, pairs = pools(questions, db)
    keep = lambda f, p: f[rng.random(len(f)) < p]
    mesh = t["mesh_parent"]
    headings = sorted(set(mesh.child) | set(mesh.parent))
    leaves = sorted(set(mesh.child) - set(mesh.parent) - set(heads))
    under = [(leaves[rng.integers(len(leaves))], p) for h in heads for p in [h, h, *db.children.get(h, [])[:2]]
             if p not in leaves]
    t["mesh_parent"] = pd.concat([keep(mesh, .9), pd.DataFrame(under, columns=mesh.columns)]).drop_duplicates(
        ignore_index=True)
    db.children.clear()
    for c, p in t["mesh_parent"].itertuples(index=False):
        db.children[p].append(c)
    db._sub.clear()
    # Equal probabilities, as in the stored tables, catch a program that merges rows of equal value.
    prob = lambda n: (np.round(rng.uniform(0.05, 0.95, n), 4) if seed % 2 else rng.choice([.1, .3, .6, .9], n))

    def merge(old, new, keys):
        f = pd.concat([old, pd.DataFrame(new, columns=old.columns)]).drop_duplicates(keys, ignore_index=True)
        f["prob"] = prob(len(f))
        return f

    e = t["test_evidence"]
    ds, dis = sorted(e.dataset.unique()), sorted(e.disease.unique())
    new = [(ds[rng.integers(len(ds))], g, d, 0.0) for g in genes for d in dis for _ in range(rng.integers(0, 5))]
    t["test_evidence"] = merge(keep(e, .75), new, ["dataset", "gene", "disease"])
    t["dataset_reliable"] = t["dataset_reliable"].assign(prob=prob(len(t["dataset_reliable"])))
    o = t["dataset_organ"]
    t["dataset_organ"] = o.assign(organ=rng.choice(["brain", "blood", "liver"], len(o), p=[.5, .3, .2]))
    d = t["drug_target"]
    new = [(x, genes[rng.integers(len(genes))]) for x in drugs for _ in range(rng.integers(0, 4))]
    t["drug_target"] = pd.concat([keep(d, .8), pd.DataFrame(new, columns=d.columns)]).drop_duplicates(ignore_index=True)
    t["drug_approved"] = keep(t["drug_approved"], .7)
    i = t["indication_success"]
    every = sorted(i.mesh_heading.unique())
    new = [(x, every[rng.integers(len(every))], 0.0) for x in drugs for _ in range(rng.integers(0, 3))]
    new += [(x, s[rng.integers(len(s))], 0.0) for x, h in pairs for s in [db.subtree(h)] for _ in range(rng.integers(0, 5))]
    t["indication_success"] = merge(keep(i, .75), new, ["drug", "mesh_heading"])
    s = t["snp_causal"]
    snps = sorted(s.snp.unique())
    new = [(snps[rng.integers(len(snps))], g, d, 0.0) for g in genes for d in ("AD", "PD") for _ in range(rng.integers(0, 3))]
    t["snp_causal"] = merge(keep(s, .75), new, ["snp", "gene", "disease"])
    out.mkdir(parents=True, exist_ok=True)
    for n, f in t.items():
        f.to_parquet(out / f"{n}.parquet", index=False)
    ontology(t["mesh_parent"].itertuples(index=False), headings, out / "mesh_ontology.ttl")


def thin(out, first=41, n=20):
    """db41 to db60: db01 to db20 with at most two evidence rows for each gene and disease, on which the general solver
    of NeuroLang answers the "at least two of four genes" programs in seconds."""
    for i in range(int(n)):
        src, dst = Path(out) / f"db{i + 1:02d}", Path(out) / f"db{int(first) + i:02d}"
        shutil.copytree(src, dst, dirs_exist_ok=True)
        e = pd.read_parquet(src / "test_evidence.parquet").sample(frac=1, random_state=i)
        e.groupby(["gene", "disease"]).head(2).to_parquet(dst / "test_evidence.parquet", index=False)


def sparse(out, first=61, n=20, share=.3):
    """db61 to db80: db01 to db20 with 30% of the uncertain rows, except the reliabilities. Many questions then have no
    row for one of their parts, on which a sum is NULL and a token is missing."""
    for i in range(int(n)):
        src, dst = Path(out) / f"db{i + 1:02d}", Path(out) / f"db{int(first) + i:02d}"
        shutil.copytree(src, dst, dirs_exist_ok=True)
        for t in ("test_evidence", "indication_success", "snp_causal"):
            pd.read_parquet(src / f"{t}.parquet").sample(frac=share, random_state=i).to_parquet(dst / f"{t}.parquet", index=False)


def main(out, n=40):
    out = Path(out)
    questions = [q for f in ("questions", "questions_fresh", "questions_hard") for q in
                 json.load(open(H.parent / f"{f}.json")) if q["split"] == "scored" and q["level"] != "P1"]
    (out / "db00").mkdir(parents=True, exist_ok=True)
    for name in SMALL:
        shutil.copy(DATA / f"{name}.parquet", out / "db00")
    shutil.copy(DATA / "mesh_ontology.ttl", out / "db00")
    for seed in range(1, int(n) + 1):
        alter(seed, questions, out / f"db{seed:02d}")


if __name__ == "__main__":
    {"thin": thin, "sparse": sparse}.get(sys.argv[1], lambda *a: main(*sys.argv[1:]))(*sys.argv[2:])
