"""Databases db81 to db100, made after the readings, because the checkers named errors in programs labelled right.

    python h2/tangled.py DBS     # DBS holds db01 to db20 of altered.py

For every question on the MeSH hierarchy, one new heading lies under each two of its headings, and a chain of five new
headings hangs under each of them. The drug has an indication at the shared heading and at the end of each chain.
"""
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from altered import ontology
from select_right import questions

out = Path(sys.argv[1])
asked = [(q["params"]["x"], [v for k, v in q["params"].items() if k != "x" and isinstance(v, str)])
         for t in ("H6", "H7", "H8", "H14") for q in questions()[t].values()]
for n in range(1, 21):
    src, dst = out / f"db{n:02d}", out / f"db{80 + n}"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    rng = np.random.default_rng(1000 + n)
    mesh, ind = (pd.read_parquet(src / f"{t}.parquet") for t in ("mesh_parent", "indication_success"))
    edges, rows = [], {}
    for x, heads in asked:
        for a, b in itertools.combinations(heads, 2):
            edges += [(f"{a} with {b}", a), (f"{a} with {b}", b)]
            rows[x, f"{a} with {b}"] = 0
        for h in heads:
            chain = [h] + [f"{h}, type {k}" for k in range(1, 6)]
            edges += [(c, p) for p, c in zip(chain, chain[1:])]
            rows[x, chain[-1]] = 0
    mesh = pd.concat([mesh, pd.DataFrame(edges, columns=mesh.columns)]).drop_duplicates(ignore_index=True)
    new = pd.DataFrame([(x, h, round(rng.uniform(.05, .95), 4)) for x, h in rows], columns=ind.columns)
    mesh.to_parquet(dst / "mesh_parent.parquet", index=False)
    pd.concat([ind, new], ignore_index=True).to_parquet(dst / "indication_success.parquet", index=False)
    ontology(mesh.itertuples(index=False), sorted(set(mesh.child) | set(mesh.parent)), dst / "mesh_ontology.ttl")
