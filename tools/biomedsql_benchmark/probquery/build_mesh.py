"""MeSH hierarchy tables of PROTOCOL.md, Amendment 16.

    uv run --no-sync python build_mesh.py [path/to/desc2024.xml]

Reads the MeSH 2024 descriptor records (NLM), maps the ``mesh_id`` D-numbers of
``drug_indication`` to descriptors (never by heading string), and writes

* ``data/mesh_parent.parquet``   (child, parent): the descriptors' tree numbers
  with the last segment removed; a descriptor with several tree numbers has
  several parents (polyhierarchy);
* ``data/mesh_ancestor.parquet`` (descendant, ancestor): the reflexive transitive closure,
  computed in Python with networkx, independently of every engine;
* ``data/mesh_ontology.ttl``: the same edges as ``rdfs:subClassOf`` between
  class IRIs, each with its heading as ``rdfs:label``, for NeuroLang's
  ``load_ontology(..., individuals=True)``.

Both tables are keyed by the heading, as ``indication_success.mesh_heading`` is
(1309 D-numbers, 1309 headings: one to one, asserted). The Diseases tree (C) and
F03 (Mental Disorders) are kept, restricted to the ancestors of the headings of
``indication_success``.
"""

import hashlib
import json
import sys
from urllib.parse import quote
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import pandas as pd

from build_tables import DATA, DB

URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/2024/xmlmesh/desc2024.xml"
SHA256 = "7095bd204d08f7de282447e53d7367644ee531c2de9236d61c5b068527bf5f6b"
DOWNLOADED = "2026-12-04"
TREES = ("C", "F03")
NS = "http://probquery.example/mesh/"


def read_descriptors(path):
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert got == SHA256, f"{path}: sha256 {got}"
    desc = {}
    for _, e in ET.iterparse(path):
        if e.tag == "DescriptorRecord":
            desc[e.findtext("DescriptorUI")] = (
                e.findtext("DescriptorName/String"),
                [t.text for t in e.findall("TreeNumberList/TreeNumber")],
            )
            e.clear()
    return desc


def in_trees(tn):
    return tn[0] == "C" or tn.startswith("F03")


def benchmark_ids():
    di = pd.read_parquet(
        DB / "DrugTargets_IndicationsAndTherapeuticUses.parquet",
        columns=["mesh_id", "mesh_heading"],
    )
    di = di[di.mesh_heading.fillna("") != ""]
    assert (di.groupby("mesh_heading").mesh_id.nunique() == 1).all()
    assert (di.groupby("mesh_id").mesh_heading.nunique() == 1).all()
    return di


def build(path, write=True):
    desc = read_descriptors(path)
    di = benchmark_ids()
    ids = di.drop_duplicates("mesh_id").set_index("mesh_id").mesh_heading
    unmapped = ids[~ids.index.isin(desc)]
    rows_unmapped = int(di.mesh_id.isin(unmapped.index).sum())
    owner = {t: u for u, (_, tns) in desc.items() for t in tns}
    g = nx.DiGraph()
    depth = {}
    for u, (_, tns) in desc.items():
        for t in tns:
            if in_trees(t) and "." in t:
                e = (u, owner[t.rsplit(".", 1)[0]])
                g.add_edge(*e)
                depth[e] = max(depth.get(e, 0), t.count("."))
    # MeSH 2024 has a cycle (Ocular Motility Disorders <-> Strabismus, the
    # first under the second in C11 and the second under the first in C10):
    # drop, from each cycle, the edge of the deepest tree number
    dropped = []
    while True:
        try:
            cyc = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        e = max(cyc, key=lambda e: (depth[e], e))
        g.remove_edge(*e)
        dropped.append((desc[e[0]][0], desc[e[1]][0]))
    g.add_nodes_from(
        u for u, (_, tns) in desc.items() if any(in_trees(t) for t in tns)
    )
    assert nx.is_directed_acyclic_graph(g)
    start = [i for i in ids.index if i in g]
    keep = set(start)
    for i in start:
        keep |= nx.descendants(g, i)
    sub = g.subgraph(keep).copy()
    name = {u: desc[u][0] for u in sub}
    assert len(set(name.values())) == len(name)
    parent = pd.DataFrame(
        sorted((name[c], name[p]) for c, p in sub.edges),
        columns=["child", "parent"],
    )
    ancestor = pd.DataFrame(
        sorted(
            (name[u], name[a])
            for u in sub
            for a in nx.descendants(sub, u) | {u}
        ),
        columns=["descendant", "ancestor"],
    )
    stats = {
        "mesh_version": 2024, "url": URL, "sha256": SHA256,
        "downloaded": DOWNLOADED,
        "benchmark_mesh_ids": len(ids),
        "unmapped_ids": {k: v for k, v in unmapped.items()},
        "rows_of_unmapped_ids": rows_unmapped,
        "benchmark_rows": len(di),
        "outside_trees": sorted(
            ids[i] for i in ids.index
            if i in desc and i not in g
        ),
        "cycle_edges_dropped": dropped,
        "descriptors": len(sub), "edges": len(sub.edges),
        "multi_parent": sum(1 for u in sub if sub.out_degree(u) > 1),
        "ancestor_rows": len(ancestor),
    }
    if write:
        parent.to_parquet(DATA / "mesh_parent.parquet", index=False)
        ancestor.to_parquet(DATA / "mesh_ancestor.parquet", index=False)
        iri = lambda s: f"<{NS}{quote(s, safe=',')}>"
        with open(DATA / "mesh_ontology.ttl", "w") as f:
            f.write("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
            for name in sorted(set(parent.child) | set(parent.parent)):
                f.write(f"{iri(name)} rdfs:label {json.dumps(name)} .\n")
            for c, p in parent.itertuples(index=False):
                f.write(f"{iri(c)} rdfs:subClassOf {iri(p)} .\n")
    return parent, ancestor, stats


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/mesh2024/desc2024.xml"
    _, _, s = build(p)
    print(json.dumps(s, indent=1))
