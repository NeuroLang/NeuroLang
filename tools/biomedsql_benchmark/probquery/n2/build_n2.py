"""N2 tables (PROTOCOL.md, N2 amendment): the N1 data of App. N1, as relations for every arm.

    python build_n2.py --data DATA --mesh study_mesh_raw.parquet --desc desc2024.xml --out n2_tables

The training split, the 6 mm kernel tuples (Schaefer 400 + Tian S2), the 113
concepts and the analysis/study ids come from the N1 code itself, vendored in
``n1/`` (``n1_amend3.py``, ``n1_neurostore.py``; sha256 in ``n1/SHA256``); only
``main()``'s preparation is repeated here, because ``main`` is one function.
Its counts must equal App. N1's (71,933 training analyses, 113 concepts,
1,355,757 training tuples); ``check_n2.py`` asserts them.

Relations (parquet in --out; names are the ones the prompts show):
  region_in(analysis, region, prob)        tuple-independent, training analyses
  concept_of(analysis, concept)            deterministic, concept = Cognitive Atlas class id
  analysis_study(analysis, study)
  region_network(region, network)          Schaefer 17 names (ContA, ...), Tian = subcortex
  region_label(region, name)               many to one: parcels -> named sets (REGION_SETS)
  concept_label(concept, name)             every Cognitive Atlas class
  concept_isa(child, parent)               every subClassOf edge between named classes (complete)
  concept_partof(child, parent)            part_of existential restrictions between named classes
  selected_analysis(analysis)              uniform choice over the training analyses
  study_mesh(study, descriptor), mesh_parent(child, parent), mesh_label(descriptor, name)
and, never shown to an arm: heldout_region_in, heldout_concept_of, heldout_analysis_study.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
import pandas as pd
import rdflib
from rdflib import OWL, RDFS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "n1"))
import n1_amend3 as a3  # noqa: E402
import n1_neurostore as m  # noqa: E402

TREES = ("C", "F03")

# Schaefer 17 area token -> named set (hemisphere is prepended); parcels whose
# area is not listed (ParMed, TempPar_k, ...) get no name and stay reachable by network.
AREA = {
    "Ins": "insula", "IPS": "intraparietal sulcus",
    "SPL": "superior parietal lobule", "IPL": "inferior parietal lobule",
    "PFCl": "lateral prefrontal cortex", "PFCld": "lateral prefrontal cortex",
    "PFClv": "lateral prefrontal cortex", "PFCv": "lateral prefrontal cortex",
    "PFCm": "medial prefrontal cortex", "PFCmp": "medial prefrontal cortex",
    "FrMed": "medial prefrontal cortex", "PFCd": "dorsal prefrontal cortex",
    "OFC": "orbitofrontal cortex", "FEF": "frontal eye field",
    "Temp": "lateral temporal cortex", "AntTemp": "lateral temporal cortex",
    "TempPole": "temporal pole", "Aud": "auditory cortex",
    "PHC": "parahippocampal cortex", "Rsp": "retrosplenial cortex",
    "pCun": "precuneus and posterior cingulate cortex",
    "pCunPCC": "precuneus and posterior cingulate cortex",
    "Cingp": "precuneus and posterior cingulate cortex",
    "Cingm": "mid-cingulate cortex",
    "FrOper": "frontal operculum", "ParOper": "parietal operculum",
    "ExStr": "visual cortex", "Striate": "visual cortex",
    "ExStrInf": "visual cortex", "ExStrSup": "visual cortex",
    "StriCal": "visual cortex",
    "Cent": "somatomotor cortex", "S2": "somatomotor cortex",
    "PostC": "postcentral cortex", "PrC": "precentral cortex",
    "PrCv": "precentral cortex",
    "ParOcc": "parieto-occipital cortex", "TempOcc": "temporo-occipital cortex",
}
# Tian S2 label prefix -> named structure (label ends -lh / -rh)
TIAN = {"aHIP": "hippocampus", "pHIP": "hippocampus", "lAMY": "amygdala",
        "mAMY": "amygdala", "THA": "thalamus", "NAc": "nucleus accumbens",
        "pGP": "globus pallidus", "aGP": "globus pallidus",
        "aPUT": "putamen", "pPUT": "putamen", "aCAU": "caudate",
        "pCAU": "caudate"}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def regions_tables(data):
    """region_network and region_label from the atlas label files."""
    net, lab = [], []
    sch = pd.read_csv(data / "schaefer_2018/Schaefer2018_400Parcels_17Networks_order.txt",
                      sep="\t", header=None)
    for idx, name in zip(sch[0], sch[1]):
        t = name.split("_")                 # 17Networks, LH, ContA, IPS, 1
        net.append((int(idx), t[2]))
        area = AREA.get(t[3]) if len(t) > 3 else None
        if area:
            lab.append((int(idx), ("left " if t[1] == "LH" else "right ") + area))
    tian = [l.strip() for l in open(data / "tian/Tian_Subcortex_S2_3T_label.txt")
            if l.strip()]
    for i, name in enumerate(tian, 1):
        net.append((1000 + i, "subcortex"))
        pref, hemi = name.split("-")[0], name.rsplit("-", 1)[1]
        lab.append((1000 + i, ("left " if hemi == "lh" else "right ") + TIAN[pref]))
    return (pd.DataFrame(net, columns=["region", "network"]),
            pd.DataFrame(lab, columns=["region", "name"]), tian)


def cogat_tables(path):
    """concept ids and labels (every class), is-a and part_of edges, by rdflib."""
    g = rdflib.Graph()
    g.parse(path)
    frag = lambda u: str(u).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    every = {}
    for s, o in g.subject_objects(RDFS.label):
        if isinstance(s, rdflib.URIRef):
            every.setdefault(frag(s), []).append(str(o))
    label = {k: sorted(v)[0] for k, v in every.items()}   # primary label; 101 classes have two
    isa, part = set(), set()
    for a, b in g.subject_objects(RDFS.subClassOf):
        if not isinstance(a, rdflib.URIRef):
            continue
        if isinstance(b, rdflib.URIRef):
            if frag(a) in label and frag(b) in label:
                isa.add((frag(a), frag(b)))
        elif (b, OWL.onProperty, None) in g and str(
                g.value(b, OWL.onProperty)).endswith("part_of"):
            f = g.value(b, OWL.someValuesFrom)
            if isinstance(f, rdflib.URIRef) and frag(a) in label and frag(f) in label:
                part.add((frag(a), frag(f)))
    return label, every, sorted(isa), sorted(part)


def prepare(data, log):
    """main()'s preparation of n1_amend3.py: training/held-out analyses, tuples, concepts."""
    rel = data / "2026-11"
    years = pd.read_parquet(data / "2026-11-studies.parquet")[["study_id", "year"]].dropna()
    years = years[years.year >= 1990].drop_duplicates("study_id")
    years["year"] = years.year.astype(int)
    vc = years.year.value_counts().sort_index()
    share = vc[::-1].cumsum()[::-1] / vc.sum()
    Y = int(share[share <= a3.HELDOUT_MAX_SHARE].index.min())
    year = years.set_index("study_id").year
    log["cutoff_year"] = Y

    s = Path(data / "cogat.v2.owl").read_text(encoding="utf8")
    cogat = {a3.norm(x) for x in re.findall(
        r"<rdfs:label[^>]*>([^<]+)</rdfs:label>", s) if x.strip()}
    sc = a3.study_concepts(rel / "annotations.parquet", cogat)
    sc = sc[sc.study_id.isin(year.index)]
    sc["held"] = year.loc[sc.study_id].to_numpy() >= Y
    ntr = sc[~sc.held].groupby("concept").study_id.nunique()
    kept = set(ntr[ntr >= a3.MIN_TRAIN_STUDIES].index)
    sc = sc[sc.concept.isin(kept)]
    log["n_concepts"] = len(kept)

    coords = pd.read_parquet(rel / "coordinates.parquet",
                             columns=["id", "study_id", "x", "y", "z", "space"])
    coords = coords.dropna(subset=["x", "y", "z"])
    coords = coords[coords.study_id.isin(set(sc.study_id))]
    an_study = coords.drop_duplicates("id").set_index("id").study_id
    c2 = coords.drop(columns="study_id").rename(columns={"id": "study_id"})
    reg = pd.concat([m.kernel_on_atlas(c2, data / p, off, a3.KERNEL_MM)
                     for p, off in m.ATLASES["schaefer400_tian"]])
    reg = reg.groupby(["study_id", "region"], as_index=False).p.max()
    reg = reg.rename(columns={"study_id": "analysis"})
    analyses = np.array(sorted(set(reg.analysis)))
    st = an_study.loc[analyses].to_numpy()
    held_an = year.loc[st].to_numpy() >= Y
    con = pd.DataFrame({"analysis": analyses, "study_id": st}).merge(
        sc[["study_id", "concept"]], on="study_id")
    return dict(reg=reg, analyses=analyses, study=st, held=held_an, con=con,
                kept=kept, cogat_raw=cogat)


def unmapped_strings(data, Y, year, kept):
    """extracted concept strings that are not Cognitive Atlas labels (training studies)."""
    import pyarrow.parquet as pq
    path = data / "2026-11/annotations.parquet"
    cols = [c for c in pq.read_schema(path).names if c.endswith(".Concepts")]
    a = pd.read_parquet(path, columns=["study_id"] + cols)
    fr = []
    for c in cols:
        v = a[["study_id", c]].dropna()
        fr.append(v.assign(concept=v[c].map(a3.parse_list))[["study_id", "concept"]]
                  .explode("concept"))
    L = pd.concat(fr).dropna()
    L["concept"] = L.concept.map(a3.norm)
    return L


MESH_SHA256 = "7095bd204d08f7de282447e53d7367644ee531c2de9236d61c5b068527bf5f6b"


def read_descriptors(path):
    """as build_mesh.py of Amendment 16 (same file, same sha256)."""
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert got == MESH_SHA256, f"{path}: sha256 {got}"
    desc = {}
    for _, e in ET.iterparse(path):
        if e.tag == "DescriptorRecord":
            desc[e.findtext("DescriptorUI")] = (
                e.findtext("DescriptorName/String"),
                [t.text for t in e.findall("TreeNumberList/TreeNumber")])
            e.clear()
    return desc


def in_trees(tn):
    return tn[0] == "C" or tn.startswith("F03")


def mesh_tables(desc_path, raw, studies, log):
    """study_mesh, mesh_parent, mesh_label by descriptor UI (Diseases C and F03 trees),
    as build_mesh.py of Amendment 16: polyhierarchy from tree numbers, one cycle edge dropped."""
    desc = read_descriptors(desc_path)
    owner = {t: u for u, (_, tns) in desc.items() for t in tns}
    g, depth = nx.DiGraph(), {}
    for u, (_, tns) in desc.items():
        for t in tns:
            if in_trees(t) and "." in t:
                e = (u, owner[t.rsplit(".", 1)[0]])
                g.add_edge(*e)
                depth[e] = max(depth.get(e, 0), t.count("."))
    dropped = []
    while True:
        try:
            cyc = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        e = max(cyc, key=lambda e: (depth[e], e))
        g.remove_edge(*e)
        dropped.append((desc[e[0]][0], desc[e[1]][0]))
    g.add_nodes_from(u for u, (_, tns) in desc.items() if any(in_trees(t) for t in tns))
    raw = raw[raw.study_id.isin(set(studies))]
    used = set(raw.descriptor_ui) & set(g)
    keep = set(used)
    for i in used:
        keep |= nx.descendants(g, i)
    sub = g.subgraph(keep)
    sm = raw[raw.descriptor_ui.isin(keep)][["study_id", "descriptor_ui"]].drop_duplicates()
    sm.columns = ["study", "descriptor"]
    par = pd.DataFrame(sorted(sub.edges), columns=["child", "parent"])
    lab = pd.DataFrame(sorted((u, desc[u][0]) for u in sub), columns=["descriptor", "name"])
    log["mesh"] = {"descriptors": len(sub), "edges": len(sub.edges),
                   "cycle_edges_dropped": dropped,
                   "studies_with_disease_heading": int(sm.study.nunique()),
                   "training_studies": int(len(set(studies))),
                   "study_mesh_rows": int(len(sm))}
    return sm, par, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--desc", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("n2_tables"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log, t0 = {}, time.time()

    P = prepare(a.data, log)
    reg, analyses, st, held, con = (P[k] for k in ("reg", "analyses", "study", "held", "con"))
    train = set(analyses[~held])
    held_set = set(analyses[held])

    label, every, isa, part = cogat_tables(a.data / "cogat.v2.owl")
    byn = {}
    for cid, names in every.items():
        for name in names:
            byn.setdefault(a3.norm(name), set()).add(cid)
    amb = {n: sorted(v) for n, v in byn.items() if len(v) > 1 and n in P["kept"]}
    byn = {n: sorted(v) for n, v in byn.items()}
    log["ambiguous_labels_among_kept"] = amb
    cid_of = {n: sorted(v)[0] for n, v in byn.items()}
    con = con.assign(concept=con.concept.map(cid_of))
    assert con.concept.notna().all()

    rnet, rlab, tian = regions_tables(a.data)
    log["region_label_sets"] = int(rlab.name.nunique())
    log["regions_named"] = int(len(rlab))
    log["regions_total"] = int(len(rnet))
    log["tian_labels"] = tian

    tr = lambda df: df[df.analysis.isin(train)]
    out = a.out
    region_in = tr(reg).rename(columns={"p": "prob"})[["analysis", "region", "prob"]]
    region_in.to_parquet(out / "region_in.parquet", index=False)
    reg[reg.analysis.isin(held_set)].rename(columns={"p": "prob"}).to_parquet(
        out / "heldout_region_in.parquet", index=False)
    tr(con)[["analysis", "concept"]].drop_duplicates().to_parquet(
        out / "concept_of.parquet", index=False)
    con[con.analysis.isin(held_set)][["analysis", "concept"]].drop_duplicates().to_parquet(
        out / "heldout_concept_of.parquet", index=False)
    ans = pd.DataFrame({"analysis": analyses, "study": st})
    ans[ans.analysis.isin(train)].to_parquet(out / "analysis_study.parquet", index=False)
    ans[ans.analysis.isin(held_set)].to_parquet(out / "heldout_analysis_study.parquet", index=False)
    rnet.to_parquet(out / "region_network.parquet", index=False)
    rlab.to_parquet(out / "region_label.parquet", index=False)
    pd.DataFrame(sorted((k, n) for k, v in every.items() for n in v), columns=["concept", "name"]).to_parquet(
        out / "concept_label.parquet", index=False)
    pd.DataFrame(isa, columns=["child", "parent"]).to_parquet(out / "concept_isa.parquet", index=False)
    pd.DataFrame(part, columns=["child", "parent"]).to_parquet(out / "concept_partof.parquet", index=False)
    pd.DataFrame({"analysis": sorted(train)}).to_parquet(out / "selected_analysis.parquet", index=False)

    raw = pd.read_parquet(a.mesh)
    sm, par, mlab = mesh_tables(a.desc, raw, set(ans[ans.analysis.isin(train)].study), log)
    sm.to_parquet(out / "study_mesh.parquet", index=False)
    par.to_parquet(out / "mesh_parent.parquet", index=False)
    mlab.to_parquet(out / "mesh_label.parquet", index=False)

    log["rows"] = {p.stem: int(len(pd.read_parquet(p))) for p in sorted(out.glob("*.parquet"))}
    log["n_train_analyses"] = len(train)
    log["n_heldout_analyses"] = len(held_set)
    log["n_isa_edges"], log["n_partof_edges"] = len(isa), len(part)
    log["sha256"] = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    log["seconds"] = round(time.time() - t0, 1)
    json.dump(log, open(out / "build_log.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()
