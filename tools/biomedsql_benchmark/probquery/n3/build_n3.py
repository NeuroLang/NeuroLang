"""Amendment 23: the tables of the neuroimaging protocol with probabilistic region activation.

    python build_n3.py --data DATA --atlas schaefer400|destrieux --out OUT

Unit of evidence: the study. A region r of an atlas is active in a study s with the
probability that the share of r's volume covered by Gaussians on the foci s reports, at each
voxel v the maximum over the foci x of s of g(v, x) = exp(-|v - x|^2 / (2 sigma^2)), with
FWHM = 2 sqrt(2 ln 2) sigma = 10 mm:
  half        p(s, r) = |{v in r : max_x g(v, x) >= 1/2}| / |r|
  integrated  p(s, r) = mean over v in r of max_x g(v, x)     (g cut at 3 sigma)
  count       1 if a focus falls on a voxel of r (nearest voxel), the count of App. N1
Foci, split (held out: year >= 2022), concepts (at least 30 training studies) and the
conversion of Talairach foci are N1's own functions (``../n2/n1``). Studies: those with a kept
concept and at least one focus on the atlas under any of the three definitions, the same set
for the three. Distances use the focus's position, not its nearest voxel.

Writes OUT/tuples.parquet (study, region, half, integrated, count), studies.parquet
(study, held), concept_of.parquet (study, concept), regions.parquet (region, name, volume)
and build_log.json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "n2" / "n1"))
import n1_amend3 as a3  # noqa: E402
import n1_neurostore as m  # noqa: E402

FWHM_MM = 10.0
SIGMA = FWHM_MM / (2 * np.sqrt(2 * np.log(2)))
CUT = 3 * SIGMA
ATLAS = {
    "schaefer400": ("schaefer_2018/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz",
                    "schaefer_2018/Schaefer2018_400Parcels_17Networks_order.txt"),
    "destrieux": ("destrieux_2009/destrieux2009_rois_lateralized_mni152.nii.gz",
                  "destrieux_2009/destrieux2009_rois_labels_lateralized.csv"),
}


def coverage(study, xyz, lab, affine, sigma=SIGMA, cut=CUT, chunk=2000):
    """(study, region, half, integrated, count) for integer study codes and foci in mm."""
    vs = np.abs(np.diag(affine)[:3])
    sign = np.sign(np.diag(affine)[:3])
    assert np.allclose(affine[:3, :3], np.diag(np.diag(affine)[:3])), "rotated atlas"
    n = np.ceil(cut / vs).astype(int) + 1
    off = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in n], indexing="ij"), -1).reshape(-1, 3)
    vol = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    fijk = nib.affines.apply_affine(np.linalg.inv(affine), xyz)
    base = np.round(fijk).astype(int)
    shape, size, rows = np.array(lab.shape), lab.size, []
    order = np.argsort(study, kind="stable")
    codes, start = np.unique(study[order], return_index=True)
    stop = np.append(start[1:], len(order))
    i = 0
    while i < len(codes):                         # whole studies, about `chunk` foci at a time
        j = i + 1
        while j < len(codes) and stop[j] - start[i] <= chunk:
            j += 1
        idx = order[start[i]:stop[j - 1]]
        c = base[idx][:, None, :] + off[None]
        d2 = ((((c - fijk[idx][:, None, :]) * vs * sign) ** 2).sum(2))
        ok = (d2 <= cut ** 2) & np.all((c >= 0) & (c < shape), axis=2)
        cc, s = c[ok], np.repeat(study[idx], len(off)).reshape(ok.shape)[ok]
        flat = np.ravel_multi_index(cc.T, lab.shape)
        region = lab.ravel()[flat]
        k = region > 0
        g = np.exp(-d2[ok][k] / (2 * sigma ** 2))
        v = pd.DataFrame({"key": s[k].astype(np.int64) * size + flat[k], "g": g}).groupby("key").g.max()
        sv, fv, g = v.index.to_numpy() // size, v.index.to_numpy() % size, v.to_numpy()
        t = pd.DataFrame({"study": sv, "region": lab.ravel()[fv], "half": g >= 0.5, "integrated": g})
        rows.append(t.groupby(["study", "region"], as_index=False).sum())
        i = j
    t = pd.concat(rows, ignore_index=True)
    t["half"] = t.half / vol[t.region]
    t["integrated"] = t.integrated / vol[t.region]
    inside = np.all((base >= 0) & (base < shape), axis=1)
    h = pd.DataFrame({"study": study[inside], "region": lab[tuple(base[inside].T)]})
    h = h[h.region > 0].drop_duplicates().assign(count=1.0)
    t = t.merge(h, on=["study", "region"], how="outer").fillna(0.0)
    return t


def region_names(data, atlas):
    path = data / ATLAS[atlas][1]
    if atlas == "schaefer400":
        t = pd.read_csv(path, sep="\t", header=None)
        return dict(zip(t[0].astype(int), t[1]))
    t = pd.read_csv(path)
    return dict(zip(t.iloc[:, 0].astype(int), t.iloc[:, 1].astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--atlas", choices=sorted(ATLAS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log, t0 = {"atlas": a.atlas, "fwhm_mm": FWHM_MM}, time.time()
    rel = a.data / "2026-11"
    years = pd.read_parquet(a.data / "2026-11-studies.parquet")[["study_id", "year"]].dropna()
    years = years[years.year >= 1990].drop_duplicates("study_id")
    years["year"] = years.year.astype(int)
    vc = years.year.value_counts().sort_index()
    share = vc[::-1].cumsum()[::-1] / vc.sum()
    Y = int(share[share <= a3.HELDOUT_MAX_SHARE].index.min())
    year = years.set_index("study_id").year
    log["cutoff_year"] = Y
    owl = (a.data / "cogat.v2.owl").read_text(encoding="utf8")
    cogat = {a3.norm(x) for x in re.findall(r"<rdfs:label[^>]*>([^<]+)</rdfs:label>", owl) if x.strip()}
    sc = a3.study_concepts(rel / "annotations.parquet", cogat)
    sc = sc[sc.study_id.isin(year.index)]
    coords = pd.read_parquet(rel / "coordinates.parquet", columns=["study_id", "x", "y", "z", "space"])
    coords = coords.dropna(subset=["x", "y", "z"])
    coords = coords[coords.study_id.isin(set(sc.study_id))]
    img = nib.load(a.data / ATLAS[a.atlas][0])
    lab = np.rint(np.asarray(img.dataobj)).astype(int)
    p = m.peaks_to_voxels(coords, img.affine)     # only its space conversion is used
    ids, code = np.unique(p.study_id.to_numpy(), return_inverse=True)
    t = coverage(code, p[["x", "y", "z"]].to_numpy(float), lab, img.affine)
    t["study"] = ids[t.study]
    assert t[["half", "integrated"]].to_numpy().max() <= 1 + 1e-9
    seen = set(t.study)
    sc = sc[sc.study_id.isin(seen)]
    sc["held"] = year.loc[sc.study_id].to_numpy() >= Y
    ntr = sc[~sc.held].groupby("concept").study_id.nunique()
    sc = sc[sc.concept.isin(ntr[ntr >= a3.MIN_TRAIN_STUDIES].index)]
    st = sc.drop_duplicates("study_id")[["study_id", "held"]].rename(columns={"study_id": "study"})
    t = t[t.study.isin(set(st.study))]
    names = region_names(a.data, a.atlas)
    vol = np.bincount(lab.ravel())
    reg = pd.DataFrame([(r, names.get(r, str(r)), int(vol[r])) for r in range(1, len(vol)) if vol[r]],
                       columns=["region", "name", "voxels"])
    t.sort_values(["study", "region"]).to_parquet(a.out / "tuples.parquet", index=False)
    st.sort_values("study").to_parquet(a.out / "studies.parquet", index=False)
    sc.rename(columns={"study_id": "study"})[["study", "concept"]].drop_duplicates().sort_values(
        ["study", "concept"]).to_parquet(a.out / "concept_of.parquet", index=False)
    reg.to_parquet(a.out / "regions.parquet", index=False)
    tr = set(st[~st.held].study)
    log.update(n_studies=len(st), n_train=int((~st.held).sum()), n_heldout=int(st.held.sum()),
               n_concepts=int(sc.concept.nunique()), n_regions=len(reg),
               facts_train={k: int(((t[k] > 0) & t.study.isin(tr)).sum()) for k in ("half", "integrated", "count")},
               seconds=round(time.time() - t0, 1),
               sha256={q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(a.out.glob("*.parquet"))})
    json.dump(log, open(a.out / "build_log.json", "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
