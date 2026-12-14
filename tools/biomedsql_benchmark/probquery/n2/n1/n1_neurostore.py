"""N1 on NeuroStore: calibration of the support on held-out studies.

Follows PROTOCOL.md (sha256 in PROTOCOL.sha256). Writes predictions.parquet
(one row per held-out study, term and region) and n1_scores.json.

  python n1_neurostore.py --data DATA_DIR --out .

DATA_DIR holds the NeuroStore release (2026-11/*.parquet), the year listing
(2026-11-studies.parquet), cogat.v2.owl and destrieux_2009/.
"""

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

MIN_TERM_STUDIES = 30
NGRAM_RANGE = (1, 3)
TFIDF_THRESHOLD = 1e-3
HELDOUT_MAX_SHARE = 0.25
PRIOR = (0.01, 0.5)
PAPER_EDGES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]


def peaks_to_voxels(coords, affine):
    """neurosynth.init.process_peaks with unknown_space='mni'."""
    space = coords.space.where(coords.space.isin(["MNI", "TAL", "Talairach"]),
                               "MNI").replace({"Talairach": "TAL"})
    peaks = coords[["x", "y", "z", "study_id"]]
    mni = peaks[space == "MNI"]
    tal = peaks[space == "TAL"]
    proj = np.linalg.pinv(np.array([
        [0.9254, 0.0024, -0.0118, -1.0207],
        [-0.0048, 0.9316, -0.0871, -1.7667],
        [0.0152, 0.0883, 0.8924, 4.0926],
        [0.0, 0.0, 0.0, 1.0]]).T)
    projected = np.round(np.hstack(
        (tal[["x", "y", "z"]].values, np.ones((len(tal), 1)))) @ proj)[:, :3]
    p = pd.concat([
        pd.DataFrame(projected, columns=["x", "y", "z"]).assign(
            study_id=tal.study_id.values),
        mni]).astype({"x": int, "y": int, "z": int})
    ijk = np.round(nib.affines.apply_affine(
        np.linalg.inv(affine), p[["x", "y", "z"]].values.astype(float))
    ).astype(int)
    return p.assign(i=ijk[:, 0], j=ijk[:, 1], k=ijk[:, 2])


ATLASES = {
    "destrieux": [("destrieux_2009/destrieux2009_rois_lateralized_mni152.nii.gz", 0)],
    "schaefer400_tian": [
        ("schaefer_2018/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz", 0),
        ("tian/Tian_Subcortex_S2_3T_2009cAsym.nii.gz", 1000)],
}


def peaks_on_atlas(coords, path, offset):
    """(study_id, region) of the peaks on the labelled voxels of an atlas."""
    atlas = nib.load(path)
    lab = np.rint(np.asarray(atlas.dataobj)).astype(int)
    vox = peaks_to_voxels(coords, atlas.affine)
    inside = ((vox.i >= 0) & (vox.i < lab.shape[0]) & (vox.j >= 0)
              & (vox.j < lab.shape[1]) & (vox.k >= 0) & (vox.k < lab.shape[2]))
    vox = vox[inside]
    vox = vox.assign(region=lab[vox.i, vox.j, vox.k])
    vox = vox[vox.region > 0]
    return vox.assign(region=vox.region + offset)[["study_id", "region"]]


def kernel_on_atlas(coords, path, offset, radius_mm, chunk=100_000):
    """(study_id, region, p): P(r, s) = 1 - prod_x (1 - overlap(x, r)),
    overlap the share of the voxels of the radius_mm sphere around peak x
    labelled r (Amendment 2)."""
    atlas = nib.load(path)
    lab = np.rint(np.asarray(atlas.dataobj)).astype(int)
    vs = np.abs(np.diag(atlas.affine)[:3])
    rng_ = [np.arange(-int(radius_mm // v) - 1, int(radius_mm // v) + 2)
            for v in vs]
    g = np.stack(np.meshgrid(*rng_, indexing="ij"), -1).reshape(-1, 3)
    off = g[((g * vs) ** 2).sum(1) <= radius_mm ** 2]
    vox = peaks_to_voxels(coords, atlas.affine).reset_index(drop=True)
    ijk = vox[["i", "j", "k"]].to_numpy()
    shape = np.array(lab.shape)
    L = lab.max() + 1
    rows = []
    for a in range(0, len(ijk), chunk):
        c = ijk[a:a + chunk][:, None, :] + off[None, :, :]
        ok = np.all((c >= 0) & (c < shape), axis=2)
        lv = np.zeros(ok.shape, int)
        cc = c[ok]
        lv[ok] = lab[cc[:, 0], cc[:, 1], cc[:, 2]]
        pk = np.repeat(np.arange(a, a + len(c)), off.shape[0]).reshape(ok.shape)
        m = lv > 0
        key = pk[m] * L + lv[m]
        u, cnt = np.unique(key, return_counts=True)
        rows.append(pd.DataFrame({"peak": u // L, "region": u % L,
                                  "ov": cnt / off.shape[0]}))
    r = pd.concat(rows)
    r["study_id"] = vox.study_id.to_numpy()[r.peak.to_numpy()]
    r["lq"] = np.log1p(-np.minimum(r.ov.to_numpy(), 1.0))
    agg = r.groupby(["study_id", "region"], as_index=False).lq.sum()
    agg["p"] = -np.expm1(agg.lq)
    agg["region"] = agg.region + offset
    return agg[["study_id", "region", "p"]]


def cogat_labels(path):
    s = Path(path).read_text(encoding="utf8")
    labels = re.findall(r"<rdfs:label[^>]*>([^<]+)</rdfs:label>", s)
    return sorted({l.strip().lower() for l in labels if l.strip()})


def bins(p, scheme):
    b = np.full(p.shape, -1)
    if scheme == "paper":
        for i, (lo, hi) in enumerate(zip(PAPER_EDGES[:-1], PAPER_EDGES[1:])):
            b[(p > lo) & (p <= hi)] = i
    else:
        m = int(scheme)
        b = np.minimum((p * m).astype(int), m - 1)
        b[p == 0] = -1
    return b + 1


def weighted_scores(p, y, w, presorted=None):
    """Scores of predictions p, labels y, with row weights w.

    presorted: (bin ids per scheme, group starts of equal p), for p sorted.
    """
    W = w.sum()
    base = (w * y).sum() / W
    brier = (w * (p - y) ** 2).sum() / W
    r = {"base_rate": base, "brier": brier,
         "brier_skill": 1 - brier / (base * (1 - base))}
    for s in ("paper", "10", "15", "20"):
        b = presorted[0][s] if presorted else bins(p, s)
        sp = np.bincount(b, w * p, minlength=22)
        sy = np.bincount(b, w * y, minlength=22)
        r[f"ece_{s}"] = np.abs(sp - sy).sum() / W
    if presorted:
        ps, ys, ws, start = p, y, w, presorted[1]
    else:
        order = np.argsort(p, kind="mergesort")
        ps, ys, ws = p[order], y[order], w[order]
        start = np.unique(ps, return_index=True)[1]
    # AUC with ties, weighted: group equal predictions
    pos = np.add.reduceat(ws * ys, start)
    neg = np.add.reduceat(ws * (1 - ys), start)
    cneg = np.cumsum(neg) - neg
    r["auc"] = (pos @ cneg + 0.5 * pos @ neg) / (pos.sum() * neg.sum())
    return {k: float(v) for k, v in r.items()}


def cluster_ci(p, y, cluster, nboot, rng):
    """Scores and 95% intervals resampling clusters (held-out studies).

    A draw only reweights clusters, so every score is computed from
    per-cluster sufficient statistics (sparse): bin sums for the ECE,
    squared errors for the Brier score, and counts of positives and
    negatives per distinct prediction for the AUC.
    """
    codes, inv = np.unique(cluster, return_inverse=True)
    C = len(codes)
    uniq, u = np.unique(p, return_inverse=True)

    def agg(col, val):
        return sparse.csr_matrix((val, (inv, col)),
                                 shape=(C, int(col.max()) + 1))

    stats = {
        "nn": np.bincount(inv, minlength=C).astype(float),
        "ny": np.bincount(inv, y, minlength=C),
        # expected squared error over the worlds of a probabilistic outcome
        "se": np.bincount(inv, (p - y) ** 2 + y * (1 - y), minlength=C),
        "pos": agg(u, y), "neg": agg(u, 1 - y),
    }
    for s_ in ("paper", "10", "15", "20"):
        b = bins(p, s_)
        stats["sp_" + s_] = agg(b, p)
        stats["sy_" + s_] = agg(b, y)

    def score(w):
        W = w @ stats["nn"]
        base = (w @ stats["ny"]) / W
        brier = (w @ stats["se"]) / W
        r = {"base_rate": base, "brier": brier,
             "brier_skill": 1 - brier / (base * (1 - base))}
        for s_ in ("paper", "10", "15", "20"):
            sp = stats["sp_" + s_].T @ w
            sy = stats["sy_" + s_].T @ w
            r["ece_" + s_] = np.abs(sp - sy).sum() / W
        pos = stats["pos"].T @ w
        neg = stats["neg"].T @ w
        cneg = np.cumsum(neg) - neg
        r["auc"] = (pos @ cneg + 0.5 * pos @ neg) / (pos.sum() * neg.sum())
        return {k: float(v) for k, v in r.items()}

    point = score(np.ones(C))
    if nboot == 0:
        return point, {}
    draws = [score(np.bincount(rng.integers(0, C, C), minlength=C)
                   .astype(float)) for _ in range(nboot)]
    ci = {k: [float(np.percentile([d[k] for d in draws], 2.5)),
              float(np.percentile([d[k] for d in draws], 97.5))]
          for k in point}
    return point, ci


def paired_ci(p1, p2, y, cluster, nboot, rng):
    """Differences of scores (p1 minus p2) on the same outcomes, with 95%
    intervals from the same cluster draws for both predictors."""
    codes, inv = np.unique(cluster, return_inverse=True)
    C = len(codes)
    st = {"nn": np.bincount(inv, minlength=C).astype(float),
          "ny": np.bincount(inv, y, minlength=C)}
    sides = []
    for p in (p1, p2):
        uniq, u = np.unique(p, return_inverse=True)
        def agg(col, val):
            return sparse.csr_matrix((val, (inv, col)),
                                     shape=(C, int(col.max()) + 1))
        sides.append({
            "se": np.bincount(inv, (p - y) ** 2 + y * (1 - y), minlength=C),
            "pos": agg(u, y), "neg": agg(u, 1 - y),
            "sp": agg(bins(p, "paper"), p), "sy": agg(bins(p, "paper"), y)})

    def one(sd, w, W, base):
        brier = (w @ sd["se"]) / W
        pos, neg = sd["pos"].T @ w, sd["neg"].T @ w
        cneg = np.cumsum(neg) - neg
        auc = (pos @ cneg + 0.5 * pos @ neg) / (pos.sum() * neg.sum())
        ece = np.abs(sd["sp"].T @ w - sd["sy"].T @ w).sum() / W
        return {"brier": brier, "brier_skill": 1 - brier / (base * (1 - base)),
                "auc": auc, "ece_paper": ece}

    def diff(w):
        W = w @ st["nn"]
        base = (w @ st["ny"]) / W
        a, b = one(sides[0], w, W, base), one(sides[1], w, W, base)
        return {k: float(a[k] - b[k]) for k in a}

    point = diff(np.ones(C))
    if nboot == 0:
        return {k: {"diff": v} for k, v in point.items()}
    draws = [diff(np.bincount(rng.integers(0, C, C), minlength=C)
                  .astype(float)) for _ in range(nboot)]
    out = {}
    for k in point:
        v = np.array([d[k] for d in draws])
        out[k] = {"diff": point[k],
                  "ci": [float(np.percentile(v, 2.5)),
                         float(np.percentile(v, 97.5))],
                  "share_draws_favouring_p1": float(
                      np.mean(v < 0) if k in ("brier", "ece_paper")
                      else np.mean(v > 0))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atlas", default="destrieux", choices=sorted(ATLASES))
    ap.add_argument("--kernel-mm", type=float, default=0.0,
                    help="probabilistic tuples from a sphere (Amendment 2)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rel = a.data / "2026-11"
    log = {}

    # studies, years, split
    studies = pd.read_parquet(rel / "studies.parquet",
                              columns=["study_id", "description"])
    years = pd.read_parquet(a.data / "2026-11-studies.parquet")[
        ["study_id", "year"]].dropna()
    years = years[years.year >= 1990].drop_duplicates("study_id")
    years["year"] = years.year.astype(int)
    vc = years.year.value_counts().sort_index()
    share = vc[::-1].cumsum()[::-1] / vc.sum()
    Y = int(share[share <= HELDOUT_MAX_SHARE].index.min())
    log["cutoff_year"] = Y

    # regions
    coords = pd.read_parquet(rel / "coordinates.parquet",
                             columns=["study_id", "x", "y", "z", "space"])
    coords = coords.dropna(subset=["x", "y", "z"])
    if a.kernel_mm:
        vox = pd.concat([kernel_on_atlas(coords, a.data / path, offset,
                                         a.kernel_mm)
                         for path, offset in ATLASES[a.atlas]])
        vox = vox.groupby(["study_id", "region"], as_index=False).p.max()
    else:
        vox = pd.concat([peaks_on_atlas(coords, a.data / path, offset)
                         for path, offset in ATLASES[a.atlas]])
        vox = vox.drop_duplicates().assign(p=1.0)
    log["atlas"] = a.atlas
    log["kernel_mm"] = a.kernel_mm
    regions = np.sort(vox.region.unique())
    log["n_regions"] = int(len(regions))

    keep = sorted(set(vox.study_id) & set(years.study_id)
                  & set(studies.study_id))
    studies = studies.set_index("study_id").loc[keep]
    yr = years.set_index("study_id").year.loc[keep].to_numpy()
    held = yr >= Y
    log["n_studies"] = len(keep)
    log["n_heldout"] = int(held.sum())
    sidx = {s: i for i, s in enumerate(keep)}
    ridx = {r: j for j, r in enumerate(regions)}
    vox = vox[vox.study_id.isin(sidx)]
    R = sparse.csr_matrix(
        (vox.p.to_numpy(float),
         (vox.study_id.map(sidx), vox.region.map(ridx))),
        shape=(len(keep), len(regions)))
    R.sum_duplicates()
    Rany = (R > 0).astype(float)

    # terms
    vec = TfidfVectorizer(stop_words="english", strip_accents="unicode",
                          min_df=MIN_TERM_STUDIES, ngram_range=NGRAM_RANGE)
    X = vec.fit_transform(studies.description.fillna("").values)
    vocab = vec.vocabulary_
    labels = [t for t in cogat_labels(a.data / "cogat.v2.owl") if t in vocab]
    T = (X[:, [vocab[t] for t in labels]] > TFIDF_THRESHOLD).astype(float)
    T = sparse.csr_matrix(T)
    ntrain = np.asarray(T[~held].sum(0)).ravel()
    sel = ntrain >= MIN_TERM_STUDIES
    labels = [t for t, k in zip(labels, sel) if k]
    T = T[:, np.flatnonzero(sel)]
    log["n_terms"] = len(labels)

    # support from training studies
    n = np.asarray(T[~held].sum(0)).ravel()            # terms
    K = (T[~held].T @ R[~held]).toarray()              # terms x regions
    Kany = (T[~held].T @ Rany[~held]).toarray()
    # exploratory: term-free baseline and drift (Amendment 2)
    region_rate = np.asarray(R[~held].mean(0)).ravel()
    log["mean_outcome_train"] = float(R[~held].mean())
    log["mean_outcome_heldout"] = float(R[held].mean())

    # held-out predictions: (study, term) pairs x regions
    Th = T[held].tocoo()
    hs = np.flatnonzero(held)[Th.row]
    tt = Th.col
    Rh = R[hs].toarray().astype(np.float32)            # pairs x regions
    k = K[tt].astype(np.float32)
    nn = n[tt][:, None] * np.ones(len(regions))
    df = pd.DataFrame({
        "study": np.repeat(hs.astype(np.int32), len(regions)),
        "term": np.repeat(tt.astype(np.int16), len(regions)),
        "region": np.tile(regions.astype(np.int16), len(hs)),
        "k": k.ravel(), "n": nn.ravel().astype(int),
        "y": Rh.ravel()})
    df["support"] = df.k / df.n
    df["yes_no"] = (Kany[tt].ravel() >= 1).astype(float)
    df["region_rate"] = np.tile(region_rate, len(hs))
    df["support_prior"] = (df.k + PRIOR[0]) / (df.n + PRIOR[0] + PRIOR[1])
    df.to_parquet(a.out / "predictions.parquet", index=False)
    pd.DataFrame({"study": np.arange(len(keep)), "study_id": keep}).to_parquet(
        a.out / "studies.parquet", index=False)
    pd.DataFrame({"term": np.arange(len(labels)), "label": labels}).to_parquet(
        a.out / "terms.parquet", index=False)
    del Rh, k, nn
    log["n_predictions"] = len(df)
    log["n_pairs"] = int(len(hs))

    rng = np.random.default_rng(a.seed)
    res = {"log": log}
    cl = df.study.to_numpy()
    for c in ("support", "yes_no", "support_prior", "region_rate"):
        res[c] = {}
        for name, m in (("all", np.ones(len(df), bool)),
                        ("support_gt0", df.support.to_numpy() > 0)):
            p = df[c].to_numpy(float)[m]
            y = df.y.to_numpy(float)[m]
            point, ci = cluster_ci(p, y, cl[m], a.boot, rng)
            res[c][name] = {"n": int(m.sum()), "positives": float(y.sum()),
                            **point, "ci": ci}
    z = df[df.support == 0]
    res["support_eq0"] = {"n": int(len(z)), "positives": float(z.y.sum())}
    # reliability table, paper bins, support > 0
    s = df[df.support > 0]
    b = bins(s.support.to_numpy(), "paper")
    res["reliability_gt0"] = [
        {"bin": int(i), "n": int((b == i).sum()),
         "pred": float(s.support[b == i].mean()),
         "obs": float(s.y[b == i].mean())}
        for i in np.unique(b)]
    json.dump(res, open(a.out / "n1_scores.json", "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
