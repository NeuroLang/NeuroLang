"""Candidate question templates H1..H20 (Amendment 18, part A1)."""
import itertools
import random
from collections import defaultdict

from gold_hard import TEMPLATES
from hard_algebra import exact_bdd, lineage_of

DISEASE = {"AD": "Alzheimer's disease", "PD": "Parkinson's disease",
           "ALS": "amyotrophic lateral sclerosis", "FTD": "frontotemporal dementia",
           "LBD": "Lewy body dementia", "PSP": "progressive supranuclear palsy"}
EV = "has evidence for {D} in"
REL = "a reliable QTL dataset"
UNDER = ("'{H}' itself or any heading below it in the MeSH disease hierarchy, "
         "at any depth (a heading is below each of its parents)")

TEXT = {
 "H1": "What is the probability that each of the genes {g1}, {g2} and {g3} has evidence for {D} in a reliable QTL dataset (not necessarily the same dataset for every gene)?",
 "H2": "What is the probability that at least two of the four genes {g1}, {g2}, {g3} and {g4} have evidence for {D} in a reliable QTL dataset (not necessarily the same dataset for each gene)?",
 "H3": f"What is the probability that both the drug {{x}} and the drug {{y}} target at least one gene that {EV} {REL}?",
 "H4": "What is the probability that, among the GWAS variants whose nearest gene is {g}, at least three are causal SNPs of {g} for {D}?",
 "H5": "What is the probability that at least three of the six genes {g1}, {g2}, {g3}, {g4}, {g5} and {g6} have evidence for {D} in a reliable QTL dataset (not necessarily the same dataset for each gene)?",
 "H6": "What is the probability that the drug {x} succeeds for at least one indication that is " + UNDER + "?",
 "H7": "What is the probability that the drug {x} succeeds for at least one indication that is under '{A}' in the MeSH disease hierarchy and for at least one indication that is under '{B}' (under means the heading itself or any heading below it, at any depth)?",
 "H8": "What is the probability that the drug {x} succeeds for at least one indication under '{H}' but for no indication under '{C}', where '{C}' is a child heading of '{H}' (under means the heading itself or any heading below it in the MeSH disease hierarchy, at any depth)?",
 "H9": "What is the probability that gene {g} has evidence for {D} in at least two QTL datasets of brain tissue and in no QTL dataset of blood tissue (here a dataset counts whether or not it is reliable)?",
 "H10": "Think of the genes {g} and {h} and the disease {D}. How likely is it that each of the two genes is backed for {D} by some reliable QTL dataset of brain tissue, while neither is backed for {D} by any reliable QTL dataset of blood tissue?",
 "H11": f"What is the probability that at least one of the genes {{g}} and {{h}} has evidence for {{D}} in at least two reliable QTL datasets and has no evidence for {{D}} in any reliable QTL dataset of blood tissue?",
 "H12": "Given that at least one of the genes {g1}, {g2} and {g3} has evidence for {D} in a reliable QTL dataset, what is the probability that all three do (not necessarily in the same dataset)?",
 "H13": f"Given that gene {{g}} {EV} at least one reliable QTL dataset, what is the probability that it does so in at least two reliable QTL datasets?",
 "H14": "Given that the drug {x} succeeds for at least one indication under '{H}', what is the probability that it succeeds for at least two indications under '{C}', a child heading of '{H}' (under means the heading itself or any heading below it in the MeSH disease hierarchy, at any depth)?",
 "H15": "Given that gene {g} is backed for {D2} by some reliable QTL dataset, how likely is it that it is also backed for {D1} by some reliable QTL dataset (not necessarily the same one)?",
 "H16": "What is the probability that the drug {x} succeeds for strictly more indications than the drug {y} among the indications under '{H}' (under means the heading itself or any heading below it in the MeSH disease hierarchy, at any depth; each heading counts once)?",
 "H17": f"What is the probability that strictly more of the genes targeted by the drug {{x}} than of the genes targeted by the drug {{y}} {EV.replace('has', 'have')} {REL}? (A gene targeted by both counts for both.)",
 "H18": "How likely is it that gene {g} shows evidence for {D1} in strictly more reliable brain-tissue QTL datasets than it shows evidence for {D2} in reliable brain-tissue QTL datasets?",
 "H19": "How likely is it that at least one of the genes {g1}, {g2} and {g3} satisfies both of the following: some GWAS variant that has the gene as its nearest gene is a causal SNP of the gene for {D}, and the gene has evidence for {D} in a reliable QTL dataset?",
 "H20": "How likely is it that some single reliable QTL dataset provides evidence for {D} for gene {g} and for gene {h} alike?",
}

LEVER = {
 "H1": ((1, 2), "all of three genes (drawn from the same dataset) must have reliable evidence; they share reliability rows, so the per-gene probabilities are not independent"),
 "H2": ((1, 2), "at least two of four genes whose evidence shares dataset-reliability rows"),
 "H3": ((1,), "two drugs' evidence events share reliability rows and possibly genes"),
 "H4": ((2,), "at least three of up to 70 variants of one gene (25+ rows in 52 instances)"),
 "H5": ((1, 2), "at least three of six genes sharing reliability rows; lineage of 25+ rows"),
 "H6": ((3,), "success under a heading's whole subtree, reached through parent links only"),
 "H7": ((3,), "two sibling subtrees reached by recursion, overlapping under polyhierarchy"),
 "H8": ((3, 4), "success under a heading and none under a child subtree"),
 "H9": ((4,), "at least two brain datasets and no blood dataset"),
 "H10": ((1, 4, 7), "each of two genes has reliable brain evidence and neither has reliable blood evidence (forall with negated exists); free wording"),
 "H11": ((1, 4), "some gene of two has two or more reliable datasets and no reliable blood dataset (exists, at-least-two, negation)"),
 "H12": ((1, 2, 5), "all three genes given at least one of them, same reliability rows"),
 "H13": ((1, 5), "two-or-more given one-or-more reliable datasets of the same gene"),
 "H14": ((3, 5), "at least two under a child subtree given one under the parent subtree"),
 "H15": ((1, 5, 7), "reliable evidence for one disease of a gene given reliable evidence for another, through shared reliability rows; free wording"),
 "H16": ((3, 6), "compares counts of successes of two drugs under a subtree reached through parent links"),
 "H17": ((1, 6), "compares counts of evidenced targets of two drugs through shared reliability rows"),
 "H18": ((1, 6, 7), "compares counts of reliable brain datasets for two diseases sharing reliability rows; free wording"),
 "H19": ((1, 7), "per gene: some causal variant and reliable evidence (conjunction of two lineages), any over three genes; free wording"),
 "H20": ((1, 7), "one shared dataset and its reliability row for two genes; free wording"),
}

MAX_PER_TEMPLATE = 300


def text(template, params):
    p = dict(params)
    for k in ("D", "D1", "D2"):
        if k in p:
            p[k] = DISEASE[p[k]]
    return TEXT[template].format(**p)


# ------------------------------------------------------------ instance pools
JUNK = {"novel_or_none", ""}
GENESET = {"H1": 3, "H19": 3, "H2": 4, "H5": 6, "H12": 3, "H10": 2, "H11": 2}   # genes per instance


def uniq_drugs(db):
    """One drug per distinct target set (salts of one drug are one instance)."""
    best = {}
    for x in sorted(db.T):
        best.setdefault(frozenset(db.T[x]), x)
    return sorted(best.values())


def geneset_pool(db, rng, t, n=1500):
    """Random gene sets drawn from one dataset's evidence for D (shared rows)."""
    k = GENESET[t]
    names = ["g", "h"] if t in ("H10", "H11") else [f"g{i + 1}" for i in range(k)]
    out = []
    for D in DISEASE:
        by_ds = defaultdict(set)
        for (g, dis), ds in db.E_by.items():
            if t == "H19" and not 1 <= len(db.C_by[(g, dis)]) <= 10:
                continue
            if dis == D and g not in JUNK and 2 <= len(ds) <= (6 if t == "H5" else 10):
                for d in ds:
                    by_ds[d].add(g)
        pools = [sorted(v) for v in by_ds.values() if len(v) >= k]
        for _ in range(n // 6):
            if pools:
                out.append(dict(zip(names, sorted(rng.sample(rng.choice(pools), k))), D=D))
    return out
def _drugs_under(db, h):
    return sorted({x for m in db.subtree(h) for x in db.drugs_of[m]})


def _raw(db, t, rng):
    """Parameter dicts of template t, before the lineage filter."""
    Ds = list(DISEASE)
    tg = lambda lo, hi: [x for x in uniq_drugs(db) if lo <= len(db.T[x]) <= hi]
    internal = sorted(h for h in db.children if len(db.subtree(h)) >= 2)
    edges = sorted((h, c) for h in db.children for c in db.children[h])
    pick = lambda xs, n: rng.sample(xs, min(n, len(xs)))
    if t in GENESET:
        return geneset_pool(db, rng, t)
    if t in ("H3", "H17"):
        out = []
        for D in Ds:
            pool = [x for x in tg(2, 8) if any(db.E_by[(g, D)] for g in db.T[x])]
            out += [dict(x=x, y=y, D=D) for x, y in pick(list(itertools.permutations(pool, 2)), 400)] if t == "H17" \
                else [dict(x=x, y=y, D=D) for x, y in pick(list(itertools.combinations(pool, 2)), 400)]
        return out
    if t == "H4":
        return [dict(g=g, D=D) for (g, D), s in sorted(db.C_by.items()) if 3 <= len(s) <= 80]
    if t == "H9":
        return [dict(g=g, D=D) for (g, D), ds in sorted(db.E_by.items())
                if sum(db.organ[d] == "brain" for d in ds) >= 2 and any(db.organ[d] == "blood" for d in ds)]
    if t == "H13":
        return [dict(g=g, D=D) for (g, D), ds in sorted(db.E_by.items()) if len(ds) >= 2]
    if t == "H15":
        return [dict(g=g, D1=a, D2=b) for g in sorted({g for g, _ in db.E_by} - JUNK)
                for a, b in itertools.permutations(Ds, 2)
                if 1 <= len(db.E_by[(g, a)]) <= 12 and 1 <= len(db.E_by[(g, b)]) <= 12]
    if t == "H18":
        brain = lambda g, D: [d for d in db.E_by[(g, D)] if db.organ[d] == "brain"]
        return [dict(g=g, D1=a, D2=b) for g in sorted({g for g, _ in db.E_by} - JUNK)
                for a, b in itertools.permutations(Ds, 2)
                if 1 <= len(brain(g, a)) <= 8 and 1 <= len(brain(g, b)) <= 8]
    if t == "H20":
        out = []
        for D in Ds:
            genes = defaultdict(set)
            for (g, dis), ds in db.E_by.items():
                if dis == D:
                    for d in ds:
                        genes[d].add(g)
            pairs = {(g, h) for gs in genes.values() for g, h in itertools.combinations(sorted(gs), 2)}
            out += [dict(g=g, h=h, D=D) for g, h in pick(sorted(pairs), 600)]
        return out
    if t == "H6":
        return [dict(x=x, H=h) for h in internal for x in pick(_drugs_under(db, h), 3)]
    if t == "H7":
        out = []
        for p in sorted(db.children):
            for a, b in itertools.combinations(sorted(db.children[p]), 2):
                both = set(_drugs_under(db, a)) & set(_drugs_under(db, b))
                out += [dict(x=x, A=a, B=b) for x in pick(sorted(both), 2)]
        return out
    if t in ("H8", "H14"):
        return [dict(x=x, H=h, C=c) for h, c in edges for x in pick(_drugs_under(db, c), 3)]
    if t == "H16":
        out = []
        for h in internal:
            ds = _drugs_under(db, h)
            out += [dict(x=x, y=y, H=h) for x, y in pick(list(itertools.combinations(ds, 2)), 3)] \
                if len(ds) < 60 else [dict(x=x, y=y, H=h) for x, y in
                                      (pick(ds, 2) for _ in range(3))]
        return out
    raise KeyError(t)


def candidates(db, template):
    """Acceptable instances (2 to 80 lineage rows, answer in [0.02, 0.98]), sorted, at most 300."""
    rng = random.Random(f"a18-{template}")
    ok = []
    for p in _raw(db, template, rng):
        units = TEMPLATES[template](db, **p)
        m = len({k for u in units for k in lineage_of(u)})
        if 2 <= m <= 80 and p not in ok and \
                0.02 <= sum(exact_bdd(u, db.prob) for u in units) <= 0.98:
            ok.append(p)
    ok = rng.sample(ok, min(MAX_PER_TEMPLATE, len(ok)))
    return sorted(ok, key=lambda p: sorted(p.items()))
