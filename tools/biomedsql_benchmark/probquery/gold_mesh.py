"""The four MeSH templates M1-M4 of PROTOCOL.md, Amendment 16: instances, gold.

    uv run --no-sync --with networkx python gold_mesh.py
        # -> questions_mesh.json, gold_mesh.json

Same rules as ``questions.py`` and ``gold.py`` (it imports them, and changes
nothing in them): per template the candidates are listed from the tables of
``data/`` and sorted, visited in the order of one random permutation
(``default_rng(SEED)``, templates in the order of ``TEXT``), and kept when the
lineage holds 2 to 20 uncertain rows (M3: at least 2 rows in all, at most 20
per drug) and the answer is not trivial (strictly between 0 and 1; M3: some
drug strictly between 0 and 1), until ``SCORED + DEV`` are kept: the first
``SCORED`` are scored, the last ``DEV`` are dev.

"X in MeSH": a heading is *under* X when X is one of its ancestors, itself
included (``data/mesh_ancestor.parquet``, networkx's closure of the tree-number
edges). An instance is also required to be *polyhierarchical*: some indication
row it reads sits under X by two or more distinct paths, so a hand-written
noisy-or that follows the parent edges without removing duplicates counts that
row twice.

Convention: a drug with rows for "Neoplasms" and for "Breast Neoplasms" has two
independent success events, one per row (as in ``indication_success``).
"""

import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from gold import (
    DATA, DB, Unit, all_, any_, exact, lineage_sizes, monte_carlo, not_, row,
)
import gold

HERE = Path(__file__).resolve().parent
SEED = 5
SCORED, DEV = 12, 2
MAX_LINEAGE = 20

TEXT = {
    "M1": "What is the probability that the drug {x} succeeds for at least "
          "one indication under '{X}' in MeSH?",
    "M2": "What is the probability that some approved drug that succeeds for "
          "an indication under '{X}' in MeSH targets the gene {G}, and that "
          "{G} has evidence for Alzheimer's disease (AD) in a reliable QTL "
          "dataset?",
    "M3": "What is the expected number of drugs that succeed for at least "
          "one indication under '{X}' in MeSH?",
    "M4": "Given that the drug {x} succeeds for at least one indication "
          "under '{Y}' in MeSH, what is the probability that {x} succeeds for "
          "at least one indication under '{X}' in MeSH?",
}
UNCERTAINTY = (
    "Each row of test_evidence, dataset_reliable, indication_success and "
    "snp_causal is an independent event that holds with probability prob. "
    "A drug that has rows for two headings (for instance a heading and a "
    "narrower one under it) has two independent success events."
)


class MeshDB(DB):
    def __init__(self, data=DATA):
        super().__init__(data)
        anc = pd.read_parquet(Path(data) / "mesh_ancestor.parquet")
        par = pd.read_parquet(Path(data) / "mesh_parent.parquet")
        self.under = defaultdict(set)      # X -> headings under X, X included
        self.ancestors = defaultdict(set)  # heading -> its ancestors
        for d, a in anc.itertuples(index=False):
            self.under[a].add(d)
            self.ancestors[d].add(a)
        g = nx.DiGraph(list(par.itertuples(index=False)))
        self.graph = g
        self._paths = {}
        self.targeting = defaultdict(set)  # gene -> drugs that target it
        for x, genes in self.T.items():
            for g in genes:
                self.targeting[g].add(x)

    def paths(self, d, X):
        """Number of distinct parent-edge paths from d up to X."""
        if d == X:
            return 1
        if (d, X) not in self._paths:
            self._paths[(d, X)] = sum(
                self.paths(p, X) for p in self.graph.successors(d)
                if X in self.ancestors[p]
            ) if d in self.graph else 0
        return self._paths[(d, X)]

    def rows_under(self, x, X):
        return sorted(m for m in self.I_by[x] if m in self.under[X])

    def poly(self, x, X):
        return any(self.paths(m, X) > 1 for m in self.rows_under(x, X))


def success(db, x, X, exclude=()):
    """x succeeds for some indication under X (rows of *exclude* left out)."""
    return any_(*[
        row(("I", x, m)) for m in db.rows_under(x, X) if m not in exclude
    ])


def m1(db, x, X):
    return [Unit(success(db, x, X))]


def approved_in(db, X, G):
    return sorted({x for m in db.under[X] for x in db.drugs_of[m]}
                  & db.approved & db.targeting[G])


def m2(db, X, G):
    return [Unit(all_(
        any_(*[success(db, x, X) for x in approved_in(db, X, G)]),
        gold.reliable_evidence(db, G, "AD"),
    ))]


def drugs_in(db, X):
    return sorted({x for m in db.under[X] for x in db.drugs_of[m]})


def m3(db, X):
    return [Unit(success(db, x, X)) for x in drugs_in(db, X)]


def m4(db, x, X, Y):
    return [Unit(success(db, x, X), given=success(db, x, Y))]


TEMPLATES = {"M1": m1, "M2": m2, "M3": m3, "M4": m4}


def candidates(db, template):
    drugs = sorted(db.I_by)
    if template == "M1":
        return [dict(x=x, X=X) for x in drugs
                for X in sorted({a for m in db.I_by[x]
                                 for a in db.ancestors[m]})
                if db.poly(x, X)]
    if template == "M2":
        genes = sorted(g for g in db.targeting if db.E_by[(g, "AD")])
        return [dict(X=X, G=G) for G in genes for X in sorted(db.under)
                if any(db.poly(x, X) for x in approved_in(db, X, G))]
    if template == "M3":
        return [dict(X=X) for X in sorted(db.under)
                if any(db.poly(x, X) for x in drugs_in(db, X))]
    out = []
    for x in drugs:
        heads = sorted(set(db.I_by[x]))
        As = sorted({a for m in heads for a in db.ancestors[m]})
        for X in As:
            if not db.poly(x, X):
                continue
            for Y in As:
                inter = set(db.rows_under(x, X)) & set(db.rows_under(x, Y))
                rest = set(db.rows_under(x, X)) - set(db.rows_under(x, Y))
                if (Y != X and X not in db.ancestors[Y]
                        and Y not in db.ancestors[X] and inter and rest):
                    out.append(dict(x=x, X=X, Y=Y))
    return out


def lineage_sizes_(db, template, params):
    us = TEMPLATES[template](db, **params)
    whole = set()
    for u in us:
        whole |= set(u.lineage())
    return len(whole), max((len(u.lineage()) for u in us), default=0)


def acceptable(db, template, params):
    whole, largest = lineage_sizes_(db, template, params)
    if template == "M3":
        if whole < 2 or largest > MAX_LINEAGE:
            return False
    elif not 2 <= whole <= MAX_LINEAGE:
        return False
    values = [exact(u, db) for u in TEMPLATES[template](db, **params)]
    inside = [1e-9 < v < 1 - 1e-9 for v in values]
    return any(inside) if template == "M3" else all(inside)


def text(template, params):
    return f"{TEXT[template].format(**params)} {UNCERTAINTY}"


def main(seed=SEED, out="questions_mesh.json", dst="gold_mesh.json"):
    db = MeshDB()
    rng = np.random.default_rng(seed)
    questions = []
    for template in TEXT:
        pool = candidates(db, template)
        kept = []
        for i in rng.permutation(len(pool)):
            if acceptable(db, template, pool[i]):
                kept.append(pool[i])
                if len(kept) == SCORED + DEV:
                    break
        print(f"{template}: {len(pool)} candidates, kept {len(kept)}",
              flush=True)
        for n, params in enumerate(kept):
            questions.append({
                "id": f"{template}-{n}", "level": template,
                "template": template, "params": params,
                "split": "scored" if n < SCORED else "dev",
                "question": text(template, params),
            })
    json.dump(questions, open(HERE / out, "w"), indent=1)
    res = {}
    for q in questions:
        us = TEMPLATES[q["template"]](db, **q["params"])
        whole, largest = lineage_sizes_(db, q["template"], q["params"])
        res[q["id"]] = {
            "gold": sum(exact(u, db) for u in us), "lineage": whole,
            "max_unit_lineage": largest,
        }
    rng = np.random.default_rng(5)
    for q in questions:
        est = se2 = 0.0
        for u in TEMPLATES[q["template"]](db, **q["params"]):
            e, s = monte_carlo(u, db, rng, n=200_000)
            est, se2 = est + e, se2 + s * s
        se = float(np.sqrt(se2))
        g = res[q["id"]]["gold"]
        res[q["id"]]["mc"] = {
            "estimate": est, "se": se,
            "ok": bool(abs(est - g) <= 3 * max(se, 1e-6)),
        }
    json.dump(res, open(HERE / dst, "w"), indent=1)
    bad = [k for k, v in res.items() if not v["mc"]["ok"]]
    print(f"{len(res)} golds; MC failures: {bad}")


if __name__ == "__main__":
    main()
