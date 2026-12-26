"""Amendment 26: new questions on the tables of Amendment 23 (n3/make_n3.py), and their reference answers. No model.

    python make_n5.py --agent AGENT_TABLES

As n4/make_n4.py, with seed 26, two other wordings per type, and none of the concepts of Amendments 23 and 25.
Twelve types, 8 scored and 2 development instances each. Concepts have at least 30 training studies, instead of 60, since
few of those with 60 are left; "language" is left out, a word that the guidance also uses. Development and scored ones are
disjoint. Areas, networks and the admissible range are as in Amendment 25. The second concept of a question on two may be an earlier one. Writes ../questions_n5.json and ../gold_n5.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import programs_n5 as g

H = Path(__file__).resolve().parent.parent
N_SCORED, N_DEV, SEED, MIN_STUDIES = 8, 2, 26, 30
ANY, ONE = "at least one parcel of the {}", "a parcel or more of the {}"
WORDING = {
    "one": ["We draw a study on {c} at random. With what probability is parcel {a} active in it?",
            "Give the probability that a study on {c}, drawn at random, activates parcel {a}."],
    "any": ["We draw a study on {c} at random. With what probability is " + ANY.format("{a}") + " active in it?",
            "Give the probability that a study on {c}, drawn at random, activates " + ONE.format("{a}") + "."],
    "both": ["We draw a study on {c} at random. With what probability are both areas active in it, the {a} and the {b}? An area is active when at least one of its parcels is.",
             "Give the probability that a study on {c}, drawn at random, activates " + ONE.format("{a}") + " together with " + ONE.format("{b}") + "."],
    "onlyfirst": ["We draw a study on {c} at random. With what probability is " + ANY.format("{a}") + " active in it while every parcel of the {b} is inactive?",
                  "Give the probability that a study on {c}, drawn at random, activates " + ONE.format("{a}") + " but not a single parcel of the {b}."],
    "twoplus": ["We draw a study on {c} at random. With what probability are at least two different parcels of the {a} active in it?",
                "Give the probability that a study on {c}, drawn at random, activates two or more parcels of the {a}."],
    "expected": ["We draw a study on {c} at random. On average, how many parcels of the {a} are active in it?",
                 "Give the average number of parcels of the {a} that a study on {c}, drawn at random, activates."],
    "given": ["We draw a study on {c} at random and see " + ANY.format("{a}") + " active in it. With what probability is " + ANY.format("{b}") + " active in it as well?",
              "Give the probability that a study on {c}, drawn at random and found to activate " + ONE.format("{a}") + ", also activates " + ONE.format("{b}") + "."],
    "reverse": ["We draw a study at random and see " + ANY.format("{a}") + " active in it. With what probability is the study on {c}?",
                "Give the probability that a study, drawn at random and found to activate " + ONE.format("{a}") + ", is on {c}."],
    "either": ["We draw a study on {c} at random. With what probability is " + ANY.format("{a}") + ", or " + ANY.format("{b}") + ", active in it? Both may be.",
               "Give the probability that a study on {c}, drawn at random, activates one parcel or more in the {a} and the {b} taken together."],
    "three": ["We draw a study on {c} at random. With what probability are all three areas active in it, the {a}, the {b} and the {d}? An area is active when at least one of its parcels is.",
              "Give the probability that a study on {c}, drawn at random, activates " + ONE.format("{a}") + ", " + ONE.format("{b}") + " and " + ONE.format("{d}") + ", all in that same study."],
    "giventwo": ["We draw a study on {c} at random and see " + ANY.format("{a}") + " and " + ANY.format("{b}") + " active in it. With what probability is " + ANY.format("{d}") + " active in it as well?",
                 "Give the probability that a study on {c}, drawn at random and found to activate both " + ONE.format("{a}") + " and " + ONE.format("{b}") + ", also activates " + ONE.format("{d}") + "."],
    "twoconcepts": ["We draw at random a study that is on {c} and on {c2}. With what probability is " + ANY.format("{a}") + " active in it?",
                    "Among the studies on both {c} and {c2}, give the probability that one drawn at random activates " + ONE.format("{a}") + "."],
}
SETS = {"both": 2, "onlyfirst": 2, "given": 2, "either": 2, "three": 3, "giventwo": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True)
    a = ap.parse_args()
    t = {n: pd.read_parquet(a.agent / f"{n}.parquet") for n in ("region_active", "selected_study", "concept_of", "region_label", "region_network")}
    facts, studies, con = t["region_active"], sorted(t["selected_study"].study), t["concept_of"]
    old = {k.get(c) for s in ("n3", "n4") for k in json.load(open(H / f"gold_{s}.json")).values() for c in ("concept", "concept2")} | {"language"}
    n = con.concept.value_counts()
    pool = sorted(c for c in n.index if n[c] >= MIN_STUDIES and c not in old)
    rng = np.random.default_rng(SEED)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    cut = len(pool) // 5
    concepts = {"dev": pool[:cut], "scored": pool[cut:]}
    # the second concept of twoconcepts may be one of the earlier amendments: the new ones share too few studies
    second = {"dev": sorted(set(n.index[n >= MIN_STUDIES]) - {"language"} - set(concepts["scored"])),
              "scored": sorted(set(n.index[n >= MIN_STUDIES]) - {"language"} - set(concepts["dev"]))}
    of = {c: set(v) for c, v in con.groupby("concept").study}
    group = lambda df, col: {k: sorted(map(int, v)) for k, v in df.groupby(col).region}
    area = {k: v for k, v in group(t["region_label"], "name").items() if 2 <= len(v) <= 20}
    net = {f"{k} network": v for k, v in group(t["region_network"], "network").items()}
    names, nets, strip = sorted(area), sorted(net), lambda x: x.split(" ", 1)[1]
    qs, gold, used = [], {}, set()
    for kind in g.KINDS:
        i = 0
        for split, want in (("scored", N_SCORED), ("dev", N_DEV)):
            got = 0
            while got < want:
                c, c2 = (concepts[split][k] for k in rng.choice(len(concepts[split]), 2, replace=False))
                if kind == "twoconcepts":
                    c2 = second[split][rng.integers(len(second[split]))]
                ns = [names[k] for k in rng.choice(len(names), 3, replace=False)]
                k = SETS.get(kind, 1)
                S = [area[x] for x in ns]
                if kind == "one":
                    ns[0] = int(rng.integers(1, 401)); S[0] = [ns[0]]
                elif k == 1 and i % 4 >= 2:         # both wordings with an area and with a network
                    ns[0] = nets[rng.integers(len(nets))]; S[0] = net[ns[0]]
                if (k > 1 and len({strip(x) for x in ns[:k]}) < k) or (kind, c, ns[0]) in used:
                    continue
                if kind == "twoconcepts" and (c2 == c or len(of[c] & of[c2]) < 10):
                    continue
                S = S[:k] + [[]] * (3 - k)
                extra = c2 if kind == "twoconcepts" else None
                v = g.closed_form(kind, facts, studies, con, c, *S, extra)
                if not 0.005 <= v <= (np.inf if kind == "expected" else 0.98):
                    continue
                used.add((kind, c, ns[0]))
                qid = f"{kind}-n{i}"
                qs.append(dict(id=qid, level=kind, template=f"V{i % 2}", split=split,
                               question=WORDING[kind][i % 2].format(c=c, c2=c2, a=ns[0], b=ns[1], d=ns[2])))
                gold[qid] = dict(gold=v, kind=kind, concept=c, concept2=extra, A=S[0], B=S[1], D=S[2], n_train=len(of[c] & of[c2]) if extra else int(n[c]))
                i += 1
                got += 1
    json.dump(qs, open(H / "questions_n5.json", "w"), indent=1)
    json.dump(gold, open(H / "gold_n5.json", "w"), indent=1)
    print(len(pool), "concepts;", len(names), "areas;", len(nets), "networks;", len(qs), "questions")


if __name__ == "__main__":
    main()
