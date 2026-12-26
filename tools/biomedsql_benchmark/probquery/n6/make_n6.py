"""Amendment 27: new questions on the tables of Amendment 23 (n3/make_n3.py), and their reference answers. No model.

    python make_n6.py --agent AGENT_TABLES

As n5/make_n5.py, with seed 27 and two other wordings per type. Few concepts are left that no earlier question used, so
all those with at least 30 training studies are taken; "language" is left out, a word that the guidance also uses. No type
asks again about a pair of a concept and a first area of Amendments 25 and 26. Development and scored concepts are disjoint. Areas,
networks and the admissible range are as in Amendment 25. Writes ../questions_n6.json and ../gold_n6.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H / "n5"))
import programs_n5 as g  # noqa: E402

N_SCORED, N_DEV, SEED, MIN_STUDIES = 8, 1, 27, 30
ANY, ONE = "one or more parcels of the {}", "some parcel of the {}"
WORDING = {
    "one": ["Pick a study on {c} uniformly at random. How probable is it that parcel {a} is active in it?",
            "Parcel {a}: how likely is a randomly picked study on {c} to have it active?"],
    "any": ["Pick a study on {c} uniformly at random. How probable is it that " + ANY.format("{a}") + " are active in it?",
            "How likely is a randomly picked study on {c} to have " + ONE.format("{a}") + " active?"],
    "both": ["Pick a study on {c} uniformly at random. How probable is it that it has " + ANY.format("{a}") + " active, and " + ANY.format("{b}") + " as well?",
             "How likely is a randomly picked study on {c} to have " + ONE.format("{a}") + " active and also " + ONE.format("{b}") + "?"],
    "onlyfirst": ["Pick a study on {c} uniformly at random. How probable is it that it has " + ANY.format("{a}") + " active and none of the {b}?",
                  "How likely is a randomly picked study on {c} to have " + ONE.format("{a}") + " active, with the {b} entirely inactive?"],
    "twoplus": ["Pick a study on {c} uniformly at random. How probable is it that two parcels of the {a}, or more, are active in it?",
                "How likely is a randomly picked study on {c} to have more than one parcel of the {a} active?"],
    "expected": ["Pick a study on {c} uniformly at random. What is the expected count of active parcels of the {a} in it?",
                 "How many parcels of the {a} does a randomly picked study on {c} have active, in expectation?"],
    "given": ["Pick a study on {c} uniformly at random, and suppose that " + ANY.format("{a}") + " are active in it. How probable is it that " + ANY.format("{b}") + " are active in it too?",
              "A randomly picked study on {c} turns out to have " + ONE.format("{a}") + " active. How likely is it to have " + ONE.format("{b}") + " active too?"],
    "reverse": ["Pick any study uniformly at random, and suppose that " + ANY.format("{a}") + " are active in it. How probable is it that the study is about {c}?",
                "A randomly picked study turns out to have " + ONE.format("{a}") + " active. How likely is it to be about {c}?"],
    "either": ["Pick a study on {c} uniformly at random. How probable is it that it has active parcels in the {a}, in the {b}, or in both?",
               "How likely is a randomly picked study on {c} to have " + ONE.format("{a}") + " or " + ONE.format("{b}") + " active, or both?"],
    "three": ["Pick a study on {c} uniformly at random. How probable is it that the {a}, the {b} and the {d} each have one or more parcels active in it?",
              "How likely is a randomly picked study on {c} to have active parcels in all of these: the {a}, the {b} and the {d}?"],
    "giventwo": ["Pick a study on {c} uniformly at random, and suppose that the {a} and the {b} each have one or more parcels active in it. How probable is it that " + ANY.format("{d}") + " are active in it too?",
                 "A randomly picked study on {c} turns out to have active parcels in the {a} and also in the {b}. How likely is it to have " + ONE.format("{d}") + " active too?"],
    "twoconcepts": ["Pick a study that is about {c} and also about {c2}, uniformly at random. How probable is it that " + ANY.format("{a}") + " are active in it?",
                    "Take the studies that are on {c} and on {c2} at once. How likely is a randomly picked one to have " + ONE.format("{a}") + " active?"],
}
SETS = {"both": 2, "onlyfirst": 2, "given": 2, "either": 2, "three": 3, "giventwo": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True)
    a = ap.parse_args()
    t = {n: pd.read_parquet(a.agent / f"{n}.parquet") for n in ("region_active", "selected_study", "concept_of", "region_label", "region_network")}
    facts, studies, con = t["region_active"], sorted(t["selected_study"].study), t["concept_of"]
    old = {"language"}
    earlier = {(k["kind"], k["concept"], tuple(k["A"])) for q in ("n4", "n5") for k in json.load(open(H / f"gold_{q}.json")).values()}
    n = con.concept.value_counts()
    pool = sorted(c for c in n.index if n[c] >= MIN_STUDIES and c not in old)
    rng = np.random.default_rng(SEED)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    cut = len(pool) // 5
    concepts = {"dev": pool[:cut], "scored": pool[cut:]}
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
                if (k > 1 and len({strip(x) for x in ns[:k]}) < k) or (kind, c, ns[0]) in used or (kind, c, tuple(S[0])) in earlier:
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
    json.dump(qs, open(H / "questions_n6.json", "w"), indent=1)
    json.dump(gold, open(H / "gold_n6.json", "w"), indent=1)
    print(len(pool), "concepts;", len(names), "areas;", len(nets), "networks;", len(qs), "questions")


if __name__ == "__main__":
    main()
