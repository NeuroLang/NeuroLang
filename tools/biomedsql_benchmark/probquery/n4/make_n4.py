"""Draft amendment 25: new questions on the tables of Amendment 23 (n3/make_n3.py), and their reference answers. No model.

    uv run --no-sync python make_n4.py --agent AGENT_TABLES

Twelve types (programs_n4.KINDS), 8 scored and 2 development instances each, drawn with seed 25. None of the 22 concepts
of Amendment 23 is used; concepts have at least 60 training studies, development and scored ones are disjoint. A group of
parcels is a named area with 2 to 20 parcels, as before, or, in every other question on a single group, a network of
region_network, which Amendment 23 never asked about. Two new wordings per type, alternating. Admissible: reference
answer in [0.005, 0.98]. Writes ../questions_n4.json and ../gold_n4.json; the schemas are those of Amendment 23.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import programs_n4 as g

H = Path(__file__).resolve().parent.parent
N_SCORED, N_DEV, SEED, MIN_STUDIES = 8, 2, 25, 60
AN, SOME = "at least one parcel of the {}", "one or more parcels of the {}"
WORDING = {
    "one": ["Take a random study on {c}. What are the chances that parcel {a} is activated?",
            "How probable is activation of parcel {a} in a study on {c}?"],
    "any": ["Take a random study on {c}. What are the chances that it activates " + AN.format("{a}") + "?",
            "How probable is it that a study on {c} activates " + SOME.format("{a}") + "?"],
    "both": ["Take a random study on {c}. What are the chances that it activates " + AN.format("{a}") + " and, as well, " + AN.format("{b}") + "?",
             "How probable is it that one and the same study on {c} activates " + SOME.format("{a}") + " and " + SOME.format("{b}") + "?"],
    "onlyfirst": ["Take a random study on {c}. What are the chances that it activates " + AN.format("{a}") + " and none of the {b}?",
                  "How probable is it that a study on {c} activates " + SOME.format("{a}") + " without activating any parcel of the {b}?"],
    "twoplus": ["Take a random study on {c}. What are the chances that it activates two parcels of the {a} or more?",
                "How probable is it that a study on {c} activates more than one parcel of the {a}?"],
    "expected": ["Take a random study on {c}. How many parcels of the {a} should we expect it to activate?",
                 "What is the mean number of active parcels of the {a} per study on {c}?"],
    "given": ["Take a random study on {c} that activates " + AN.format("{a}") + ". What are the chances that it activates " + AN.format("{b}") + " too?",
              "Knowing that a random study on {c} activates " + SOME.format("{a}") + ", how probable is it that it activates " + SOME.format("{b}") + "?"],
    "reverse": ["A random study turns out to activate " + AN.format("{a}") + ". What are the chances that it is on {c}?",
                "How probable is it that a study is on {c}, knowing that it activates " + SOME.format("{a}") + "?"],
    "either": ["Take a random study on {c}. What are the chances that it activates " + AN.format("{a}") + " or " + AN.format("{b}") + " (or both)?",
               "How probable is it that a study on {c} activates the {a}, the {b} or the two of them, one active parcel being enough for each?"],
    "three": ["Take a random study on {c}. What are the chances that it activates at least one parcel of each of these three: the {a}, the {b} and the {d}?",
              "How probable is it that one and the same study on {c} activates the {a}, the {b} and the {d}, one active parcel being enough for each?"],
    "giventwo": ["Knowing that a random study on {c} activates at least one parcel of the {a} and at least one parcel of the {b}, how probable is it that it activates at least one parcel of the {d}?",
                 "A random study on {c} turns out to activate both the {a} and the {b}, one active parcel being enough for each. What are the chances that it activates the {d} too, through one parcel or more?"],
    "twoconcepts": ["Take a random study that is on both {c} and {c2}. What are the chances that it activates " + AN.format("{a}") + "?",
                    "How probable is it that a study on {c} which is also on {c2} activates " + SOME.format("{a}") + "?"],
}
SETS = {"both": 2, "onlyfirst": 2, "given": 2, "either": 2, "three": 3, "giventwo": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True)
    a = ap.parse_args()
    t = {n: pd.read_parquet(a.agent / f"{n}.parquet") for n in ("region_active", "selected_study", "concept_of", "region_label", "region_network")}
    facts, studies, con = t["region_active"], sorted(t["selected_study"].study), t["concept_of"]
    old = {k["concept"] for k in json.load(open(H / "gold_n3.json")).values()}
    n = con.concept.value_counts()
    pool = sorted(c for c in n.index if n[c] >= MIN_STUDIES and c not in old)
    rng = np.random.default_rng(SEED)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    cut = len(pool) // 5
    concepts = {"dev": pool[:cut], "scored": pool[cut:]}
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
                ns = [names[k] for k in rng.choice(len(names), 3, replace=False)]
                k = SETS.get(kind, 1)
                S = [area[x] for x in ns]
                if kind == "one":
                    ns[0] = int(rng.integers(1, 401)); S[0] = [ns[0]]
                elif k == 1 and i % 4 >= 2:         # both wordings with an area and with a network
                    ns[0] = nets[rng.integers(len(nets))]; S[0] = net[ns[0]]
                if (k > 1 and len({strip(x) for x in ns[:k]}) < k) or (kind, c, ns[0]) in used:
                    continue
                if kind == "twoconcepts" and len(of[c] & of[c2]) < 10:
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
                gold[qid] = dict(gold=v, kind=kind, concept=c, concept2=extra, A=S[0], B=S[1], D=S[2], n_train=int(n[c]))
                i += 1
                got += 1
    json.dump(qs, open(H / "questions_n4.json", "w"), indent=1)
    json.dump(gold, open(H / "gold_n4.json", "w"), indent=1)
    print(len(pool), "concepts;", len(names), "areas;", len(nets), "networks;", len(qs), "questions")


if __name__ == "__main__":
    main()
