"""Amendment 23: the tables the agents see, the questions and their reference answers. No model.

    uv run --no-sync --with networkx python make_n3.py --data DATA --tables T --out AGENT_TABLES

Agent tables, training studies only, Schaefer 400, definition ``half``: region_active(study, region, prob),
selected_study(study), concept_of(study, concept), region_label(region, name), region_network(region, network).
Questions: 8 types (programs_n3.KINDS), 8 scored and 2 development instances each, drawn with seed 23.
Concepts have at least 100 training and 20 held-out studies; development and scored concepts are disjoint.
Areas are the names of region_label with 2 to 20 parcels. A and B share no parcel and no name but the side.
Admissible: reference answer in [0.005, 0.98]. Two wordings per type, alternating.
Writes ../questions_n3.json, ../gold_n3.json (gold: training studies; heldout: the same quantity on the
held-out studies, never shown), ../schema_n3.txt, ../schema_datalog_n3.txt.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import programs_n3 as g

H = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H / "n2"))
sys.path.insert(0, str(H / "n2" / "n1"))
from build_n2 import regions_tables  # noqa: E402

N_SCORED, N_DEV = 8, 2
WORDING = {
    "one": ["What is the probability that a study about {c} activates parcel {a}?",
            "A study about {c} is picked at random. How likely is it that parcel {a} is active in it?"],
    "any": ["What is the probability that a study about {c} activates the {a}, that is, at least one of its parcels?",
            "A study about {c} is picked at random. How likely is it that at least one parcel of the {a} is active in it?"],
    "both": ["What is the probability that a study about {c} activates both the {a} and the {b}, each through at least one of its parcels?",
             "A study about {c} is picked at random. How likely is it that at least one parcel of the {a} and at least one parcel of the {b} are active in that same study?"],
    "onlyfirst": ["What is the probability that a study about {c} activates the {a} (at least one of its parcels) but no parcel of the {b}?",
                  "A study about {c} is picked at random. How likely is it that some parcel of the {a} is active in it while the {b} stays entirely inactive?"],
    "twoplus": ["What is the probability that a study about {c} activates at least two different parcels of the {a}?",
                "A study about {c} is picked at random. How likely is it that two or more parcels of the {a} are active in it?"],
    "expected": ["What is the expected number of parcels of the {a} that a study about {c} activates?",
                 "A study about {c} is picked at random. How many parcels of the {a} are active in it on average?"],
    "given": ["Among studies about {c}, if a study activates the {a} (at least one of its parcels), what is the probability that it also activates the {b} (at least one of its parcels)?",
              "A study about {c} is picked at random and at least one parcel of the {a} turns out to be active in it. How likely is it that at least one parcel of the {b} is active in it too?"],
    "reverse": ["If a study activates the {a} (at least one of its parcels), what is the probability that the study is about {c}?",
                "A study is picked at random among all studies and at least one parcel of the {a} turns out to be active in it. How likely is it that the study is about {c}?"],
}


def schema(tables, datalog):
    ex = {k: [tuple(r) for r in df.head(2).itertuples(index=False, name=None)] for k, df in tables.items()}
    n = len(tables["region_active"])
    ra = ("region_active(study, region): probabilistic facts: the brain region (parcel number, 1 to 400) is active in the study; "
          f"one fact per study and region with positive probability; {n:,} facts." if datalog else
          "region_active(study, region, prob): the brain region (parcel number, 1 to 400) is active in the study, with probability prob; "
          f"one row per study and region with positive probability; {n:,} rows.")
    if datalog:
        ex["region_active"] = [r[:2] for r in ex["region_active"]]
    text = {"region_active": ra,
            "selected_study": f"selected_study(study): the {len(tables['selected_study']):,} studies; one of them is chosen uniformly at random.",
            "concept_of": "concept_of(study, concept): the Cognitive Atlas concepts a study is about, by name (a study can have several).",
            "region_label": "region_label(region, name): the named brain area of a parcel (an area has several parcels; some parcels have no named area).",
            "region_network": "region_network(region, network): the network of each parcel (Schaefer 17 networks such as DefaultA, ContB)."}
    head = "The engine has five relations (columns in order):" if datalog else "The database has five tables (columns in order):"
    lines = [head]
    for k, t in text.items():
        lines += [f"- {t}"] + [f"    e.g. ({', '.join(repr(v) for v in r)}{',' if len(r) == 1 else ''})" for r in ex[k]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(a.tables / "tuples.parquet")
    t = t[t.half > 0].rename(columns={"half": "prob"})[["study", "region", "prob"]]
    st = pd.read_parquet(a.tables / "studies.parquet")
    con = pd.read_parquet(a.tables / "concept_of.parquet")
    net, lab, _ = regions_tables(a.data)
    net, lab = net[net.region <= 400], lab[lab.region <= 400]
    part = {}
    for name, held in (("train", False), ("held", True)):
        s = sorted(st[st.held == held].study)
        part[name] = (t[t.study.isin(set(s))], s, con[con.study.isin(set(s))])
    ft, tr, ct = part["train"]
    tables = {"region_active": ft.reset_index(drop=True), "selected_study": pd.DataFrame({"study": tr}),
              "concept_of": ct.reset_index(drop=True), "region_label": lab.reset_index(drop=True),
              "region_network": net.reset_index(drop=True)}
    for k, df in tables.items():
        df.to_parquet(a.out / f"{k}.parquet", index=False)
    (H / "schema_n3.txt").write_text(schema(tables, False))
    (H / "schema_datalog_n3.txt").write_text(schema(tables, True))

    n = {k: part[k][2].concept.value_counts() for k in part}
    pool = sorted(c for c in n["train"].index if n["train"][c] >= 100 and n["held"].get(c, 0) >= 20)
    rng = np.random.default_rng(23)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    cut = max(4, len(pool) // 5)
    concepts = {"dev": pool[:cut], "scored": pool[cut:]}
    area = lab.groupby("name").region.apply(lambda r: sorted(int(x) for x in r))
    area = {k: v for k, v in area.items() if 2 <= len(v) <= 20}
    names, strip = sorted(area), lambda x: x.split(" ", 1)[1]
    qs, gold, used = [], {}, set()
    for kind in g.KINDS:
        i = 0
        for split, want in (("scored", N_SCORED), ("dev", N_DEV)):
            got = 0
            while got < want:
                c = concepts[split][rng.integers(len(concepts[split]))]
                x, y = (names[k] for k in rng.choice(len(names), 2, replace=False))
                A, B, an = area[x], area[y], x
                if kind == "one":
                    an = int(rng.integers(1, 401)); A = [an]
                if strip(x) == strip(y) or (kind, c, an) in used:
                    continue
                v = g.closed_form(kind, ft, tr, ct, c, A, B)
                if not 0.005 <= v <= (0.98 if kind != "expected" else np.inf):
                    continue
                used.add((kind, c, an))
                two = kind in ("both", "onlyfirst", "given")
                qid = f"{kind}-{i}"
                qs.append(dict(id=qid, level=kind, template=f"W{i % 2}", split=split,
                               question=WORDING[kind][i % 2].format(c=c, a=an, b=y)))
                gold[qid] = dict(gold=v, heldout=g.closed_form(kind, *part["held"], c, A, B), kind=kind, concept=c,
                                 A=A, B=B if two else [], n_train=int(n["train"][c]), n_heldout=int(n["held"][c]))
                i += 1
                got += 1
    json.dump(qs, open(H / "questions_n3.json", "w"), indent=1)
    json.dump(gold, open(H / "gold_n3.json", "w"), indent=1)
    print(len(pool), "concepts;", len(names), "areas;", len(qs), "questions")
    for f in ("questions_n3.json", "gold_n3.json", "schema_n3.txt", "schema_datalog_n3.txt"):
        print(hashlib.sha256((H / f).read_bytes()).hexdigest(), f)


if __name__ == "__main__":
    main()
