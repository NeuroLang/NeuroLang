"""The questions of Amendment 29, their reference answers and their outcomes. No model call.

    uv run --no-project --with pandas --with pyarrow python make29.py

Seed 29. Writes
  questions_n29.json   192 scored and 16 development questions, without any answer
  gold_n29.json        the reference, and the constants, all from the training studies
  OUTCOMES/outcomes_n29.npz   for each scored question and held-out study, the weight and the probability of the event
OUTCOMES is outside of this folder and of every engine folder, and is closed (mode 000) once written: n3_run.py and runs29.py
refuse to run while it can be read. No held-out activation enters the choice of a question; only the number of held-out
studies on a concept does.
"""
import json
import os

from events import *

HERE = Path(__file__).resolve().parent
OUTCOMES = HOME / "claude/calibration-a29-outcomes"
SEED, N_SCORED, N_DEV, N_CONST = 29, 24, 2, 200
WORDING = {
    "any": ["A study is selected at random from those about {c}. State the probability that the {a} is active in it, through one parcel or several.",
            "For a random study about {c}, what is the chance, as a decimal number, that the {a} has an active parcel?"],
    "either": ["A study is selected at random from those about {c}. State the probability that the {a} has an active parcel, or the {b} has one, or both have.",
               "For a random study about {c}, what is the chance, as a decimal number, that an active parcel lies in the {a} or in the {b}?"],
    "onlyfirst": ["A study is selected at random from those about {c}. State the probability that the {a} has an active parcel and the {b} has none.",
                  "For a random study about {c}, what is the chance, as a decimal number, that an active parcel lies in the {a} while no active parcel lies in the {b}?"],
    "given": ["A study is selected at random from those about {c}, and the {a} is found to have an active parcel. State the probability that the {b} has an active parcel too.",
              "A random study about {c} is seen to have an active parcel in the {a}. What is the chance, as a decimal number, that it also has one in the {b}?"],
    "reverse": ["A study is selected at random from all studies, and the {a} is found to have an active parcel. State the probability that this study is about {c}.",
                "A random study, whatever its topic, is seen to have an active parcel in the {a}. What is the chance, as a decimal number, that it is about {c}?"],
    "any-net": ["One study about {c} is taken by lot. Give its probability of having an active parcel anywhere in the {a}.",
                "Consider a study about {c} taken by lot: what probability should be given to activity in the {a}, meaning in at least one parcel of it?"],
    "both-net": ["One study about {c} is taken by lot. Give its probability of having active parcels in the {a} and in the {b} alike.",
                 "Consider a study about {c} taken by lot: what probability should be given to activity in both the {a} and the {b}, meaning in at least one parcel of each?"],
    "given-net": ["One study about {c} is taken by lot, and it turns out that the {a} has an active parcel in it. Give its probability of having one in the {b} as well.",
                  "Consider a study about {c} taken by lot and known to show activity in the {a}, meaning in at least one parcel of it: what probability should be given to activity in the {b}, meant in the same way?"],
}


def main():
    earlier = {(k["kind"], k["concept"], tuple(sorted(k["A"]))) for f in [PQ / f"gold_{q}.json" for q in ("n3", "n4", "n5", "n6")] + [HOME / "claude/calibration-a28/gold_n28.json"]
               for k in json.load(open(f)).values()}
    n = dict(zip(CONCEPTS, SPLIT["train"][1].sum(0)))
    scored = pool()
    dev = [c for c in CONCEPTS if n[c] >= 30 and c not in scored and c != "language"]
    rng = np.random.default_rng(SEED)
    drawn = [("scored", x) for x in draw(rng, N_SCORED, earlier=earlier)]
    drawn += [("dev", x) for x in draw(rng, N_DEV, cand=dev, min_cond=0, earlier=earlier)]
    # the constants of the baselines, of the arm with the base rate and of a missing answer: the training share without
    # the concept, over N_CONST other questions of each type
    other = draw(np.random.default_rng(SEED + 3000), N_CONST)
    const = {t: float(np.mean([x["free"] for x in other if x["type"] == t])) for t in TYPES}
    one = float(np.mean(list(const.values())))
    qs, gold, seen = [], {}, {}
    for split, x in drawn:
        t = x["type"]
        i = seen[t] = seen.get(t, -1) + 1
        qid = f"{t}-{i}"
        qs.append(dict(id=qid, level=t, template=f"V{i % 2}", split=split,
                       question=WORDING[t][i % 2].format(c=x["concept"], a=x["a"], b=x["b"])))
        gold[qid] = dict(gold=x["gold"], type=t, kind=x["kind"], concept=x["concept"], a=x["a"], b=x["b"], A=x["A"], B=x["B"],
                         n_train=int(n[x["concept"]]), free=x["free"], type_constant=const[t], one_constant=one)
    assert len({q["question"] for q in qs}) == len(qs)
    json.dump(qs, open(HERE / "questions_n29.json", "w"), indent=1)
    json.dump(gold, open(HERE / "gold_n29.json", "w"), indent=1)
    ids = [q["id"] for q in qs if q["split"] == "scored"]
    WQ = [wq("held", gold[i]["kind"], gold[i]["concept"], gold[i]["A"], gold[i]["B"]) for i in ids]
    OUTCOMES.mkdir(exist_ok=True)
    os.chmod(OUTCOMES, 0o700)
    np.savez_compressed(OUTCOMES / "outcomes_n29.npz", ids=np.array(ids), w=np.stack([w for w, _ in WQ]), q=np.stack([q for _, q in WQ]))
    os.chmod(OUTCOMES, 0)
    print(len(ids), "scored and", len(qs) - len(ids), "development questions;", len({gold[i]["concept"] for i in ids}), "scored concepts;",
          f"reference {min(k['gold'] for k in gold.values()):.3f} to {max(k['gold'] for k in gold.values()):.3f};",
          "constants", {t: round(v, 4) for t, v in const.items()}, f"one {one:.4f}")
    key = lambda x: (x["type"], x["concept"], x["a"], x["b"])
    trial = {key(x) for s, p in ((3029, 150),) for x in draw(np.random.default_rng(s), p)}
    print("scored questions also among those of power29.py:", sum(key(x) in trial for s, x in drawn if s == "scored"))


if __name__ == "__main__":
    main()
