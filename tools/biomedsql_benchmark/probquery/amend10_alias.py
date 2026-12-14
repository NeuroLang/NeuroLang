"""Post hoc readings added after the run of PROTOCOL.md, amendment 10 (S3 on
Qwen3.6-27B): the hand check of 20 answers and the alias-aware variant of the
declarative share. FLAGGED POST HOC: the dated pre-run note about the alias
was not written before the runs, so the registered classifier
(``classify_provsql.py``, ``amend10.py``) stays the primary reading.

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 python amend10_alias.py

Neither ``amend10.py`` nor ``classify_provsql.py`` is changed. The variant is
the one of ``amend14.py`` (reading 8b): the registered classifier reads any
word ``prob`` as the column ``prob``, so the alias ``AS prob`` makes a
declarative query hybrid; here ``AS prob`` is renamed ``AS p`` before the
registered classifier is called, and nothing else changes.
"""

import re

import numpy as np

import amend8
import amend10
import classify_provsql
from amend8 import load_set, paired
from amend9 import pair_levels

ALIAS = re.compile(r"(?i)\bas\s+prob\b")
HARD = {"P4", "P5", "P6", "P7"}
HAND_SEED = 20261202  # Amendment 10's seed for the hand check

# Classes assigned by hand, reading each question and final query, to the 20
# answers drawn below (seed 20261202, over the answered records of both cells,
# sorted by (cell, id)), before the script's classes for them were printed.
HAND = {("fresh", "P1a-0"): "declarative", ("fresh", "P1c-5"): "declarative",
        ("fresh", "P2b-4"): "declarative", ("fresh", "P3a-1"): "declarative",
        ("fresh", "P3a-3"): "declarative", ("fresh", "P3b-1"): "declarative",
        ("fresh", "P4d-1"): "declarative", ("fresh", "P5c-5"): "declarative",
        ("fresh", "P5d-0"): "declarative", ("fresh", "P7b-1"): "declarative",
        ("original", "P1a-1"): "declarative", ("original", "P1a-2"): "declarative",
        ("original", "P1c-1"): "declarative", ("original", "P3b-3"): "declarative",
        ("original", "P4b-0"): "declarative", ("original", "P4d-3"): "declarative",
        ("original", "P5c-0"): "declarative", ("original", "P5d-0"): "declarative",
        ("original", "P5d-3"): "declarative", ("original", "P7b-3"): "declarative"}


def alias_variant(recs, texts):
    out = {}
    for i, r in recs.items():
        v = dict(r)
        v["final_query"] = ALIAS.sub("AS p", r.get("final_query") or "")
        v["cls"] = classify_provsql.classify(v, texts[i])
        v["declarative"] = v["cls"] == "declarative"
        out[i] = v
    return out


def handcheck(s3):
    items = sorted((cell, i) for cell, recs in (("fresh", s3["fresh"]),
                                                ("original", s3["orig"]))
                   for i, r in recs.items() if r["answer"] is not None)
    idx = sorted(np.random.default_rng(HAND_SEED).choice(len(items), 20,
                                                         replace=False))
    drawn = [items[k] for k in idx]
    assert set(drawn) == set(HAND), "the draw differs from the recorded one"
    print(f"\nHand check of 20 answers (seed {HAND_SEED}, {len(items)} answered "
          "records of both cells): hand class vs classify_provsql.py")
    agree = 0
    for cell, i in drawn:
        r = s3["fresh" if cell == "fresh" else "orig"][i]
        ok = r["cls"] == HAND[(cell, i)]
        agree += ok
        print(f"  {cell} {i}: hand {HAND[(cell, i)]}, script {r['cls']}"
              f"{'' if ok else '  DISAGREE'} (alias 'AS prob': "
              f"{bool(ALIAS.search(r['final_query'] or ''))}; "
              f"{'correct' if r['correct'] else 'wrong'})")
    print(f"  agreement {agree}/20")


def main():
    rng = np.random.default_rng(5)
    s3 = {st: amend10.load_s3(st) for st in ("fresh", "orig")}
    dl = {(arm, st): amend8.load_cell(f"qwen36-27b-g-{arm}-{st}", st)
          for arm in ("q0", "qg") for st in ("fresh", "orig")}
    s2 = amend10.load_s2("qwen36-27b")
    handcheck(s3)
    print("\nPost hoc: declarative share with the alias 'AS prob' not counted as "
          "a read of the column prob (beside the registered one, never instead)")
    for st in ("fresh", "orig"):
        texts = {i: q["question"] for i, q in load_set(st)[0].items()}
        v = alias_variant(s3[st], texts)
        n = len(v)
        n_alias = sum(bool(ALIAS.search(r.get("final_query") or "")) for r in s3[st].values())
        print(f"\n S3 {st}: records with the alias {n_alias} of {n}; declarative "
              f"{sum(r['declarative'] for r in v.values())} "
              f"({sum(r['declarative'] for r in v.values()) / n:.0%}) against "
              f"{sum(r['declarative'] for r in s3[st].values())} registered")
        amend10.classes("S3 registered", s3[st])
        amend10.classes("S3 variant", v)
        for arm in ("qg", "q0"):
            print(f"  S3(variant) - {arm.upper()} {st}:", end="")
            paired(v, dl[(arm, st)], "declarative", rng, "declarative share")
            print(f"  S3(variant) - {arm.upper()} {st} P4-P7:", end="")
            pair_levels(v, dl[(arm, st)], "declarative", rng, HARD, "declarative share")
        if st == "orig":
            print("  S3(variant) - original S2:", end="")
            paired(v, s2, "declarative", rng, "declarative share")
            print("  S3(variant) - original S2 P4-P7:", end="")
            pair_levels(v, s2, "declarative", rng, HARD, "declarative share")
        # among the alias records: how many are hybrid under the registered rule
        reg_h = sum(1 for r in s3[st].values() if r["cls"] == "hybrid" and ALIAS.search(r.get("final_query") or ""))
        print(f"  alias records classed hybrid by the registered classifier: {reg_h}; "
              f"hybrids without the alias: "
              f"{sum(1 for r in s3[st].values() if r['cls'] == 'hybrid' and not ALIAS.search(r.get('final_query') or ''))}")
        correct_alias = sum(r["correct"] for r in s3[st].values() if ALIAS.search(r.get("final_query") or ""))
        print(f"  alias records correct: {correct_alias} of {n_alias}")


if __name__ == "__main__":
    main()
