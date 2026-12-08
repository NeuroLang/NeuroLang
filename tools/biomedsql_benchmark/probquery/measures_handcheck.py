"""The hand check of measures_code.py (amendment 11): per language, 20
programs drawn with seed 2026120211 (``measures_code.py --sample``), labelled
by reading the question and the program (M5 > 0? IS > 0?) against the
definitions of measures_code.py, before its counts were looked at; then
compared with the mechanical counts.

    uv run --no-sync --with duckdb --with radon python measures_handcheck.py

SQL: pooled Sonnet original S1 and Qwen3.6-27B original S1; Datalog: pooled
Sonnet original S2, Qwen3.6-27B original S2, Sonnet run B, Qwen Q0 original;
Python: pooled S4 dev runs of both models, run A and run B (original dev
questions). Output in results/measures_handcheck.txt.
"""

import json
import random

from amend8 import load_set
from measures_code import language, measure, program

SEED = 2026120211
POOLS = {
    "sql": ["results/S1.jsonl", "results/qwen36-27b/S1.jsonl"],
    "datalog": ["results/S2.jsonl", "results/qwen36-27b/S2.jsonl",
                "results/sonnet-guidance/S2.jsonl",
                "results/qwen36-27b-g-q0-orig/S2.jsonl"],
    "python": ["results/qwen38-27b-ilaas-s4a-original/dev/S4.jsonl",
               "results/qwen38-27b-ilaas-s4b-original/dev/S4.jsonl",
               "results/sonnet-s4a-original/dev/S4.jsonl",
               "results/sonnet-s4b-original/dev/S4.jsonl"],
}
# (M5 > 0, IS > 0) by hand, in the order of the draw.
HAND = {
    "sql": [(0, 0), (0, 1), (0, 1), (0, 0), (0, 1), (0, 0), (1, 1), (0, 0),
            (0, 1), (0, 0), (0, 0), (0, 1), (1, 1), (0, 1), (0, 0), (0, 0),
            (0, 1), (0, 1), (0, 0), (0, 1)],
    "datalog": [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 0),
                (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
                (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)],
    "python": [(1, 0), (0, 1), (0, 0), (1, 0), (1, 0), (1, 0), (1, 0),
               (1, 1), (1, 1), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0),
               (1, 0), (1, 0), (1, 0), (1, 0), (1, 1), (1, 1)],
}


def draw(lang):
    """The sample of ``measures_code.py --sample`` (same pool, same seed)."""
    pool = []
    for path in POOLS[lang]:
        for line in open(path):
            r = json.loads(line)
            if r.get("answer") is not None and program(r) and \
                    language(r) == lang:
                pool.append((path, r))
    random.Random(SEED).shuffle(pool)
    return pool[:20]


def main():
    questions, _ = load_set("orig")
    for lang, labels in HAND.items():
        if labels is None:
            continue
        agree = {"m5": 0, "is": 0}
        for k, ((path, r), (m5, is_)) in enumerate(zip(draw(lang), labels)):
            m = measure(r, questions[r["id"]]["question"])
            auto = (int(m["m5"] > 0), int(m["is"] > 0))
            agree["m5"] += auto[0] == m5
            agree["is"] += auto[1] == is_
            flag = "" if auto == (m5, is_) else "  <-- DISAGREE"
            print(f"{lang} {k:2d} {path} {r['id']}: hand M5>0 {m5} IS>0 "
                  f"{is_} | auto {auto[0]} {auto[1]} (m5 {m['m5']}, is "
                  f"{m['is_values']}){flag}")
        print(f"{lang}: agreement M5>0 {agree['m5']}/20, IS>0 "
              f"{agree['is']}/20\n")


if __name__ == "__main__":
    main()
