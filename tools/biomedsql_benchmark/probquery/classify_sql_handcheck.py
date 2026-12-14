"""The hand check of classify_sql.py (amendment 9): 20 answers drawn with
seed 20261202 from the pooled old S1 runs (Qwen original, Sonnet original,
Sonnet dev). Prints each answer's question, final SQL, its result and answer
(``--show``) without the mechanical class; the hand labels are in
HAND_LABELS of the results file ``results/classify_sql_handcheck.txt``.

    uv run --no-sync --with duckdb python classify_sql_handcheck.py [--show | --compare LABELS.json]
"""
import json, random, sys
from pathlib import Path

import classify_sql
from sql_agent import Database

HERE = Path(__file__).resolve().parent
FILES = ["results/qwen36-27b/S1.jsonl", "results/S1.jsonl", "results/dev/S1.jsonl"]


def draw():
    pool = []
    for f in FILES:
        pool += [(f, json.loads(l)) for l in open(HERE / f)]
    pool = [(f, r) for f, r in pool if r["answer"] is not None]
    return random.Random(20261202).sample(pool, 20)


if __name__ == "__main__":
    db = Database()
    texts = classify_sql.question_texts()
    sample = draw()
    if sys.argv[1] == "--show":
        for k, (f, r) in enumerate(sample):
            print(f"=== {k} {f} {r['id']} answer {r['answer']}\nQ: {texts[r['id']]}\n"
                  f"SQL: {r['final_query']}\nRESULT: {db.run(r['final_query'])[:300]}")
    else:
        labels = json.load(open(sys.argv[2]))
        agree = 0
        for k, (f, r) in enumerate(sample):
            cls, detail = classify_sql.classify(r, texts[r["id"]], db)
            ok = cls == labels[k]
            agree += ok
            print(k, f, r["id"], "hand", labels[k], "| auto", cls, detail, "" if ok else "  <-- DISAGREE")
        print(f"agreement {agree}/20")
