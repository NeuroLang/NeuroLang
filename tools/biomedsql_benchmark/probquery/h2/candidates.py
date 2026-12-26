"""Every stored final program of the three arms, with whether its answer was right on the stored tables (no model call).

    python h2/candidates.py      # writes h2/candidates.json

The arms are SQL told to compute the answer in the query, ProvSQL and guided NeuroLang, on the scored questions of the
original, fresh and hard sets; the author is qwen-3.8-27b, and Sonnet 5.5 for the runs marked so. Level P1 (look up one
row) is left out: it has no one-clause error. A program that reads one of the five wide BiomedSQL tables is marked: the
altered databases do not hold them.
"""
import collections
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent
Q, S = "qwen38-27b-ilaas-", "sonnet55-anthropic-"
SETS = {
    "original": ("questions.json", "gold.json", {"sql": [Q + "a12-s1e-original/S1"], "provsql": [Q + "s3-original/S3"],
                                                 "neurolang": [Q + "qg-original/S2", Q + "qg-original-r/S2"]}),
    "fresh": ("questions_fresh.json", "gold_fresh.json",
              {"sql": [Q + "a12-s1e-fresh/S1"], "provsql": [Q + "s3-fresh/S3"],
               "neurolang": [Q + "qg-fresh/S2", Q + "a12-qg-fresh/S2"]}),
    "hard": ("questions_hard.json", "gold_hard.json",
             {"sql": [Q + f"a18-s1e{s}/S1" for s in ("", "-rep2", "-rep3")] + [S + "a18-s1e/S1"],
              "provsql": [Q + "a18-s3/S3", S + "a18-s3/S3"],
              "neurolang": [Q + f"a18-qg{s}/S2" for s in ("", "-rep2", "-rep3")] + [S + "a18-qg/S2"]}),
}
WIDE = re.compile(r"(?:from|join|,)\s+(smr|drug_indication|pd_gwas|ad_gwas|drug)\b|\b(smr|drug_indication|pd_gwas|ad_gwas|drug)\(", re.I)


def right(level, a, g):
    return a is not None and abs(a - g) <= (0.01 * abs(g) if level == "P7" else 1e-3)


def main():
    out = []
    for s, (qf, gf, arms) in SETS.items():
        gold = json.load(open(P / gf))
        qs = {q["id"]: {"set": s, "id": f"{s[0]}:{q['id']}", "template": q["template"], "params": q["params"],
                        "question": q["question"], "programs": {a: [] for a in arms}}
              for q in json.load(open(P / qf)) if q["split"] == "scored" and q["level"] != "P1"}
        for a, files in arms.items():
            for f in files:
                for r in map(json.loads, open(P / "results" / (f + ".jsonl"))):
                    if r.get("final_query") and r["id"] in qs:
                        qs[r["id"]]["programs"][a].append({
                            "run": f, "text": r["final_query"], "wide": bool(WIDE.search(r["final_query"])),
                            "answered": r["answer"] is not None,
                            "right": right(r["level"], r["answer"], gold[r["id"]]["gold"])})
        out += qs.values()
    json.dump(out, open(H / "candidates.json", "w"), indent=1)
    n = collections.Counter((a, p["right"], p["wide"]) for o in out for a, ps in o["programs"].items() for p in ps)
    print(len(out), "questions; programs by (arm, right, reads a wide table):", dict(n))


if __name__ == "__main__":
    main()
