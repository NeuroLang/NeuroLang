"""Amendment 27: what the guidance could give away of the questions. No model call.

    PQ_N3_TABLES=T python amend27_leaks.py PROMPTS [PROMPTS ...]      # writes results/amend27_leaks.txt

PROMPTS are the files of ``n6/preflight_n6.py prompt``, with the parts ### SQL, ### DATALOG REFERENCE (the language and
its engine) and ### GUIDANCE (the dataset). Four checks:

1. the language part names no relation, concept, area or network of the dataset;
2. no part has five words in a row of a question, or a reference answer;
3. no example has the form of a question: in all twelve types something besides the choice of a study is known, so an
   example with a choice and another atom after its last // has that form;
4. the sample rows of the tables, which every arm reads: the questions that name one of their values.
"""
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
T = Path(os.environ["PQ_N3_TABLES"])
qs = json.load(open(H / "questions_n6.json"))
gold = json.load(open(H / "gold_n6.json"))
names = {str(v) for t, c in (("concept_of", "concept"), ("region_label", "name"), ("region_network", "network"))
         for v in pd.read_parquet(T / f"{t}.parquet")[c].dropna().unique()}
relations = {p.stem for p in T.glob("*.parquet")}
asked = {k[c] for k in gold.values() for c in ("concept", "concept2") if k.get(c)}
CHOICE = re.compile(r"\b(chosen|selected_study|drawn)\(")
out = ["# Written by amend27_leaks.py"]


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def grams(s, n=5):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def constructs(s):
    """The texts between the brackets of PROB, EXPECT, ..."""
    s = " ".join(s.split())
    return [m.group(0) for m in re.finditer(r"(?:PROB|MARG|EXPECT|EXPECT_NORM|REL_RISK)\[[^\]]*\]", s)]


def has_a_question_form(c):
    known = c.split("//")[-1]
    return "//" in c and bool(CHOICE.search(known)) and len(re.findall(r"\w+\(", known)) > 1


for f in sys.argv[1:]:
    sql, rest = open(f).read().split("### DATALOG REFERENCE\n")
    language, dataset = rest.split("### GUIDANCE\n")
    out.append(f"\n## {f}")
    low = f" {' '.join(words(language))} "
    hit = sorted(n for n in names | relations if f" {' '.join(words(n))} " in low)
    out.append(f"1. names of the dataset in the language part: {', '.join(hit) or 'none'}"
               f" (concepts asked about: {', '.join(sorted(set(hit) & asked)) or 'none'})")
    for part, text in (("SQL prompt", sql), ("language part", language), ("dataset part", dataset)):
        g = grams(text)
        same = sorted({x for q in qs for x in grams(q["question"]) & g})
        numbers = {float(x) for x in re.findall(r"\d+\.\d+", text)}
        answers = [i for i, k in gold.items() if any(abs(n - k["gold"]) < 1e-6 for n in numbers)]
        out.append(f"2. {part}: five words in a row of a question: {'; '.join(same) or 'none'}; "
                   f"reference answers: {', '.join(answers) or 'none'}")
    for part, text in (("language part", language), ("dataset part", dataset)):
        bad = [c for c in constructs(text) if has_a_question_form(c)]
        out.append(f"3. {part}: {len(constructs(text))} constructs, with the form of a question: {'; '.join(bad) or 'none'}")
rows = {v for t in ("schema_n3.txt", "schema_datalog_n3.txt") for v in re.findall(r"'([^']+)'", (H / t).read_text())} & names
for v in sorted(rows):
    ids = [q["id"] for q in qs if v.lower() in q["question"].lower()]
    out.append(("\n" if v == min(rows) else "") + f"4. sample row value '{v}': asked in {', '.join(ids) or 'no question'}")
(H / "results/amend27_leaks.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
