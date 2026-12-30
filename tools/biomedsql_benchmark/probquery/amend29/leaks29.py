"""Amendment 29: what the prompts could give away of the questions, and the wordings of the questions. No model call.

    uv run --no-project --with pandas --with pyarrow python leaks29.py      # writes results/leaks29.txt; reads prompts/, after preflight29.py prompts and stub29.py

As amend27_leaks.py: 1 names of the dataset in the language part; 2 five words in a row of a question, or a reference
answer; 3 examples with the form of a question; 4 the questions that name a value of the tables' sample rows. Also: 5 the
prompts of the LLM alone; 6 the wordings against those of Amendments 23, 25, 26 and 27; 7 what the question file holds.
"""
import json
import re
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
PQ = Path.home() / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery"
T = Path.home() / "claude/n3/agent_tables"
qs, gold = json.load(open(H / "questions_n29.json")), json.load(open(H / "gold_n29.json"))
names = {str(v) for t, c in (("concept_of", "concept"), ("region_label", "name"), ("region_network", "network"))
         for v in pd.read_parquet(T / f"{t}.parquet")[c].dropna().unique()}
relations = {p.stem for p in T.glob("*.parquet")}
CHOICE = re.compile(r"\b(chosen|selected_study|drawn)\(")
out = ["# leaks29.py; no model call"]
words = lambda s: re.findall(r"[a-z0-9]+", s.lower())


def grams(s, n=5):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def constructs(s):
    return re.findall(r"(?:PROB|MARG|EXPECT|EXPECT_NORM|REL_RISK)\[[^\]]*\]", " ".join(s.split()))


def form(c):
    known = c.split("//")[-1]
    return "//" in c and bool(CHOICE.search(known)) and len(re.findall(r"\w+\(", known)) > 1


def named(text):
    low = f" {' '.join(words(text))} "
    return ", ".join(sorted(n for n in names | relations if f" {' '.join(words(n))} " in low)) or "none"


def second(part, text):
    same = sorted({x for q in qs for x in grams(q["question"]) & grams(text)})
    numbers = {float(x) for x in re.findall(r"\d+\.\d+", text)}
    answers = [i for i, k in gold.items() if any(abs(n - k["gold"]) < 1e-6 for n in numbers)]
    out.append(f"2. {part}: five words in a row of a question: {'; '.join(same) or 'none'}; reference answers: {', '.join(answers) or 'none'}")


sql, rest = (H / "prompts/agents.txt").read_text().split("### DATALOG REFERENCE\n")
language, dataset = rest.split("### GUIDANCE\n")
dataset += (H / "prompts/nl_description.txt").read_text()
out.append(f"1. names of the dataset in the language part: {named(language)}")
for part, text in (("SQL prompt", sql), ("language part", language), ("dataset part", dataset), ("whole NeuroLang prompt", (H / "prompts/nl.txt").read_text())):
    second(part, text)
for part, text in (("language part", language), ("dataset part", dataset)):
    out.append(f"3. {part}: {len(constructs(text))} constructs, with the form of a question: {'; '.join(c for c in constructs(text) if form(c)) or 'none'}")
rows = {v for t in ("schema_n3.txt", "schema_datalog_n3.txt") for v in re.findall(r"'([^']+)'", (PQ / t).read_text())} & names
for v in sorted(rows):
    ids = [q["id"] for q in qs if v.lower() in q["question"].lower()]
    out.append(f"4. sample row value '{v}': asked in {', '.join(ids) or 'no question'}")
for f in ("alone", "alonebase"):
    text = (H / f"prompts/{f}.txt").read_text()
    second(f"prompt {f}", text)
    out.append(f"5. prompt {f}: names of the dataset: {named(text)}; words of a database: "
               + (", ".join(sorted({"database", "table", "tables", "query", "row", "rows", "sql", "relation"} & set(words(text)))) or "none"))
near = [(t, i) for i, k in gold.items() for t in [k["type_constant"]] if abs(round(t, 3) - k["gold"]) < 5e-4]
out.append(f"5. questions whose reference equals the constant of their type to three decimals: {', '.join(i for _, i in near) or 'none'}")


def template(q):
    s = q["question"].lower()
    for n in sorted(names, key=len, reverse=True):
        s = s.replace(n.lower(), " x ")
    return re.sub(r"\d+", " x ", s)


old = {" ".join(words(template(q))) for s in ("n3", "n4", "n5", "n6") for q in json.load(open(PQ / f"questions_{s}.json"))}
new = {" ".join(words(template(q))) for q in qs}
longest = max((n for n in range(1, 30) if {x for o in old for x in grams(o, n)} & {x for w in new for x in grams(w, n)}), default=0)
shared = {x for o in old for x in grams(o, longest)} & {x for w in new for x in grams(w, longest)}
out.append(f"6. {len(new)} wordings, {len(new & old)} among the {len(old)} of the earlier amendments; longest run of words shared: {longest}: {'; '.join(sorted(shared))}")
a28 = {" ".join(words(template(q))) for q in json.load(open(H.parent / "calibration-a28/questions_n28.json"))}
out.append(f"6. {len(new & a28)} of the {len(new)} wordings are those of Amendment 28, on purpose: only the concepts and the regions are new")
out.append(f"7. fields of questions_n29.json: {', '.join(sorted({k for q in qs for k in q}))}; of gold_n29.json: {', '.join(sorted({k for q in gold.values() for k in q}))}")
(H / "results/leaks29.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
