"""What the text an arm receives could give away of the 546 questions. No
model call. The checks of ``probquery/amend25_leaks.py`` (written for
Amendment 25's questions), adapted to BiomedSQL:

    python leaks.py PROMPT [PROMPT ...]       # writes results/leaks.txt

1. the language-and-engine part (``results/prompts/N_syntax_reference.txt``,
   written by ``dump_prompts.py``) names no table or column of the dataset,
   as written and, as ``amend25_leaks.py`` does, in lower case word by word
   (for a whole prompt the count includes the relation listing, which is
   the dataset part);
2. no prompt has five words in a row of a question, a reference answer
   (the authors' prose answer) longer than four words, a gold UUID, or a
   decimal number that is a value of a gold result or of a reference
   answer;
3. no prompt holds a worked example (a question followed by its query);
4. the sample rows of the schema text, which both arms read: the questions
   that name one of their values.
"""

import re
import sys

from orig_common import RESULTS, TABLES, gold_rows, load_questions
from tables import schema


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def grams(s, n=5):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main(paths):
    import pyarrow.parquet as pq

    from orig_common import table_path

    qs = load_questions()
    columns = {c for n in TABLES for c in pq.read_schema(table_path(n)).names}
    dataset_names = set(TABLES) | set(TABLES.values()) | {
        c for c in columns if len(c) > 3}
    q_grams = {}
    for q in qs:
        for g in grams(q["question"]):
            q_grams.setdefault(g, q["uuid"])
    answers = [q["answer"] for q in qs if len(words(q["answer"])) > 4]
    uuids = {r.get("UUID") for q in qs for r in gold_rows(q)} - {None}
    gold_numbers = {round(float(x), 9) for q in qs for x in re.findall(
        r"-?\d+\.\d+", q["answer"])}
    for q in qs:
        for r in gold_rows(q):
            for v in r.values():
                try:
                    gold_numbers.add(round(float(v), 9))
                except (TypeError, ValueError):
                    pass
    sch = schema()
    lines = ["# Leak checks on the text the arms receive (leaks.py)"]
    for path in paths:
        text = open(path).read()
        # The schema text, also where a prompt re-wraps it (N's puts it on
        # one line): what is left is the rest of the prompt.
        rest = " ".join(text.split()).replace(" ".join(sch.split()), "")
        low = f" {' '.join(words(rest))} "
        named = sorted(n for n in dataset_names
                       if re.search(rf"\b{re.escape(n)}\b", rest)
                       or f" {' '.join(words(n))} " in low)
        numbers = sorted({x for x in re.findall(r"\d+\.\d+", rest)
                          if round(float(x), 9) in gold_numbers})
        shared = sorted({q_grams[g] for g in grams(text) & set(q_grams)})
        ans = sum(a in text for a in answers)
        uu = sorted(u for u in uuids if u in text)
        example = len(re.findall(r"(?im)^\s*(question|q):", text))
        lines += [f"## {path}",
                  f"1. dataset names outside the schema text: "
                  f"{named if named else 'none'}",
                  f"2. questions sharing five words in a row: {len(shared)} "
                  f"{shared[:20]}; reference answers: {ans}; gold UUIDs: "
                  f"{len(uu)} {uu[:10]}; decimal numbers of a gold result "
                  f"or answer: {numbers if numbers else 'none'}",
                  f"3. worked examples (lines 'Question:'): {example}"]
    sample = re.findall(r"e\.g\. \((.*)\)", sch)
    values = {v.strip(" '\"") for s in sample for v in s.split(", ")
              if len(v.strip(" '\"")) > 3 and not re.fullmatch(
                  r"[-0-9.e]+", v.strip(" '\""))}
    hit = sorted({q["uuid"] for q in qs for v in values
                  if v.lower() in q["question"].lower()})
    lines.append(f"4. questions naming a value of the schema's sample rows: "
                 f"{len(hit)} {hit[:20]}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "leaks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
