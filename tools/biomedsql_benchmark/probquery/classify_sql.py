"""Classify each S1 final answer by whether its final SQL can be checked
(PROTOCOL.md, amendment 9): the counterpart of ``classify_queries.py``.

    uv run --no-sync --with duckdb python classify_sql.py RESULTS.jsonl [...]

The final SQL is the record's ``final_query`` (the last query that ran
without error). Mechanically:

* none: no answer;
* not self-contained: re-executing the final SQL alone on the S1 database
  does not return the submitted answer (no final query, an error, not
  exactly one row, or no numeric cell of that row within the scoring
  tolerance of the answer: 1e-3, P7 1% of the cell), i.e. the answer was
  computed outside the query;
* typed constants: it returns the answer but holds a numeric literal other
  than 0, 1 and the numbers of the question text (a precomputed value);
* self-contained: it returns the answer and holds no such literal. A
  probability column read from a table is fine; a typed probability is not.

Comments and string literals are not read for numbers (a dataset named
'Brain_2' holds no numeric literal); a number is a literal only when not
part of an identifier. Typed constants are split, for information, into
those with a non-integer literal (a typed probability) and those with
integers only (e.g. ROUND(x, 4), LIMIT 5).
"""

import json
import re
import sys
from collections import Counter

from arms import SET, qfile

NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")


def question_texts():
    data = json.load(open(qfile("questions")))
    data = data if isinstance(data, list) else data["questions"]
    return {q["id"]: (q.get("text") or q.get("question") or "") for q in data}


def literals(sql):
    """The numeric literals of *sql*, outside comments and strings."""
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return NUMBER.findall(sql)


def _same(a, b):
    return abs(a - b) <= 1e-3 or abs(a - b) <= 0.01 * abs(b)


def returns(db, query, answer, level):
    """Whether the query, run alone, returns *answer*: (bool, why)."""
    result = db.run(query)
    if result.startswith("Error:"):
        return False, result[:80]
    lines = result.splitlines()
    if lines[0] != "1 rows:":
        return False, lines[0]
    for cell in lines[2].split("\t"):
        try:
            v = float(cell)
        except ValueError:
            continue
        ok = (abs(v - answer) <= 0.01 * abs(v)) if level == "P7" \
            else abs(v - answer) <= 1e-3
        if ok:
            return True, ""
    return False, "no cell equals the answer: " + lines[2][:80]


def classify(record, question, db):
    """(class, detail) of *record* (an S1 record), *question* its text."""
    if record.get("answer") is None:
        return "none", ""
    query = record.get("final_query")
    if not query:
        return "not self-contained", "no final query"
    ok, why = returns(db, query, record["answer"], record["level"])
    if not ok:
        return "not self-contained", why
    allowed = {float(x) for x in NUMBER.findall(question)} | {0.0, 1.0}
    typed = [x for x in literals(query) if float(x) not in allowed]
    if typed:
        kind = "non-integer" if any(
            not float(x).is_integer() for x in typed) else "integer"
        return "typed constants", f"{kind}: " + ",".join(typed[:6])
    return "self-contained", ""


CLASSES = ("self-contained", "typed constants", "not self-contained", "none")


def main(paths):
    from sql_agent import Database

    db = Database()
    texts = question_texts()
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        assert all(r.get("set", SET or "original") == (SET or "original")
                   for r in rows), f"{path}: records of another set"
        out = []
        for r in rows:
            cls, detail = classify(r, texts[r["id"]], db)
            out.append({"id": r["id"], "cls": cls, "detail": detail})
        counts = Counter(o["cls"] for o in out)
        n = len(rows)
        print(f"{path}: {n} answers  " + "  ".join(
            f"{k} {counts[k]} ({counts[k] / n:.0%})" for k in CLASSES))


if __name__ == "__main__":
    main(sys.argv[1:])
