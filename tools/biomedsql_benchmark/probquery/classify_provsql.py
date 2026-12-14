"""Classify each S3 (ProvSQL) final answer (PROTOCOL.md, amendment 10): the
counterpart of ``classify_queries.py`` for the Datalog arm, and the
complexity measures M1-M6 and computed / plugged-in / hidden shares of an
SQL arm's final query.

    uv run --no-sync --with sqlglot==30.36.0 python classify_provsql.py RESULTS.jsonl [...]

Declarativeness (``classify``), mechanical, on the record's ``final_query``:

* none: no answer;
* hand-coded: no ProvSQL probability function (``probability_evaluate``,
  ``expected``) in the final query, or a non-integer numeric literal that the
  question does not hold (a typed probability);
* hybrid: probability functions whose values are combined: more than one
  probability-function call, or the column ``prob`` read, or the answer
  column not the one call alone (possibly under ROUND / a cast / COALESCE /
  ABS and an alias), or a subquery's column with arithmetic or an aggregate
  in the outermost SELECT list (``_answer_is_call``, sqlglot);
* hand-grounded: otherwise declarative, but quoting a constant (a gene, a
  dataset...) that the question does not mention;
* declarative: one probability function answers the question, with no
  arithmetic on its value.

Measures of the final query (``measures``), defined in amendment 10 (the
paper's M1-M6 scripts were not available): M1 characters, M2 lines, M3
JOINs (keyword ``JOIN`` plus the extra tables of comma-separated FROM
lists), M4 sub-SELECTs (SELECTs after the first), M5 aggregate calls
(``arms._AGGREGATES``), M6 arithmetic operators outside string literals and
comments (``+ - * /``, ``power``, ``exp``, ``ln``, ``log``).

Shares (``share``): computed / plugged-in / hidden, the classes of
``classify_sql.classify`` renamed: self-contained = computed, typed constants
= plugged-in, not self-contained = hidden (the answer is not what the final
query returns), none.
"""

import json
import re
import sys
from collections import Counter

from arms import SET, _AGGREGATES, qfile
from classify_sql import NUMBER, literals

PROB_CALL = re.compile(r"\b(probability_evaluate|expected)\s*\(", re.I)
PROB_FUNCS = {"probability_evaluate", "expected"}


def _strip(sql):
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return sql


def _no_strings(sql):
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', sql)


def _answer_is_call(sql):
    """Whether the query's answer column is a probability-function call with
    no arithmetic on its value: the last item of the outermost SELECT is the
    call under at most ROUND / a cast / COALESCE / ABS / an alias, or a column
    of a subquery when the outermost SELECT list holds no arithmetic and no
    aggregate. Parsed with sqlglot (PostgreSQL dialect); a query it cannot
    parse is not declarative."""
    import sqlglot
    from sqlglot import exp

    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except Exception:  # noqa: BLE001
        return False
    top = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if top is None or not top.expressions:
        return False
    node = top.expressions[-1]
    while isinstance(node, (exp.Alias, exp.Round, exp.Cast, exp.Coalesce,
                            exp.Abs, exp.Paren)):
        node = node.this
    if isinstance(node, exp.Anonymous) and node.name.lower() in PROB_FUNCS:
        return True
    arith = (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Pow, exp.Exp, exp.Ln,
             exp.Log, exp.AggFunc)
    if isinstance(node, exp.Column):
        return not any(item.find(*arith) for item in top.expressions)
    return False


def literals_typed(sql, question):
    """Numeric literals of *sql* other than 0, 1 and the question's numbers
    (Amendment 9's rule for typed constants)."""
    allowed = {float(x) for x in NUMBER.findall(question)} | {0.0, 1.0}
    return [x for x in literals(_strip(sql)) if float(x) not in allowed]


def classify(record, question):
    if record.get("answer") is None:
        return "none"
    sql = _strip(record.get("final_query") or "")
    bare = _no_strings(sql)
    calls = list(PROB_CALL.finditer(bare))
    allowed = {float(x) for x in NUMBER.findall(question)} | {0.0, 1.0}
    typed = [x for x in literals(sql) if float(x) not in allowed
             and not float(x).is_integer()]
    if not calls or typed:
        return "hand-coded"
    if len(calls) > 1 or re.search(r"\bprob\b", bare, re.I):
        return "hybrid"
    if not _answer_is_call(sql):
        return "hybrid"
    quoted = re.findall(r"'([^']*)'", sql)
    if any(q.lower() not in question.lower() for q in quoted):
        return "hand-grounded"
    return "declarative"


ARITH = re.compile(r"(?<![<>!=])[+*/]|(?<![-\w])-(?!-)|\b(power|exp|ln|log)\s*\(",
                   re.I)


def measures(query):
    """M1-M6 of a final SQL query (None without one)."""
    if not query:
        return None
    sql = _no_strings(_strip(query)).strip()
    froms = re.findall(r"(?is)\bfrom\b(.*?)(?=\bwhere\b|\bgroup\b|\border\b|"
                       r"\bhaving\b|\blimit\b|\bunion\b|\)|$)", sql)
    commas = sum(f.count(",") for f in froms if "select" not in f.lower())
    return {
        "M1_chars": len(query.strip()),
        "M2_lines": len(query.strip().splitlines()),
        "M3_joins": len(re.findall(r"\bjoin\b", sql, re.I)) + commas,
        "M4_subselects": max(0, len(re.findall(r"\bselect\b", sql, re.I)) - 1),
        "M5_aggregates": len(_AGGREGATES.findall(sql)),
        "M6_arithmetic": len(ARITH.findall(sql)),
    }


SHARE = {"self-contained": "computed", "typed constants": "plugged-in",
         "not self-contained": "hidden", "none": "none"}


def questions():
    data = json.load(open(qfile("questions")))
    return {q["id"]: q["question"] for q in data}


def main(paths):
    texts = questions()
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        assert all(r.get("set", SET or "original") == (SET or "original")
                   for r in rows), f"{path}: records of another set"
        counts = Counter(classify(r, texts[r["id"]]) for r in rows)
        n = len(rows)
        print(f"{path}: {n} answers  " + "  ".join(
            f"{k} {counts[k]} ({counts[k] / n:.0%})"
            for k in ("declarative", "hand-grounded", "hybrid", "hand-coded", "none")))


if __name__ == "__main__":
    main(sys.argv[1:])
