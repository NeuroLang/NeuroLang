"""Where the model calls of the S2 (Datalog) arm go: a breakdown of every
tool call of the answers' logs (exploratory, no model calls).

    python calls_taxonomy.py RESULTS.jsonl [RESULTS.jsonl ...]

For each run:
* calls per question (mean, median, share above 10, out of steps);
* the calls by tool, and the failed query calls by kind of error;
* search against confirmation: query calls before the first one whose
  result holds the final answer (to 1e-6), and after it;
* the questions with the most failed calls.
"""

import json
import re
import statistics
import sys
from collections import Counter

ERRORS = (
    ("plain query on a probabilistic relation", r"UnsupportedQueryError"),
    ("parse error", r"parse error"),
    ("internal error", r"Internal error"),
    ("lifting refused", r"NonLiftable|NotUnate|UnsupportedSolverError"),
    ("wrong number of columns", r"has \d+ columns, not \d+"),
    ("predicate not defined", r"has no facts or rules"),
    ("unbound variable", r"UnboundVariables"),
    ("translation to Datalog", r"Fol2DatalogTranslation"),
)
QUERY_TOOLS = ("run_query", "check_query")
NUMBER = re.compile(r"-?\d+\.\d+(?:e-?\d+)?|-?\d+")


def failed(result):
    return result.startswith("The query fails") or "Error" in result[:200]


def error_kind(result):
    for kind, pattern in ERRORS:
        if re.search(pattern, result):
            return kind
    return "other error"


def holds(result, answer):
    return answer is not None and any(
        abs(float(n) - answer) <= 1e-6 for n in NUMBER.findall(result)
    )


def breakdown(path):
    rows = [json.loads(line) for line in open(path)]
    calls = [len(r.get("log") or []) for r in rows]
    tools, errors = Counter(), Counter()
    search = confirm = 0
    worst = []
    for r in rows:
        log = r.get("log") or []
        queries = [e for e in log if e.get("tool") in QUERY_TOOLS]
        for e in log:
            tools[e.get("tool")] += 1
        n_failed = 0
        for e in queries:
            result = str(e.get("result", ""))
            if failed(result):
                errors[error_kind(result)] += 1
                n_failed += 1
        first = next(
            (k for k, e in enumerate(queries)
             if holds(str(e.get("result", "")), r.get("answer"))),
            None,
        )
        if first is not None:
            search += first + 1
            confirm += len(queries) - first - 1
        worst.append((n_failed, r["id"]))
    n = len(rows)
    print(f"== {path}: {n} questions")
    print(f"  calls per question: mean {sum(calls) / n:.1f}, median "
          f"{statistics.median(calls):.0f}, above 10: "
          f"{sum(c > 10 for c in calls)}, out of steps: "
          f"{sum(bool(r.get('out_of_steps')) for r in rows)}")
    print("  calls by tool: " + ", ".join(
        f"{t} {c / n:.2f}" for t, c in tools.most_common()))
    total = sum(errors.values())
    print(f"  failed query calls: {total / n:.2f} per question")
    for kind, c in errors.most_common():
        print(f"    {kind}: {c} ({c / n:.2f} per question)")
    print(f"  query calls up to the first holding the answer: {search / n:.2f}"
          f" per question; after it: {confirm / n:.2f}")
    print("  most failed calls: " + ", ".join(
        f"{i} {k}" for k, i in sorted(worst, reverse=True)[:6] if k))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        breakdown(path)
