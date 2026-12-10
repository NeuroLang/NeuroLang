"""Arm S1X (PROTOCOL.md, Amendment 18): S1E with the strict harness of S3.

The model has the tool of S1 (``run_sql`` over DuckDB) and the prompt of S1E
(``PQ_SQL_RULES=explicit``), but its answer is not the number of its reply:
it is the last numeric cell of the one row that its last query without error
returns when the harness runs it again, as for ``provsql_agent.evaluate``.
No row, several rows, no number, an error or 25 steps is no answer. Only the
answer text of the prompt differs from S1E, and it is the text of S3
(``provsql_agent.ANSWER``, copied; ``check_strict_answer_text`` compares).

    uv run --no-sync --with duckdb python sql_strict_agent.py [--dev] [--ids A,B]

Results: ``results/<PQ_RESULTS_TAG>/[dev/]S1X.jsonl``, resumable.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from arms import (
    ANSWER_SQL, MAX_STEPS, SET, TEMPERATURE, openrouter_client, qfile,
    query_size, RESULTS_TAG, usage_of,
)
from sql_agent import MAX_ROWS, TOOL, Database, system_prompt as s1_prompt

HERE = Path(__file__).resolve().parent
MAX_LLM_ERRORS = 5

# The answer text of S3 (provsql_agent.ANSWER), byte for byte.
ANSWER_STRICT = (
    "Your answer is the last query you ran without error: when you are done, "
    "reply without a tool call. That query is run again and the last number "
    "of its one row is taken as your answer, so the last successful query "
    "must return exactly one row whose last numeric column is the number "
    "asked for."
)


def check_strict_answer_text():
    """True if ANSWER_STRICT is provsql_agent.ANSWER (read from its source)."""
    src = (HERE / "provsql_agent.py").read_text()
    m = re.search(r"^ANSWER = (\(.*?\n\))", src, re.S | re.M)
    return eval(m.group(1)) == ANSWER_STRICT


def system_prompt():
    """The prompt of S1E, its last paragraph (the S1 answer text) replaced."""
    text = s1_prompt()
    assert text.endswith(ANSWER_SQL)
    return text[:-len(ANSWER_SQL)] + ANSWER_STRICT


def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return text.strip().lower() not in ("nan", "inf", "-inf", "infinity")


def evaluate(db, query):
    """The answer of the final query: its one row's last number."""
    out = {}
    result = db.run(query)
    if result.startswith("Error:"):
        return {"error": "final query: " + result[:300]}
    lines = result.splitlines()
    n = int(lines[0].split()[0]) if lines[0][0].isdigit() else MAX_ROWS + 1
    out["rows"] = [l.split("\t") for l in lines[2:7]]
    out["n_rows"] = n
    if n != 1:
        out["error"] = f"{n} rows, not one"
        return out
    numbers = [v for v in lines[2].split("\t") if _is_number(v.strip())]
    if not numbers:
        out["error"] = "no number in the answer row"
        return out
    out["answer"] = float(numbers[-1])
    return out


def run(question, db):
    """Answer *question*: a record of the answer, steps, usage and log."""
    from neurolang_apps.utils.llm.providers import LLMError

    _, client = openrouter_client()
    messages = [{"role": "system", "content": system_prompt()},
                {"role": "user", "content": question}]
    log, error = [], ""
    tools = {"calls": 0, "failed": 0, "seconds": 0.0}
    final_query = None      # the last query that ran without error
    stopped = False
    t0 = time.time()
    steps = 0
    while steps < MAX_STEPS:
        steps += 1
        try:
            reply = client.complete(messages, [TOOL], TEMPERATURE)
        except LLMError as e:
            error = f"LLMError: {e}"
            break
        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.text})
            log.append({"step": steps, "text": reply.text})
            stopped = True
            break
        messages.append({"role": "assistant", "content": reply.text,
                         "tool_calls": reply.tool_calls})
        for call in reply.tool_calls:
            tools["calls"] += 1
            t1 = time.perf_counter()
            if call.name != "run_sql" or "query" not in call.arguments:
                result = "Error: the only tool is run_sql(query)."
            else:
                result = db.run(call.arguments["query"])
            tools["seconds"] += time.perf_counter() - t1
            if result.startswith("Error:"):
                tools["failed"] += 1
            else:
                final_query = call.arguments["query"]
            log.append({"step": steps, "text": reply.text,
                        "tool": call.name, "arguments": call.arguments,
                        "result": result[:2000]})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "name": call.name, "content": result})
    rec = {"answer": None, "final_query": final_query,
           "query_size": query_size(final_query, sql=True)}
    if not stopped and not error:
        error = f"no final reply after {MAX_STEPS} steps"
    if stopped and final_query:
        t1 = time.perf_counter()
        rec.update(evaluate(db, final_query))
        rec["evaluate_seconds"] = round(time.perf_counter() - t1, 2)
    elif stopped:
        error = "no query ran without error"
    if rec.get("error"):
        error = error or rec["error"]
    tools["seconds"] = round(tools["seconds"], 2)
    rec.update({"error": error, "steps": len(client.calls), "tools": tools,
                "usage": usage_of(client),
                "seconds": round(time.time() - t0, 1), "log": log})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()
    from heavy import heavy_turn

    assert os.environ.get("PQ_SQL_RULES") == "explicit", \
        "S1X is S1E: set PQ_SQL_RULES=explicit"
    assert check_strict_answer_text(), "ANSWER_STRICT differs from S3's"
    with heavy_turn("S1X run", enabled=not args.no_lock
                    and Path("/private/tmp").is_dir()):
        run_arm(args)


def run_arm(args):
    split = "dev" if args.dev else "scored"
    questions = [q for q in json.load(open(qfile("questions")))
                 if q["split"] == split]
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids.split(",")]
    gold = json.load(open(qfile("gold")))
    out_path = (HERE / "results" / RESULTS_TAG / ("dev" if args.dev else "")
                / "S1X.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = {json.loads(l)["id"] for l in open(out_path)} \
        if out_path.exists() else set()
    db, failures = Database(), 0
    with open(out_path, "a") as out:
        for q in questions:
            if q["id"] in seen:
                continue
            if failures >= MAX_LLM_ERRORS:
                print(f"{failures} LLM errors in a row: stopping")
                break
            rec = {"id": q["id"], "arm": "S1X", "level": q["level"],
                   "template": q["template"], "split": split,
                   "set": SET or "original"}
            rec.update(run(q["question"], db))
            failures = failures + 1 if rec["error"].startswith("LLMError") \
                else 0
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()
            print(f"S1X {q['id']}: answer {rec['answer']} gold "
                  f"{gold[q['id']]['gold']:.6f} steps {rec['steps']} "
                  f"{rec['seconds']}s {rec['error'][:80]}", flush=True)


if __name__ == "__main__":
    main()
