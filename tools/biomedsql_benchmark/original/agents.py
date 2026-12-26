"""The two arms: the same five tables, the same schema text, the same answer
sentence, the same model route, temperature, reply limit and step cap; no
guidance and no worked examples.

* **N** (NeuroLang): the repository's ``ReactAgent`` on ``nl_engine``,
  unchanged (its tools list_predicates, describe_predicate, search_values,
  check_query, run_query and final_answer, its system prompt and the syntax
  reference of the pinned NeuroLang), with the schema text as the engine's
  description and the answer sentence as its only guidance; no verification
  round, no rule comments. As ``probquery/datalog_agent.py`` (arm S2) without
  that arm's guidance.
* **S** (SQL on DuckDB): the loop of ``probquery/sql_agent.py`` (arm S1) on
  the five views of ``tables.py``, with its tool run_sql (at most 200 rows
  shown) and, as N, a tool final_answer(query): the query is run, a query
  that fails is rejected, an empty result must be confirmed by a second
  identical call (the wording of N's toolbox), and an accepted query ends the
  run.

The answer of both is the final query, run again in full; its rows are
scored by ``ex_score``. No accepted final answer within MAX_STEPS model
replies is no answer (EX 0); N's out-of-steps fallback (its last query that
gave rows) is recorded, not scored.

The model route is ``probquery/arms.py``'s (``PQ_MODEL``, ``PQ_BASE_URL``,
``PQ_API_KEY_ENV``, ``PQ_PROVIDER``): temperature 0 (none for Claude),
8,000 tokens per reply, 25 replies, the client's retries. Keys come from
the environment only.
"""

import sys
import threading
import time

from orig_common import BENCH
from tables import create_views, lock_statements, schema

sys.path.insert(0, str(BENCH / "probquery"))
from arms import (  # noqa: E402
    MAX_STEPS, QUERY_TIMEOUT, REQUEST_TIMEOUT, TEMPERATURE, openrouter_client,
    query_size, usage_of,
)

# The authors' rule 7 (handlers/react/react_sql_agent.py of
# NIH-CARD/biomedsql), in words that fit both languages.
ANSWER = (
    "Always include the UUID column of the rows in the result of your final "
    "query, except in questions that need counts per group."
)

ROLE_SQL = (
    "You answer questions about a database by querying it with SQL (DuckDB "
    "dialect) through the tool run_sql. Explore the tables as you need, then "
    "give your answer with the tool final_answer: the SQL query whose result "
    "answers the question."
)
MAX_ROWS = 200
# Memory of one query of N (the agent's and the final one), in MB.
QUERY_MEMORY_MB = 60000.0
MAX_OBSERVATION = 30000
TOOLS_SQL = [
    {"name": "run_sql",
     "description": "Run one read-only SQL query (DuckDB dialect) on the "
                    "database and return its result: the column names and "
                    f"at most {MAX_ROWS} rows, or the error.",
     "parameters": {"type": "object",
                    "properties": {"query": {"type": "string",
                                             "description": "A SELECT "
                                                            "statement."}},
                    "required": ["query"]}},
    {"name": "final_answer",
     "description": "Give your answer: the SQL query whose result answers "
                    "the question. It is run on the database; a query that "
                    "fails is rejected.",
     "parameters": {"type": "object",
                    "properties": {"query": {"type": "string",
                                             "description": "A SELECT "
                                                            "statement."}},
                    "required": ["query"]}},
]
NUDGE_SQL = "Call run_sql, or give your answer with final_answer."


def system_prompt_sql():
    return "\n\n".join([ROLE_SQL, "# Database\n" + schema(), ANSWER])


class Database:
    """A read-only DuckDB connection over the five views."""

    def __init__(self):
        import duckdb

        self.duckdb = duckdb
        # A query over the limit fails with an error (as a timeout does)
        # rather than bringing the job down.
        self.con = duckdb.connect(
            ":memory:", config={"threads": 4, "memory_limit": "24GB"})
        create_views(self.con)
        for statement in lock_statements():
            self.con.execute(statement)

    def execute(self, query, max_rows=None):
        """(columns, rows) of *query*, or the error text as a string."""
        try:
            statements = self.con.extract_statements(query)
        except self.duckdb.Error as e:
            return f"Error: {e}"
        if len(statements) != 1:
            return "Error: give exactly one SQL statement."
        if statements[0].type != self.duckdb.StatementType.SELECT:
            return "Error: the database is read-only; only SELECT queries run."
        timer = threading.Timer(QUERY_TIMEOUT, self.con.interrupt)
        timer.start()
        try:
            cursor = self.con.execute(query)
            columns = [d[0] for d in cursor.description]
            rows = (cursor.fetchall() if max_rows is None
                    else cursor.fetchmany(max_rows + 1))
        except self.duckdb.InterruptException:
            return f"Error: the query took more than {QUERY_TIMEOUT} s."
        except self.duckdb.Error as e:
            return f"Error: {e}"
        finally:
            timer.cancel()
        return columns, rows

    def run(self, query):
        """The result of *query* as the agent sees it."""
        out = self.execute(query, MAX_ROWS)
        if isinstance(out, str):
            return out
        columns, rows = out
        more = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]
        lines = ["\t".join(columns)]
        lines += ["\t".join(repr(v) if isinstance(v, float) else str(v)
                            for v in r) for r in rows]
        head = (f"More than {MAX_ROWS} rows; the first {MAX_ROWS}:"
                if more else f"{len(rows)} rows:")
        text = head + "\n" + "\n".join(lines)
        if len(text) > MAX_OBSERVATION:
            text = text[:MAX_OBSERVATION] + "\n[cut]"
        return text


class SqlArm:
    def __init__(self):
        self.db = Database()

    def run(self, question):
        from neurolang_apps.utils.llm.providers import LLMError

        _, client = openrouter_client()
        messages = [{"role": "system", "content": system_prompt_sql()},
                    {"role": "user", "content": question}]
        log, error, final = [], "", None
        confirmed_empty = set()
        tools = {"calls": 0, "failed": 0, "seconds": 0.0}
        t0 = time.time()
        steps = 0
        while steps < MAX_STEPS and final is None:
            steps += 1
            try:
                reply = client.complete(messages, TOOLS_SQL, TEMPERATURE)
            except LLMError as e:
                error = f"LLMError: {e}"
                break
            if not reply.tool_calls:
                messages.append({"role": "assistant", "content": reply.text})
                log.append({"step": steps, "text": reply.text})
                messages.append({"role": "user", "content": NUDGE_SQL})
                continue
            messages.append({"role": "assistant", "content": reply.text,
                             "tool_calls": reply.tool_calls})
            for call in reply.tool_calls:
                tools["calls"] += 1
                t1 = time.perf_counter()
                query = call.arguments.get("query", "")
                if call.name not in ("run_sql", "final_answer") or not query:
                    result = ("Error: the tools are run_sql(query) and "
                              "final_answer(query).")
                elif call.name == "run_sql":
                    result = self.db.run(query)
                else:
                    result, final = self.final_answer(query, confirmed_empty)
                tools["seconds"] += time.perf_counter() - t1
                if result.startswith(("Error:", "The answer is rejected")):
                    tools["failed"] += 1
                log.append({"step": steps, "text": reply.text,
                            "tool": call.name, "arguments": call.arguments,
                            "result": result[:2000]})
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "name": call.name, "content": result})
                if final is not None:
                    break
        rec = {"final_query": final, "error": error, "log": log}
        if final is None and not error:
            rec["error"] = f"no final answer after {MAX_STEPS} steps"
        if final is not None:
            t1 = time.perf_counter()
            out = self.db.execute(final)
            rec["evaluate_seconds"] = round(time.perf_counter() - t1, 2)
            if isinstance(out, str):
                rec["error"] = out
            else:
                rec["columns"], rec["rows"] = out[0], [list(r) for r in out[1]]
        tools["seconds"] = round(tools["seconds"], 2)
        rec.update(tools=tools, steps=len(client.calls),
                   query_size=query_size(final, sql=True),
                   usage=usage_of(client), seconds=round(time.time() - t0, 1))
        return rec

    def final_answer(self, query, confirmed_empty):
        """The observation of final_answer, and the query if accepted."""
        out = self.db.execute(query, 1)
        if isinstance(out, str):
            return (f"The answer is rejected: running the query fails:\n"
                    f"{out}\nCorrect it and call final_answer again."), None
        normalised = " ".join(query.split())
        if not out[1] and normalised not in confirmed_empty:
            confirmed_empty.add(normalised)
            return ("The query gives no rows. Check its constants and its "
                    "joins with run_sql; if no rows is the answer, call "
                    "final_answer again with the same query."), None
        return "Accepted.", query.strip()


def _instrumented_agent():
    """ReactAgent, its tool calls timed and their failures counted (as
    ``probquery/datalog_agent.py``)."""
    from neurolang_apps.utils.llm import agent as agent_module

    if not hasattr(agent_module, "_original_failed"):
        agent_module._original_failed = [False]
        for name in ("check_query", "run_preview"):
            original = getattr(agent_module, name)

            def wrapped(*args, _original=original, **kwargs):
                out = _original(*args, **kwargs)
                if not out.ok:
                    agent_module._original_failed[0] = True
                return out

            setattr(agent_module, name, wrapped)
    flag = agent_module._original_failed
    refused = ("Error:", "Wrong arguments", "Unknown tool",
               "The arguments are not")

    class Agent(agent_module.ReactAgent):
        tools = None

        def _call(self, result, toolbox, thought, name, arguments):
            flag[0] = False
            t0 = time.perf_counter()
            try:
                return super()._call(result, toolbox, thought, name,
                                     arguments)
            finally:
                self.tools["seconds"] += time.perf_counter() - t0
                self.tools["calls"] += 1
                observation = result.steps[-1].observation if (
                    result.steps and result.steps[-1].action == name
                ) else ""
                if flag[0] or observation.startswith(refused):
                    self.tools["failed"] += 1

    return Agent


class DatalogArm:
    def __init__(self):
        from neurolang_apps.utils.llm.config import AssistantConfig

        from nl_engine import build, columns

        self.nl = build()
        self.columns = columns()
        self.config = AssistantConfig(
            strategy="react", language="datalog", max_steps=MAX_STEPS,
            verify_rounds=0, comment_rules=False, temperature=TEMPERATURE,
            samples=1, timeout=REQUEST_TIMEOUT, query_timeout=QUERY_TIMEOUT,
            query_memory_mb=QUERY_MEMORY_MB,
        )

    def agent(self, provider, client):
        return _instrumented_agent()(
            self.nl, provider, self.config, "datalog", engine_name="",
            client=client, loaded=self.columns, examples=[],
            description=schema(), guidance=ANSWER,
        )

    def run(self, question):
        from neurolang_apps.utils.llm.agent import CallLimitError
        from neurolang_apps.utils.llm.providers import LLMError

        provider, client = openrouter_client()
        # The agent turns an error of the model's endpoint into its result's
        # error text; mark it, as S's errors are, so that run.py can tell an
        # outage (not the step cap, CallLimitError) from the agent's errors.
        endpoint_failed = []
        complete = client.complete

        def marked(*args, **kwargs):
            try:
                return complete(*args, **kwargs)
            except LLMError as e:
                if not isinstance(e, CallLimitError):
                    endpoint_failed.append(e)
                raise

        client.complete = marked
        agent = self.agent(provider, client)
        agent.tools = {"calls": 0, "failed": 0, "seconds": 0.0}
        t0 = time.time()
        rec = {"error": "", "final_query": None}
        try:
            res = agent.run(question)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            res = None
        if res is not None:
            rec.update(
                query=res.query, valid=res.valid,
                out_of_steps=res.out_of_steps, error=res.error,
                log=[{"thought": s.thought[:2000], "tool": s.action,
                      "arguments": s.arguments,
                      "result": s.observation[:2000]} for s in res.steps],
            )
            if res.valid and not res.out_of_steps:
                rec["final_query"] = res.query
                t1 = time.perf_counter()
                rec.update(self.evaluate(res.query))
                rec["evaluate_seconds"] = round(time.perf_counter() - t1, 2)
            elif res.out_of_steps:
                rec["error"] = f"no final answer after {MAX_STEPS} steps"
            elif endpoint_failed and res.error:
                rec["error"] = f"LLMError: {res.error}"
        agent.tools["seconds"] = round(agent.tools["seconds"], 2)
        rec.update(tools=agent.tools, steps=len(client.calls),
                   query_size=query_size(rec["final_query"]),
                   usage=usage_of(client), seconds=round(time.time() - t0, 1))
        return rec

    def evaluate(self, query):
        """The rows of the final query, run again in full, in a child
        process with the limits of the agent's own queries (QUERY_TIMEOUT
        seconds, QUERY_MEMORY_MB): a query stopped by either is no answer."""
        from neurolang_apps.utils.llm.validation import (
            QueryTimeout, QueryTooLarge, in_child,
        )

        from oracle_nl import rows_of

        def rows():
            with self.nl.scope:
                return [list(r) for r in rows_of(
                    self.nl.execute_datalog_program(query))]

        try:
            return {"rows": in_child(rows, QUERY_TIMEOUT, QUERY_MEMORY_MB)}
        except QueryTimeout:
            return {"error": "the final query timed out"}
        except QueryTooLarge:
            return {"error": "the final query took more than "
                             f"{QUERY_MEMORY_MB:.0f} MB"}
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {str(e)[:300]}"}
