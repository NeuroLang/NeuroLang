"""Arm S3 (PROTOCOL.md, amendment 10): one tool, run_sql, over PostgreSQL with
the ProvSQL extension (a probabilistic SQL).

A copy of ``sql_agent.py`` (arm S1) on another database. The twelve tables of
``arms.table_files()`` are loaded into a PostgreSQL server started for the
job on the client's node (``../scaling/provsql_server.py``): the five
BiomedSQL tables as S1 sees them (missing text '', booleans the text
'True'/'False'), the seven tables of ``data/``; column names in lower case
(PostgreSQL folds unquoted names). The four uncertain tables carry ProvSQL
provenance (``add_provenance``) and each row's token has the probability of
its column ``prob`` (``set_prob``); the column stays, as in S1. The server is
built once into a template directory (``build_template``) and copied to the
node's disk by each job.

The tool runs one read-only query: a single SELECT / WITH statement in a
READ ONLY transaction, as the role ``agent``, which may not execute the
ProvSQL functions that change provenance or probabilities (``MUTATORS``),
with ``statement_timeout`` 300 s; at most 200 rows are shown. After every
question the harness checks that the probabilities are unchanged.

**The answer is the final query run again by the harness** (amendment 10, the
strict harness of the Datalog arm): the last query that ran without error,
re-executed after the agent stopped; it must return one row, whose last
numeric value is the answer. The reply's text (an ``ANSWER:`` line) is
ignored. A step is one reply of the model; at most 25.
"""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from arms import (
    MAX_STEPS, MESH, MESH_TABLE, QUERY_TIMEOUT, TEMPERATURE, UNCERTAINTY,
    biomedsql_tables,
    openrouter_client, query_size, schema, table_files, usage_of,
)
from build_tables import UNCERTAIN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scaling"))
import provsql_server  # noqa: E402

MAX_ROWS = 200
MAX_OBSERVATION = 30000     # characters of a tool result
TEMPLATE = Path(os.environ.get(
    "PQ_PROVSQL_TEMPLATE", "/scratch/dwasserm/nl_provsql/agentdb"))
# ProvSQL functions that change provenance or probabilities: not for the agent.
MUTATORS = (
    "set_prob", "add_provenance", "remove_provenance", "repair_key",
    "create_provenance_mapping", "create_provenance_mapping_view",
    "set_table_info", "set_ancestors", "remove_table_info",
    "reset_constants_cache", "prob_cache_reset",
)

ROLE = (
    "You answer questions about a database by querying it with SQL "
    "(PostgreSQL 18 with the ProvSQL extension, a probabilistic SQL) through "
    "the tool run_sql. You have no other tool: no Python and no calculator; "
    "compute with SQL. Explore the tables as you need."
)

# The probability functions of ProvSQL 1.14.0, from its documentation
# (doc/source/user/probabilities.rst, conditioning.rst, tutorial.rst).
PROVSQL = """\
The four uncertain tables carry ProvSQL provenance: each row has a \
provenance token, the event that the row holds, whose probability is the \
row's prob. In a query over these tables, provenance() is the token of the \
current output row: ProvSQL combines the tokens of the rows a result comes \
from (a join is the conjunction of its rows' events; GROUP BY, DISTINCT and \
UNION the disjunction of the rows they merge; EXCEPT is "and not"). Its \
functions:
- probability_evaluate(provenance()) is the exact probability of the output \
row's event, e.g. SELECT gene, probability_evaluate(provenance()) FROM \
test_evidence WHERE disease = 'PD' GROUP BY gene is, per gene, the \
probability that it has PD evidence in some dataset.
- A conditional probability P(A | B) is probability_evaluate(a | b) (or \
probability_evaluate(cond(a, b))), where a and b are the tokens of the \
events A and B, e.g. FROM (SELECT (SELECT provenance() FROM (SELECT DISTINCT \
1 FROM ...) x) AS a, (SELECT provenance() FROM (SELECT DISTINCT 1 FROM ...) \
y) AS b) e. The overlap of A and B is taken into account.
- expected(COUNT(*)) and expected(SUM(x)) are the expected values of an \
aggregate over the possible worlds, e.g. SELECT expected(COUNT(*)) FROM \
(SELECT DISTINCT drug FROM ...) d is the expected number of drugs.
Tables without provenance (the certain ones) are plain data. A result \
over the uncertain tables has an extra last column provsql (its token), and \
an aggregate over them is shown as 'value (*)'."""

# Amendment 10: the Datalog arm's run B guidance, translated.
RULES = """\
Write the whole question as one SQL query that returns the answer: put \
every condition, join and quantifier of the question in it, and let ProvSQL \
compute the probability, with probability_evaluate (with | for 'given' or \
'conditional on') or expected for an expected value. Never compute a \
probability by arithmetic on probabilities or on the column prob (no \
products, complements, sums or ratios of probabilities), and never type in \
a probability, a number or an entity you read in an earlier result: if a \
query fails, rewrite the query, not the arithmetic."""

ANSWER = (
    "Your answer is the last query you ran without error: when you are done, "
    "reply without a tool call. That query is run again and the last number "
    "of its one row is taken as your answer, so the last successful query "
    "must return exactly one row whose last numeric column is the number "
    "asked for."
)

TOOL = {
    "name": "run_sql",
    "description": "Run one read-only SQL query (PostgreSQL with ProvSQL) "
                   f"on the database and return its result: the column "
                   f"names and at most {MAX_ROWS} rows, or the error.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string",
                                 "description": "A SELECT statement."}},
        "required": ["query"],
    },
}


def system_prompt():
    return "\n\n".join([
        ROLE, "# Database\n" + schema(), "# Uncertainty\n" + UNCERTAINTY,
        "# Probabilities in ProvSQL\n" + PROVSQL, "# Rules\n" + RULES,
        ANSWER,
    ])


# ---------------------------------------------------------------- the server
def _copy_table(conn, name, path, big):
    """A parquet table into PostgreSQL as S1's DuckDB view shows it: in the
    five BiomedSQL tables missing text is '' and booleans the text
    'True' / 'False'; missing numbers are NULL; column types from the
    parquet schema; column names in lower case."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    cols, kinds = [], []
    for field in table.schema:
        t = field.type
        if pa.types.is_boolean(t):
            kind = "text" if name in big else "boolean"
        elif pa.types.is_integer(t):
            kind = "bigint"
        elif pa.types.is_floating(t):
            kind = "double precision"
        else:
            kind = "text"
        cols.append(f"{field.name.lower()} {kind}")
        kinds.append((kind, pa.types.is_boolean(t)))
    conn.execute(f"CREATE TABLE {name} ({', '.join(cols)})")

    def value(v, kind, boolean):
        if name in big and boolean:
            return "" if v is None else str(v)
        if name in big and kind == "text":
            return "" if v is None else v
        return v

    with conn.cursor().copy(f"COPY {name} FROM STDIN") as cp:
        for batch in table.to_batches(max_chunksize=100_000):
            columns = [c.to_pylist() for c in batch.columns]
            for row in zip(*columns):
                cp.write_row([value(v, k, b) for v, (k, b) in zip(row, kinds)])


def build_template(directory=TEMPLATE):
    """Load the twelve tables once into a stopped server's data directory."""
    server = provsql_server.Server()
    try:
        with server.connect() as conn:
            big = biomedsql_tables()
            for name, path in table_files().items():
                _copy_table(conn, name, path, big)
                if name in UNCERTAIN:
                    conn.execute(f"SELECT add_provenance('{name}')")
                    conn.execute(f"DO $$BEGIN PERFORM set_prob(provenance(), "
                                 f"prob) FROM {name}; END$$")
                conn.execute(f"ANALYZE {name}")
                print(name, flush=True)
            conn.execute("CREATE ROLE agent LOGIN")
            conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent")
            conn.execute("GRANT USAGE ON SCHEMA provsql TO agent")
            # ProvSQL reads its own tables (tool registry...) as the caller
            conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA provsql TO agent")
            for f in mutators(conn):
                conn.execute(f"REVOKE EXECUTE ON FUNCTION {f} FROM PUBLIC")
            conn.execute("ALTER ROLE agent SET default_transaction_read_only = on")
            conn.execute(f"ALTER ROLE agent SET statement_timeout = '{QUERY_TIMEOUT}s'")
            conn.execute("ALTER ROLE agent SET provsql.rv_mc_samples = 0")
        server.proc.send_signal(2)
        server.proc.wait()
        if directory.exists():
            shutil.rmtree(directory)
        shutil.copytree(server.data, directory, symlinks=True)
    finally:
        server.stop()


def build_mesh_template(base, directory=TEMPLATE):
    """Amendment 16: the MeSH table of ``PQ_MESH`` (``mesh_parent`` for E,
    ``mesh_ancestor`` for C) added, as an untracked deterministic table loaded
    like the other seven, to a copy of the finished template *base*, written
    to *directory*; *base* is not modified."""
    assert MESH and Path(base) != Path(directory)
    name = MESH_TABLE[MESH]
    server = provsql_server.Server.from_data(base)
    try:
        with server.connect() as conn:
            _copy_table(conn, name, table_files()[name], biomedsql_tables())
            conn.execute(f"ANALYZE {name}")
            conn.execute(f"GRANT SELECT ON {name} TO agent")
            print(name, flush=True)
        server.proc.send_signal(2)
        server.proc.wait()
        if Path(directory).exists():
            shutil.rmtree(directory)
        shutil.copytree(server.data, directory, symlinks=True)
    finally:
        server.stop()


def mutators(conn):
    rows = conn.execute(
        "SELECT p.oid::regprocedure::text FROM pg_proc p JOIN pg_namespace n "
        "ON n.oid = p.pronamespace WHERE n.nspname = 'provsql' AND "
        "p.proname = ANY(%s)", (list(MUTATORS),)).fetchall()
    return [r[0] for r in rows]


class Database:
    """The template copied to the node's disk, a server started on it, one
    connection as the read-only role ``agent``."""

    def __init__(self):
        self.server = provsql_server.Server.from_data(TEMPLATE)
        import psycopg

        self.psycopg = psycopg
        self.con = psycopg.connect(self.server.conninfo.replace(
            "user=postgres", "user=agent"), autocommit=True)
        self.reference = self.probabilities()
        import atexit

        atexit.register(self.close)

    def probabilities(self):
        """Per uncertain table, the largest |get_prob(token) - prob|."""
        with self.server.connect() as c:
            out = {}
            for name in UNCERTAIN:
                d = [r[0] for r in c.execute(
                    f"SELECT get_prob(provenance()) - prob FROM {name}")]
                out[name] = (len(d), max(abs(x) for x in d))
            return out

    def check(self):
        now = self.probabilities()
        return now == self.reference, now

    def _connection(self):
        """The agent's connection, opened again if a backend failed."""
        if self.con.closed or self.con.broken:
            self.con = self.psycopg.connect(self.server.conninfo.replace(
                "user=postgres", "user=agent"), autocommit=True)
        return self.con

    def run(self, query):
        """The result of *query* as text, or its error."""
        stripped = _strip(query).strip().rstrip(";").strip()
        if ";" in stripped:
            return "Error: give exactly one SQL statement."
        if not re.match(r"(?is)^\(*\s*(select|with|values|table)\b", stripped):
            return "Error: the database is read-only; only SELECT queries run."
        try:
            cur = self._connection().execute(query.strip().rstrip(";"),
                                             prepare=False)
            columns = [d.name for d in cur.description] if cur.description else []
            rows = cur.fetchmany(MAX_ROWS + 1)
        except self.psycopg.errors.QueryCanceled:
            return f"Error: the query took more than {QUERY_TIMEOUT} s."
        except self.psycopg.Error as e:
            return f"Error: {str(e).strip()}"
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

    def evaluate(self, query):
        """The answer of the final query: its one row's last number."""
        out = {}
        result = self.run(query)
        if result.startswith("Error:"):
            return {"error": "final query: " + result[:300]}
        lines = result.splitlines()
        n = int(lines[0].split()[0]) if lines[0][0].isdigit() else MAX_ROWS + 1
        out["rows"] = [l.split("\t") for l in lines[2:7]]
        out["n_rows"] = n
        if n != 1:
            out["error"] = f"{n} rows, not one"
            return out
        # an aggregate over tracked tables prints as 'value (*)'
        cells = [_agg_value(v) for v in lines[2].split("\t")]
        numbers = [v for v in cells if _is_number(v)]
        if not numbers:
            out["error"] = "no number in the answer row"
            return out
        out["answer"] = float(numbers[-1])
        return out

    def close(self):
        if not self.con.closed:
            self.con.close()
        self.server.stop()


def _agg_value(text):
    """'1.25 (*)' (ProvSQL's display of an aggregate) -> '1.25'."""
    text = text.strip()
    return text[:-4].strip() if text.endswith(" (*)") else text


def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return text.strip().lower() not in ("nan", "inf", "-inf", "infinity")


def _strip(sql):
    """*sql* without comments and string literals (for the one-statement and
    first-keyword checks)."""
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', sql)


def run(question, db):
    """Answer *question*: a record of the answer, steps, usage and log."""
    from neurolang_apps.utils.llm.providers import LLMError

    _, client = openrouter_client()
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": question},
    ]
    log, error = [], ""
    tools = {"calls": 0, "failed": 0, "seconds": 0.0, "refused": 0,
             "timeouts": 0}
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
                if "took more than" in result:
                    tools["timeouts"] += 1
                elif _provsql_refusal(result):
                    tools["refused"] += 1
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
        rec.update(db.evaluate(final_query))
        rec["evaluate_seconds"] = round(time.perf_counter() - t1, 2)
    elif stopped:
        error = "no query ran without error"
    if rec.get("error"):
        error = error or rec["error"]
    same, now = db.check()
    tools["seconds"] = round(tools["seconds"], 2)
    rec.update({
        "error": error, "steps": len(client.calls), "tools": tools,
        "usage": usage_of(client), "seconds": round(time.time() - t0, 1),
        "probabilities_unchanged": same, "log": log,
    })
    if not same:
        rec["probabilities_now"] = now
    return rec


# An error raised by ProvSQL (a query it does not support or cannot
# evaluate), as opposed to a PostgreSQL syntax or name error.
_PROVSQL_ERROR = re.compile(r"provsql|ProvSQL|probability|provenance", re.I)


def _provsql_refusal(result):
    return bool(_PROVSQL_ERROR.search(result))


if __name__ == "__main__":
    if MESH:
        build_mesh_template(os.environ.get(
            "PQ_PROVSQL_BASE", "/scratch/dwasserm/nl_provsql/agentdb"))
    else:
        build_template()
