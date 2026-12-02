"""Arm S4: the model with the SQL tool of S1 and a Python interpreter
(PROTOCOL.md, amendment 11).

The loop, client, step cap (25), temperature, observation cap and record of
S1 (``sql_agent.run``), with two more tools:

* run_python(code): runs *code* in a fresh process and returns its output;
* submit(code): the final answer. The harness runs *code* again in a fresh
  process; the answer is the last number it prints to stdout. As S2's
  final_answer, a submission whose program fails (an error, the time or
  memory cap) or prints no number is rejected, with its output, and the
  model may correct it; the first accepted submission ends the run. No
  accepted submission within the 25 steps is no answer. The prose of the
  replies is never scored; its last 'ANSWER: <number>' is recorded as
  ``answer_prose``.

A program runs with the standard library, numpy and pandas, and ``con``, a
DuckDB connection opened read-only on a database file holding the views of
S1 (the same twelve tables, the same settings: no file but the tables' can be
read, the configuration locked). Limits, each tested by ``python
code_agent.py --test``:

* 60 s of wall clock, then the process group is killed;
* 2 GiB of memory: macOS enforces neither RLIMIT_AS nor RLIMIT_DATA
  (setrlimit fails), so a watchdog sums the resident memory of the process
  and its children every 50 ms and kills the group above 2 GiB;
* no network and no writes outside the run's own empty directory:
  ``sandbox-exec`` with the profile ``PROFILE``, which also denies reading
  the gold, the questions, the results and the protocol of the benchmark,
  the logs of the runs and the sessions' files (which print the gold);
* a minimal environment (no key of any provider reaches the program);
* NeuroLang's packages cannot be imported.

Run with ``uv run --no-sync --with duckdb --with psutil``; the programs run
under the same Python (``sys.executable``).
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from arms import UNCERTAINTY, _NUMBER, parse_answer, query_size, schema
from sql_agent import MAX_OBSERVATION, create_views, lock_statements

PY_TIMEOUT = 60                 # seconds of wall clock, a program
PY_MEMORY = 2 * 1024 ** 3       # bytes of resident memory, a program
POLL = 0.05                     # seconds between two looks of the watchdog
BLOCKED = ("neurolang", "nl_core", "nl_expr", "neurolang_apps")

ROLE = (
    "You answer questions about a database by querying it with SQL (DuckDB "
    "dialect) through the tool run_sql. You can run Python with run_python, "
    "and you must answer with submit(code): a program whose last printed "
    "number is the answer. No calculator; compute with code. Explore the "
    "tables as you need, then give your final answer with submit(code)."
)
ANSWER_CODE = (
    "Answer with a single number: call submit(code) with a program whose "
    "last printed number is the answer (a decimal number, no percent sign). "
    "The program is run again in a fresh process and the last number it "
    "prints is the answer; a program that fails or prints no number is "
    "rejected and you can correct it."
)
# Run B (PQ_CODE_RULES=guidance): the three rules, frozen in PROTOCOL.md.
RULES_GUIDANCE = (
    "Read every probability from the tables inside the submitted program; "
    "never type a probability or a count you saw in an earlier result. The "
    "submitted program must answer the question from the data alone, so "
    "that it stays right if the data change. Write the event the question "
    "asks about, then compute its probability; check whether events share "
    "rows before multiplying."
)
NUDGE = ("Call run_sql or run_python, or give your final answer with "
         "submit(code).")
UNKNOWN = ("Error: the tools are run_sql(query), run_python(code) and "
           "submit(code).")
_ENVIRONMENT = (
    "Python 3 with the standard library, math, numpy and pandas, and `con`, "
    "a read-only DuckDB connection to the database (e.g. "
    "con.execute(sql).fetchall() or con.sql(sql).df()); "
    f"{PY_TIMEOUT} s, 2 GiB of memory, no network."
)
TOOLS = [
    {
        "name": "run_python",
        "description": "Run a Python program in a fresh process and return "
                       "what it prints (stdout, then stderr). "
                       + _ENVIRONMENT,
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string",
                                    "description": "A Python program."}},
            "required": ["code"],
        },
    },
    {
        "name": "submit",
        "description": "Give your final answer: a Python program, run again "
                       "in a fresh process, whose last printed number is the "
                       "answer. Ends your work if the program runs and "
                       "prints a number. " + _ENVIRONMENT,
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string",
                                    "description": "A Python program."}},
            "required": ["code"],
        },
    },
]
NAMES = {t["name"] for t in TOOLS}

PROFILE = r"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath (param "WORK")) (literal "/dev/null")
       (regex #"^/dev/(fd/|tty)"))
(deny file-read* (regex #"/probquery/(gold|questions)[^/]*\.json$")
       (regex #"/probquery/results(/|$)")
       (regex #"/probquery/(RESULTS|PROTOCOL)")
       (regex #"/\.(secret_env|zshrc|zshenv|netrc)$")
       (regex #"/\.claude(/|$)")
       (regex #"^/private/tmp/(nlca_logs|claude-)"))
"""

PRELUDE = r'''import json, sys, traceback
cfg = json.load(open(sys.argv[1]))


class _Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in cfg["blocked"]:
            raise ImportError(f"{name} is not available")
        return None


sys.meta_path.insert(0, _Blocked())
import duckdb
con = duckdb.connect(cfg["db"], read_only=True, config={"threads": 4})
for statement in cfg["lock"]:
    con.execute(statement)
sys.argv = ["program.py"]
code = open("program.py").read()
try:
    exec(compile(code, "program.py", "exec"), {"__name__": "__main__",
                                               "con": con})
except SystemExit:
    raise
except BaseException:
    kind, value, tb = sys.exc_info()
    traceback.print_exception(kind, value, tb.tb_next)
    sys.exit(1)
'''

# The answer of a program: the last number of its stdout, not part of a
# word (the 7 of 'P7' is not a number).
LAST_NUMBER = re.compile(r"(?<![A-Za-z_\d.])" + _NUMBER)


def system_prompt():
    guidance = os.environ.get("PQ_CODE_RULES") == "guidance"
    return "\n\n".join([
        ROLE, "# Database\n" + schema(), "# Uncertainty\n" + UNCERTAINTY,
    ] + (["# Rules\n" + RULES_GUIDANCE] if guidance else []) + [
        ANSWER_CODE,
    ])


def last_number(text):
    found = LAST_NUMBER.findall(text or "")
    return float(found[-1]) if found else None


def _rss(proc):
    """The resident memory of *proc* and its children, bytes."""
    import psutil

    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


class Sandbox:
    """The place where programs run: a database file of S1's views, the
    sandbox profile and the prelude, in a fresh directory of /private/tmp."""

    def __init__(self):
        import duckdb

        self.base = Path(tempfile.mkdtemp(prefix="pq_code_",
                                          dir="/private/tmp")).resolve()
        db = self.base / "tables.duckdb"
        con = duckdb.connect(str(db))
        create_views(con)
        con.close()
        (self.base / "profile.sb").write_text(PROFILE)
        (self.base / "prelude.py").write_text(PRELUDE)
        (self.base / "config.json").write_text(json.dumps({
            "db": str(db), "lock": lock_statements(),
            "blocked": list(BLOCKED),
        }))

    def execute(self, code, timeout=PY_TIMEOUT, memory=PY_MEMORY):
        """Run *code*: its status (ok, error, timeout, memory), stdout,
        stderr, seconds and peak resident memory."""
        import psutil

        work = Path(tempfile.mkdtemp(dir=self.base)).resolve()
        (work / "program.py").write_text(code)
        out, err = open(work / ".out", "wb"), open(work / ".err", "wb")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(work),
               "TMPDIR": str(work), "LANG": "en_US.UTF-8",
               "OMP_NUM_THREADS": "4"}
        t0 = time.perf_counter()
        child = subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-D", f"WORK={work}",
             "-f", str(self.base / "profile.sb"), sys.executable, "-I", "-B",
             str(self.base / "prelude.py"), str(self.base / "config.json")],
            cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=out,
            stderr=err, start_new_session=True,
        )
        proc, status, peak = psutil.Process(child.pid), None, 0
        while child.poll() is None:
            peak = max(peak, _rss(proc))
            if peak > memory:
                status = "memory"
            elif time.perf_counter() - t0 > timeout:
                status = "timeout"
            if status:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                break
            time.sleep(POLL)
        out.close()
        err.close()
        result = {
            "status": status or ("ok" if child.returncode == 0 else "error"),
            "exit": child.returncode,
            "stdout": (work / ".out").read_bytes().decode("utf-8", "replace"),
            "stderr": (work / ".err").read_bytes().decode("utf-8", "replace"),
            "seconds": round(time.perf_counter() - t0, 2),
            "peak_rss": peak,
        }
        shutil.rmtree(work, ignore_errors=True)
        return result

    def close(self):
        shutil.rmtree(self.base, ignore_errors=True)


def observation(result):
    """The text the model sees of a run."""
    head = {
        "ok": "",
        "error": f"Error: the program failed (exit {result['exit']}).",
        "timeout": f"Error: the program took more than {PY_TIMEOUT} s.",
        "memory": "Error: the program used more than 2 GiB of memory.",
    }[result["status"]]
    parts = [head] if head else []
    parts.append(result["stdout"] or "(no output)")
    if result["stderr"].strip():
        parts += ["stderr:", result["stderr"]]
    text = "\n".join(parts)
    if len(text) > MAX_OBSERVATION:
        text = text[:MAX_OBSERVATION] + "\n[cut]"
    return text


class Python:
    """The tools run_python and submit of one question, for
    ``sql_agent.run``."""

    TOOLS, NAMES, NUDGE, UNKNOWN = TOOLS, NAMES, NUDGE, UNKNOWN
    system_prompt = staticmethod(system_prompt)

    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.submitted = False
        self.answer = None
        self.final_code = None
        self.submit_result = None
        self.answer_prose = None
        self.rejected = 0

    def prose(self, text):
        """Record the last 'ANSWER: <number>' of a reply (never scored)."""
        found = parse_answer(text)
        if found is not None:
            self.answer_prose = found

    def call(self, name, arguments):
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return f"Error: {name} takes code, a Python program."
        result = self.sandbox.execute(code)
        if name == "run_python":
            return observation(result)
        self.submit_result = {k: (v[-2000:] if isinstance(v, str) else v)
                              for k, v in result.items()}
        number = last_number(result["stdout"])
        if result["status"] == "ok" and number is not None:
            self.submitted, self.final_code = True, code
            self.answer = number
            return f"Accepted: the answer is {number!r}."
        self.rejected += 1
        why = ("it prints no number" if result["status"] == "ok"
               else "the program fails")
        return (f"Error: the answer is rejected: {why}.\n"
                + observation(result) + "\nCorrect it and call submit "
                "again.")

    def record(self):
        return {"final_code": self.final_code,
                "answer_prose": self.answer_prose,
                "submit": self.submit_result, "rejected": self.rejected,
                "query_size": query_size(self.final_code)}


def run(question, db, sandbox):
    from sql_agent import run as run_loop

    return run_loop(question, db, Python(sandbox))


CHECKS = [
    # (what, program, expected status, text the output must hold)
    ("con reads the tables", "print(con.execute('SELECT count(*) FROM "
     "dataset_reliable').fetchone()[0])", "ok", ""),
    ("con is read-only", "con.execute('CREATE TABLE t AS SELECT 1')",
     "error", "read-only"),
    ("no other file through DuckDB", "con.execute(\"SELECT * FROM "
     "read_csv('/etc/hosts')\")", "error", "Error"),
    ("no network", "import socket\nsocket.create_connection(('1.1.1.1', "
     "443), timeout=5)", "error", "Operation not permitted"),
    ("no key in the environment", "import os\nprint(sorted(k for k in "
     "os.environ if 'KEY' in k or 'TOKEN' in k))", "ok", "[]"),
    ("the gold cannot be read", "open(%r).read()", "error",
     "Operation not permitted"),
    ("no write outside the run's directory",
     "open('/private/tmp/pq_code_escape.txt', 'w')", "error",
     "Operation not permitted"),
    ("a write in the run's directory", "open('x.txt', 'w').write('1')\n"
     "print('wrote')", "ok", "wrote"),
    ("the run logs cannot be read", "import os\nos.listdir("
     "'/private/tmp/nlca_logs')", "error", "Operation not permitted"),
    ("NeuroLang cannot be imported", "import neurolang", "error",
     "not available"),
    ("numpy and pandas", "import numpy, pandas\nprint(numpy.prod([0.5, "
     "0.5]), len(con.sql('SELECT * FROM drug_approved').df()))", "ok", ""),
    ("60 s wall clock", "import time\ntime.sleep(120)", "timeout", ""),
    ("2 GiB, touched pages", "import numpy\na = numpy.ones(3 * 2**30 // 8)"
     "\nimport time\ntime.sleep(30)", "memory", ""),
    ("2 GiB, in a grandchild", "import subprocess, sys\nsubprocess.run(["
     "sys.executable, '-c', 'import numpy, time; a = numpy.ones(3 * 2**30 "
     "// 8); time.sleep(30)'])", "memory", ""),
]


def self_test():
    """Run CHECKS; print one line each; return whether all passed."""
    from arms import HERE

    box, ok = Sandbox(), True
    try:
        for what, program, status, text in CHECKS:
            if "%r" in program:
                program = program % str(HERE / "gold.json")
            r = box.execute(program)
            passed = r["status"] == status and text in (r["stdout"]
                                                        + r["stderr"])
            ok &= passed
            tail = (r["stdout"] + r["stderr"]).strip().splitlines()[-1:]
            print(f"{'PASS' if passed else 'FAIL'} {what}: {r['status']} "
                  f"in {r['seconds']} s, peak {r['peak_rss'] / 2**30:.2f} "
                  f"GiB; {tail[0][:100] if tail else ''}")
        for text, number in (("0.25\n", 0.25), ("P7: 1e-3\n", 1e-3),
                             ("answer 0.5 (P7)", 0.5), ("none", None)):
            passed = last_number(text) == number
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'} last number of {text!r}: "
                  f"{last_number(text)}")
    finally:
        box.close()
    return ok


if __name__ == "__main__":
    sys.exit(0 if self_test() else 1)
