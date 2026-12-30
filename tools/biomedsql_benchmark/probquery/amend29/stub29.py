"""Amendment 29: the runner from end to end against a stub on this Mac. NO MODEL: the server below answers every request with
fixed text, on 127.0.0.1, and the cells are given that address. Run in a copy of this folder in a scratch directory.

    uv run --no-sync --project ENGINE --with duckdb --with psutil python stub29.py SCRATCH_DIR ENGINE

Checks, on the development questions: the refusals before approval; the four arms write complete records; a relaunch asks only
what is missing; NeuroLang's reference program, sent as the final answer, gives the reference; an internal error stops.
"""
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
scratch, engine = Path(sys.argv[1]).resolve() / "STUB_RUN_NOT_A_RESULT", Path(sys.argv[2]).resolve()
E = engine / "tools/biomedsql_benchmark/probquery"
shutil.rmtree(scratch, ignore_errors=True)
shutil.copytree(HERE, scratch, ignore=shutil.ignore_patterns("results", ".git", "__pycache__"))
sys.path[:0] = [str(E), str(E / "n3"), str(E / "n4"), str(E / "n5"), str(E.parent), str(HERE)]
import programs29  # noqa: E402

gold = json.load(open(HERE / "gold_n29.json"))
qs = [q for q in json.load(open(HERE / "questions_n29.json")) if q["split"] == "dev"]
program = {q["question"]: programs29.program(*(gold[q["id"]][k] for k in ("kind", "concept", "a", "b"))) for q in qs}
asked = []


class Stub(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        users = [m["content"] for m in body["messages"] if m["role"] == "user"]
        q = next((q for q in program if any(q in str(u) for u in users)), None)
        tools = {t["function"]["name"] for t in body.get("tools") or []}
        asked.append((q, sorted(tools), body["model"], str(body["messages"][0]["content"])))
        msg = {"role": "assistant", "content": "ANSWER: 0.05"}
        if "final_answer" in tools:
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{len(asked)}", "type": "function", "function": {
                "name": "final_answer", "arguments": json.dumps({"query": program[q], "explanation": "stub"})}}]}
        out = json.dumps({"id": "x", "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=srv.serve_forever, daemon=True).start()
out = ["# stub29.py: the runner against a stub on 127.0.0.1; no model call"]


def P(s):
    print(s, flush=True)
    out.append(s)


# 1. refusals of the real entry point, in the copy, without any key and with an engine that is not the pinned one
no_key = {k: v for k, v in os.environ.items() if "KEY" not in k}
(scratch / "ENGINE").write_text("0\n")
run = lambda: subprocess.run([sys.executable, "runs29.py", "dev", "sonnet", str(engine)], cwd=scratch, capture_output=True, text=True, env=no_key)
for want, step in (("PROTOCOL29.at", lambda: None), ("APPROVED29", lambda: (scratch / "PROTOCOL29.at").write_text("stub\n")),
                   ("FROZEN.sha256", lambda: (scratch / "APPROVED29").write_text("stub\n")),
                   ("is not the frozen file", lambda: (scratch / "FROZEN.sha256").write_text("0  gold_n29.json\n")),
                   ("not the engine of ENGINE", lambda: (scratch / "FROZEN.sha256").write_text(""))):
    step()
    r = run()
    P(f"refused for {want}: {r.returncode != 0 and want in r.stderr}")

# 2. the four arms, cell by cell, with the stub in the place of the service
os.chdir(scratch)
sys.path.insert(0, str(scratch))
os.environ["STUB_KEY"] = "none"
sys.path.append(str(Path.home() / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery"))
import amend23_runs as a23  # noqa: E402
import runs29  # noqa: E402

assert Path(runs29.__file__).parent == scratch
runs29.cells(a23, "qwen", "dev", engine)
assert a23.RES == scratch / "results"
a23.QWEN = a23.QWEN | {"PQ_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "PQ_API_KEY_ENV": "STUB_KEY"}
a23.LOGS = scratch / "logs"
a23.LOGS.mkdir()
for arm, (prog, _) in runs29.ARMS.items():
    asked.clear()
    a23.run_cell(scratch, arm, 1, True)
    f = scratch / f"results/qwen38-27b-ilaas-a29-{arm}/dev/{prog}.jsonl"
    rs = [json.loads(x) for x in open(f)]
    right = sum(runs29.close(r["answer"], gold[r["id"]]["gold"]) for r in rs)
    system = {a[3] for a in asked}
    P(f"{arm}: {len(rs)} records of {len(qs)}, {sum(r['answer'] is not None for r in rs)} answers, {len(asked)} requests, {right} equal to the reference, "
      f"{len(system)} system prompts, tools {asked[0][1]}")
    if arm in ("alone", "alonebase", "sql"):
        want = (HERE / f"prompts/{'agents' if arm == 'sql' else arm}.txt").read_text()
        P(f"  the prompt sent is the one of prompts/: {any(s.strip() in want for s in system)}")
    else:
        one = lambda t: " ".join(t.split())
        ref, dataset = (HERE / "prompts/agents.txt").read_text().split("### DATALOG REFERENCE\n")[1].split("\n### GUIDANCE\n")
        P(f"  the prompt sent has the language and dataset parts of prompts/: "
          f"{all(one(p) in one(s) for s in system for p in ref.split('{strings}') + [dataset])}; saved whole as prompts/nl.txt")
        (HERE / "prompts/nl.txt").write_text(sorted(system)[0] + "\n")
    if arm in ("alone", "nl"):
        f.write_text("".join(f.read_text().splitlines(True)[:-1]))
        asked.clear()
        a23.run_cell(scratch, arm, 1, True)
        P(f"  relaunch after losing one record: {len(asked)} request, {len(open(f).readlines())} records")

# 3. the guard
import amend29_guard as g29  # noqa: E402
P(f"alarms on the stub's records: {list(g29.alarms(scratch / 'results', scratch / 'CLEARED'))}")
with open(scratch / "results/qwen38-27b-ilaas-a29-nl/dev/S2.jsonl", "a") as f:
    f.write(json.dumps({"id": "made-up", "answer": None, "error": "", "log": [{"result": "Internal error: x"}]}) + "\n")
found = list(g29.alarms(scratch / "results", scratch / "CLEARED"))
(scratch / "CLEARED").write_text(found[0] + "\n")
P(f"alarm on a made-up internal error: {found}; once cleared: {list(g29.alarms(scratch / 'results', scratch / 'CLEARED'))}")
code = "import runs29, sys; runs29.guard()"
(scratch / "CLEARED").unlink()
r = subprocess.run([sys.executable, "-c", code], cwd=scratch, capture_output=True, text=True, timeout=60)
P(f"the guard stops: exit {r.returncode}, STOP written {(scratch / 'STOP').exists()}")
(HERE / "results/stub29.txt").write_text("\n".join(out) + "\n")
