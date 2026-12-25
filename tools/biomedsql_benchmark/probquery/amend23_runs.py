"""The runs of PROTOCOL.md, Amendment 23, on this Mac.

    python amend23_runs.py plan                 # writes results/amend23_plan.txt, no model call
    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend23_runs.py dev|scored ENGINE_DIR ) &

qwen-3.8-27b (ILAAS) on S0, S1E and QG, the frozen arms on the N3 tables (n3_run.py). ``dev``: the 16 development
questions, one run. ``scored``: the 64 scored questions, runs r1 to r3. Nothing starts before PROTOCOL23.at exists.
At most four clients. There is no Sonnet lane here: those cells are only costed (``plan``). A relaunch resumes.
Results: results/qwen38-27b-ilaas-a23-<arm>[-r<k>]/[dev/].
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, QWEN, UV
from heavy import heavy_turn

RES = HERE / "results"
TAG = "qwen38-27b-ilaas-a23-"
TABLES = Path.home() / "claude" / "n3" / "agent_tables"
SET = {"PQ_SET": "n3", "PQ_N3_TABLES": str(TABLES)}
ARMS = {"s0": ("S0", {}), "s1e": ("S1", {"PQ_SQL_RULES": "explicit"}), "qg": ("S2", QG)}
RUNS, WALL = 3, 900     # WALL: seconds without a new record before the watchdog stops a cell (Amendment 19)
UNSET = ("unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT PQ_CODE_RULES PQ_SET PQ_SQL_RULES "
         "PQ_PROVIDER PQ_MAX_STEPS PQ_MESH PQ_SOLVERS")
# The files whose mean list price per question gives the plan: S0 of the original set, the other arms of Amendment 19.
PRICES = {("qwen", "s0"): "qwen38-27b-ilaas-s0-original/S0.jsonl", ("qwen", "s1e"): "qwen38-27b-ilaas-a19-s1e/S1.jsonl",
          ("qwen", "qg"): "qwen38-27b-ilaas-a19-qg/S2.jsonl", ("sonnet", "s0"): "S0.jsonl",
          ("sonnet", "s1e"): "sonnet55-anthropic-a19-s1e/S1.jsonl", ("sonnet", "qg"): "sonnet55-anthropic-a19-qg/S2.jsonl"}


def questions(split):
    return [q for q in json.load(open(HERE / "questions_n3.json")) if q["split"] == split]


def plan():
    n, d = len(questions("scored")), len(questions("dev"))
    lines = ["# Amendment 23 plan (amend23_runs.py plan; no model call)", f"questions: {n} scored, {d} development",
             f"calls priced: {n} x {RUNS} runs + {d} development",
             "price = mean list price per question of the same model and arm in an earlier amendment"]
    total = {}
    for (model, arm), f in PRICES.items():
        rs = [json.loads(l) for l in open(RES / f)]
        cs = [r["usage"]["list_cost"] for r in rs if "list_cost" in r.get("usage", {})]
        sec = [r["seconds"] for r in rs if r.get("seconds")]
        m, s = sum(cs) / len(cs), sum(sec) / len(sec)
        cost = m * (n * RUNS + d)
        total[model] = total.get(model, 0) + cost
        lines.append(f"  {model:6s} {arm:3s} {m:.4f} USD x {n * RUNS + d} = {cost:6.2f} USD; {s:5.0f} s per question, "
                     f"{s * (n * RUNS + d) / 3600:4.1f} h with one client   ({f})")
    lines += [f"  qwen total {total['qwen']:.2f} USD at list price; billed 0 USD (ILAAS)",
              f"  sonnet total {total['sonnet']:.2f} USD, one run: {total['sonnet'] * (n + d) / (n * RUNS + d):.2f} USD. "
              "NOT RUN: it needs its own approval"]
    (RES / "amend23_plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_cell(folder, arm, run, dev):
    """One cell to its end. If no record comes for WALL seconds the process group is killed and a record without an
    answer is written for the question that hung (the watchdog of amend19_runs.py)."""
    prog, env = ARMS[arm]
    tag = TAG + arm + ("" if dev else f"-r{run}")
    qs = questions("dev" if dev else "scored")
    path = RES / tag / ("dev" if dev else "") / f"{prog}.jsonl"
    exports = " ".join(f"{k}={v}" for k, v in (QWEN | SET | env | {"PQ_RESULTS_TAG": tag}).items())
    cmd = (f"cd {folder} && ( {UNSET}; export {exports}; {UV} run --no-sync --with duckdb --with psutil "
           f"python n3_run.py {prog} --no-lock{' --dev' if dev else ''} >> {LOGS}/{tag}{'-dev' if dev else ''}.log 2>&1 )")

    def done():
        return {json.loads(l)["id"] for l in open(path)} if path.exists() else set()

    while True:
        proc = subprocess.Popen(["/bin/bash", "-c", cmd], env=os.environ.copy(), start_new_session=True)
        last, t, killed = len(done()), time.time(), False
        while proc.poll() is None:
            time.sleep(10)
            n = len(done())
            if n != last:
                last, t = n, time.time()
            elif time.time() - t > WALL:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                killed = True
                seen = done()
                q = next(q for q in qs if q["id"] not in seen)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"id": q["id"], "arm": prog, "level": q["level"], "template": q["template"],
                                        "split": q["split"], "set": "n3", "answer": None, "wall_clock_stub": True,
                                        "error": f"wall-clock: no result after {WALL} s (runner watchdog)", "steps": 0,
                                        "usage": {"cost": 0, "list_cost": 0, "calls": 0}}) + "\n")
                break
        if not killed or len(done()) >= len(qs):
            return


def main():
    if sys.argv[1] == "plan":
        return plan()
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("dev", "scored")
    assert (HERE / "PROTOCOL23.at").exists(), "no model call before PROTOCOL23.at"
    LOGS.mkdir(exist_ok=True)
    dev = phase == "dev"
    if dev:
        lanes = [[(HERE, "s0", 1)], [(HERE, "s1e", 1)], [(engine, "qg", 1)]]
    else:
        lanes = [[(HERE, "s0", k) for k in (1, 2, 3)] + [(HERE, "s1e", k) for k in (1, 2, 3)]] + \
                [[(engine, "qg", k)] for k in (1, 2, 3)]
    with heavy_turn(f"amendment 23 {phase} runs (qwen)"):
        ts = [threading.Thread(target=lambda lane=lane: [run_cell(f, a, k, dev) for f, a, k in lane]) for lane in lanes]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
