"""The runs of PROTOCOL.md, Amendment 19 (DRAFT): the difficulty sweep.

    python amend19_runs.py plan                 # writes results/amend19_plan.txt, no model call
    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend19_runs.py dev|scored ENGINE_DIR [sonnet] ) &

``PQ_SET=sweep`` (questions_sweep.json, gold_sweep.json) with ``PQ_MESH=E``, the
frozen harness of Amendment 18. ``dev``: the 10 dev questions, every cell.
``scored``: the 90 scored questions. Never launched before PROTOCOL19.at is
committed, pushed and approved. Lanes (Mac, at most 4 workers, 4 ILAAS clients):
qwen QG, qwen Q0, qwen S1E then S1X (this folder); with ``sonnet`` the Anthropic
lanes S1E and QG instead (cap in USD from the plan). S3 runs on Margaret
(``margaret/a19_client.sbatch``). The 50-step sensitivity (``steps50``) re-runs
only the questions whose 25-step QG or Q0 record ended at the cap, into
``...-steps50/`` folders, with ``PQ_MAX_STEPS=50``. Results:
results/<model>-a19-<arm>/ (dev in .../dev/). A relaunch resumes.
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
Q, S = "qwen38-27b-ilaas-a19-", "sonnet55-anthropic-a19-"
SWEEP = {"PQ_SET": "sweep", "PQ_MESH": "E"}
EXPLICIT = {"PQ_SQL_RULES": "explicit"}
SONNET = {"PQ_PROVIDER": "anthropic", "PQ_MODEL": "claude-sonnet-5-5",
          "PQ_BASE_URL": "https://api.anthropic.com/v1/",
          "PQ_API_KEY_ENV": "ANTHROPIC_API_INRIA_KEY"}
# Per-question list price of Amendment 18, read from its result files (the plan).
A18 = {"qwen s1e": ("qwen38-27b-ilaas-a18-s1e", "S1.jsonl"), "qwen s1x": ("qwen38-27b-ilaas-a18-s1x", "S1X.jsonl"),
       "qwen s3": ("qwen38-27b-ilaas-a18-s3", "S3.jsonl"), "qwen q0": ("qwen38-27b-ilaas-a18-q0", "S2.jsonl"),
       "qwen qg": ("qwen38-27b-ilaas-a18-qg", "S2.jsonl"), "sonnet s1e": ("sonnet55-anthropic-a18-s1e", "S1.jsonl"),
       "sonnet s3": ("sonnet55-anthropic-a18-s3", "S3.jsonl"), "sonnet qg": ("sonnet55-anthropic-a18-qg", "S2.jsonl")}


def plan():
    qs = json.load(open(HERE / "questions_sweep.json"))
    n = {sp: sum(q["split"] == sp for q in qs) for sp in ("scored", "dev")}
    lines = ["# Amendment 19 plan (amend19_runs.py plan; no model call)",
             f"questions: {n['scored']} scored, {n['dev']} dev",
             "cost = mean list price per question of the same cell in Amendment 18 x questions",
             "(a lower bound: the sweep has longer lineage than Amendment 18)"]
    total = {"qwen": 0.0, "sonnet": 0.0}
    for label, (folder, fname) in A18.items():
        cs = [r["usage"]["list_cost"] for r in map(json.loads, open(RES / folder / fname))
              if isinstance(r.get("usage"), dict) and "list_cost" in r["usage"]]
        m = sum(cs) / len(cs)
        cost = m * (n["scored"] + n["dev"])
        total[label.split()[0]] += cost
        lines.append(f"  {label:11s} mean {m:.4f} x {n['scored'] + n['dev']} = {cost:7.2f} USD")
    lines.append(f"  qwen total {total['qwen']:.2f} USD list price (ILAAS bills 0); "
                 f"sonnet total {total['sonnet']:.2f} USD (Anthropic API)")
    lines.append("  25-step cap sensitivity (50 steps) re-runs only capped QG/Q0 questions, "
                 "at most twice their Amendment 18 mean cost")
    (RES / "amend19_plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


WALL = 900   # seconds without a new record before the watchdog stops a cell (see below)
UNSET = ("unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT "
         "PQ_CODE_RULES PQ_SET PQ_SQL_RULES PQ_PROVIDER PQ_MAX_STEPS")
FILE = {"S1": "S1", "S2": "S2", "S1X": "S1X"}


def cells(engine, model):
    """Lanes of (folder, [(arm, tag, env)]) for the model."""
    env = (QWEN if model == "qwen" else SONNET) | SWEEP
    tag = Q if model == "qwen" else S
    if model == "qwen":
        return [(engine, [("S2", tag + "qg", env | QG)]),
                (engine, [("S2", tag + "q0", env)]),
                (HERE, [("S1", tag + "s1e", env | EXPLICIT),
                        ("S1X", tag + "s1x", env | EXPLICIT)])]
    return [(engine, [("S2", tag + "qg", env | QG)]),
            (HERE, [("S1", tag + "s1e", env | EXPLICIT)])]


CAP = {"S2": 60, "S1": 15}   # USD at list price, Sonnet cells only (plan: QG about 47, S1E about 6)


def command(folder, arm, tag, env, dev, only=None):
    prog = "sql_strict_agent.py" if arm == "S1X" else f"run.py {arm}"
    exports = " ".join(f"{k}={v}" for k, v in (env | {"PQ_RESULTS_TAG": tag}).items())
    return (f"cd {folder} && ( {UNSET}; export {exports}; {UV} run --no-sync --with duckdb "
            f"python {prog} --no-lock{' --dev' if dev else ''}{f' --ids {chr(44).join(only)}' if only else ''}"
            f"{f' --max-usd {CAP[arm]}' if env.get('PQ_PROVIDER') == 'anthropic' and arm in CAP else ''}"
            f" >> {LOGS}/{tag}.log 2>&1 )")


def run_cell(folder, arm, tag, env, dev, split, only=None):
    """Run one cell to its end. Runner-level watchdog (no arm is changed): the engine
    can hang inside native code where its SIGALRM timeout is not delivered (seen on a
    dev question of F1-24). If no new record appears for WALL seconds, the process
    group is killed and a stub record (answer null, error 'wall-clock ...') is written
    for the first question without a record; the cell then resumes. A stub is its own
    outcome category in the analysis."""
    ids = [q["id"] for q in json.load(open(HERE / "questions_sweep.json")) if q["split"] == split]
    ids = [i for i in ids if only is None or i in only]
    path = RES / tag / ("dev" if dev else "") / f"{FILE[arm]}.jsonl"

    def done():
        return {json.loads(l)["id"] for l in open(path)} if path.exists() else set()

    while True:
        proc = subprocess.Popen(["/bin/bash", "-c", command(folder, arm, tag, env, dev, only)],
                                env=os.environ.copy(), start_new_session=True)
        last, t, killed = len(done()), time.time(), False
        while proc.poll() is None:
            time.sleep(15)
            n = len(done())
            if n != last:
                last, t = n, time.time()
            elif time.time() - t > WALL:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                killed = True
                missing = [i for i in ids if i not in done()]
                q = next(q for q in json.load(open(HERE / "questions_sweep.json")) if q["id"] == missing[0])
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"id": q["id"], "arm": arm, "level": q["level"], "template": q["template"],
                                        "split": split, "set": "sweep", "answer": None,
                                        "error": f"wall-clock: no result after {WALL} s (runner watchdog)",
                                        "wall_clock_stub": True, "steps": 0,
                                        "usage": {"input": 0, "cached": 0, "output": 0, "reasoning": 0, "cost": 0,
                                                  "list_cost": 0, "model_seconds": 0, "calls": 0}}) + "\n")
                break
        if not killed or len(done()) >= len(ids):
            return      # finished, or the arm stopped itself (LLM errors, a crash): not restarted


def main():
    if sys.argv[1] == "plan":
        return plan()
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    model = "sonnet" if "sonnet" in sys.argv[3:] else "qwen"
    assert phase in ("dev", "scored", "steps50")
    LOGS.mkdir(exist_ok=True)
    assert (HERE / "PROTOCOL19.at").exists(), "no scored or dev call before PROTOCOL19.at"
    dev = phase == "dev"
    if phase == "steps50":
        # 50-step sensitivity: only the questions whose 25-step QG/Q0 record ended at the cap
        jobs = []
        for folder, cs in cells(engine, model):
            for arm, tag, env in cs:
                if arm != "S2":
                    continue
                recs = [json.loads(l) for l in open(RES / tag / "S2.jsonl")]
                only = [r["id"] for r in recs if r["split"] == "scored" and r.get("answer") is None
                        and "no final answer after" in (r.get("error") or "")]
                jobs.append((folder, arm, tag + "-steps50", env | {"PQ_MAX_STEPS": "50"}, only))
        with heavy_turn(f"amendment 19 steps50 runs ({model})"):
            ts = [threading.Thread(target=run_cell, args=(f, a, t, e, False, "scored", o)) for f, a, t, e, o in jobs]
            [t.start() for t in ts]
            [t.join() for t in ts]
        return
    with heavy_turn(f"amendment 19 {phase} runs ({model})"):
        def lane(folder, cs):
            for arm, tag, env in cs:
                run_cell(folder, arm, tag, env, dev, phase)
        threads = [threading.Thread(target=lane, args=(f, c)) for f, c in cells(engine, model)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


if __name__ == "__main__":
    main()
