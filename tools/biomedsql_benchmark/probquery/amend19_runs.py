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
import subprocess
import sys
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, QWEN, UV, cell, script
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


def lanes(engine, model):
    env = (QWEN if model == "qwen" else SONNET) | SWEEP
    tag = Q if model == "qwen" else S
    if model == "qwen":
        return [(engine, [cell("S2", tag + "qg", env | QG)]),
                (engine, [cell("S2", tag + "q0", env)]),
                (HERE, [cell("S1", tag + "s1e", env | EXPLICIT)])]   # S1X is added in main
    return [(engine, [cell("S2", tag + "qg", env | QG)]),
            (HERE, [cell("S1", tag + "s1e", env | EXPLICIT)])]


def main():
    if sys.argv[1] == "plan":
        return plan()
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    model = "sonnet" if "sonnet" in sys.argv[3:] else "qwen"
    assert phase in ("dev", "scored")
    LOGS.mkdir(exist_ok=True)
    assert (HERE / "PROTOCOL19.at").exists(), "no scored or dev call before PROTOCOL19.at"
    with heavy_turn(f"amendment 19 {phase} runs ({model})"):
        procs = []
        for folder, cells in lanes(engine, model):
            sh = script(folder, cells, "")
            sh = sh.replace("run.py S1 --no-lock", "run.py S1 --no-lock")
            if phase == "dev":
                sh = sh.replace(" --no-lock", " --no-lock --dev")
            procs.append(subprocess.Popen(["/bin/bash", "-c", sh], env=os.environ.copy()))
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
