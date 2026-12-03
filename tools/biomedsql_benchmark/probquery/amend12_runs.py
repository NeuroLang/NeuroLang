"""The runs of PROTOCOL.md, amendment 12, on this Mac: one turn of the shared
heavy-job lock (heavy.py), four lanes at once (at most four clients against
ILAAS), the helpers of amend11_runs.py.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend12_runs.py dev|scored ENGINE_DIR ) &

``dev``: the 44 fresh dev questions, the four arms (one lane each). ``scored``:
lane 1 Q0 fresh, lane 2 QG fresh (S2, the NeuroLang build in ENGINE_DIR),
lane 3 S1 fresh then S1 original, lane 4 S1E fresh then S1E original (this
folder). A relaunch resumes each cell at its first question without a record.
Results: results/qwen38-27b-ilaas-a12-<arm>-<set>/ (dev in .../dev/).
"""

import os
import subprocess
import sys
from pathlib import Path

from amend11_runs import FRESH, HERE, LOGS, QG, QWEN, cell, preflight, script
from heavy import heavy_turn

A = "qwen38-27b-ilaas-a12-"
EXPLICIT = {"PQ_SQL_RULES": "explicit"}


def lanes(phase, engine):
    if phase == "dev":
        return [(engine, [cell("S2", A + "q0-fresh", QWEN | FRESH)]),
                (engine, [cell("S2", A + "qg-fresh", QWEN | QG | FRESH)]),
                (HERE, [cell("S1", A + "s1-fresh", QWEN | FRESH)]),
                (HERE, [cell("S1", A + "s1e-fresh", QWEN | EXPLICIT | FRESH)])]
    return [(engine, [cell("S2", A + "q0-fresh", QWEN | FRESH)]),
            (engine, [cell("S2", A + "qg-fresh", QWEN | QG | FRESH)]),
            (HERE, [cell("S1", A + "s1-fresh", QWEN | FRESH),
                    cell("S1", A + "s1-original", QWEN)]),
            (HERE, [cell("S1", A + "s1e-fresh", QWEN | EXPLICIT | FRESH),
                    cell("S1", A + "s1e-original", QWEN | EXPLICIT)])]


def main():
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("dev", "scored")
    LOGS.mkdir(exist_ok=True)
    preflight_qwen_only()
    with heavy_turn(f"amendment 12 {phase} runs (4 lanes)"):
        procs = []
        for folder, cells in lanes(phase, engine):
            sh = script(folder, cells, "")
            if phase == "dev":
                sh = sh.replace(" --no-lock", " --no-lock --dev")
            procs.append(subprocess.Popen(["/bin/bash", "-c", sh],
                                          env=os.environ.copy()))
        for p in procs:
            p.wait()


def preflight_qwen_only():
    import amend11_runs
    import arms
    arms.MODEL, arms.BASE_URL = QWEN["PQ_MODEL"], QWEN["PQ_BASE_URL"]
    arms.API_KEY_ENV, arms.OPENROUTER = QWEN["PQ_API_KEY_ENV"], False
    _, client = arms.openrouter_client()
    reply = client.complete([{"role": "user", "content": "Answer with one word: ok"}])
    print(f"preflight {arms.MODEL}: {reply.text.strip()[:20]!r}", flush=True)


if __name__ == "__main__":
    main()
