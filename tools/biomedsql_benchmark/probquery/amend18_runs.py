"""The runs of PROTOCOL.md, Amendment 18 and 18a, on this Mac: S1, S1E, Q0 and
QG on the hard questions (``PQ_SET=hard``) with the MeSH parent edges
(``PQ_MESH=E``); S3 runs on Margaret (``margaret/a18_client.sbatch``). One turn
of the shared heavy-job lock (heavy.py), three lanes at once (with the one S3
client on Margaret, four clients against ILAAS), the helpers of amend11_runs.py.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend18_runs.py dev|scored ENGINE_DIR ) &

``dev``: the dev questions of the hard set (120), every cell (Amendment 18a).
``scored``: its scored questions (120) (Amendment 18, only the templates kept).
Lane 1 Q0, lane 2 QG (S2, the NeuroLang build in ENGINE_DIR), lane 3 S1 then
S1E (this folder). A relaunch resumes each cell at its first question without a
record. Results: results/qwen38-27b-ilaas-a18-<arm>/ (dev in .../dev/).
"""

import os
import subprocess
import sys
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, QWEN, cell, script
from heavy import heavy_turn

A = "qwen38-27b-ilaas-a18-"
EXPLICIT = {"PQ_SQL_RULES": "explicit"}
HARD = {"PQ_SET": "hard", "PQ_MESH": "E"}


def lanes(engine):
    env = QWEN | HARD
    return [(engine, [cell("S2", A + "q0", env)]),
            (engine, [cell("S2", A + "qg", env | QG)]),
            (HERE, [cell("S1", A + "s1", env),
                    cell("S1", A + "s1e", env | EXPLICIT)])]


def main():
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("dev", "scored")
    LOGS.mkdir(exist_ok=True)
    preflight()
    with heavy_turn(f"amendment 18 {phase} runs (3 lanes)"):
        procs = []
        for folder, cells in lanes(engine):
            sh = script(folder, cells, "")
            if phase == "dev":
                sh = sh.replace(" --no-lock", " --no-lock --dev")
            procs.append(subprocess.Popen(["/bin/bash", "-c", sh],
                                          env=os.environ.copy()))
        for p in procs:
            p.wait()


def preflight():
    import arms
    arms.MODEL, arms.BASE_URL = QWEN["PQ_MODEL"], QWEN["PQ_BASE_URL"]
    arms.API_KEY_ENV, arms.OPENROUTER = QWEN["PQ_API_KEY_ENV"], False
    _, client = arms.openrouter_client()
    reply = client.complete([{"role": "user", "content": "Answer with one word: ok"}])
    print(f"preflight {arms.MODEL}: {reply.text.strip()[:20]!r}", flush=True)


if __name__ == "__main__":
    main()
