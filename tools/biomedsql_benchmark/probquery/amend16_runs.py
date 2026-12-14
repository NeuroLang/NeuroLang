"""The runs of PROTOCOL.md, Amendment 16, on this Mac: S1E, Q0 and QG in the
MeSH conditions E and C (S3 runs on Margaret, ``margaret/a16_client.sbatch``).
One turn of the shared heavy-job lock (heavy.py), three lanes at once (with the
one S3 client on Margaret, four clients against ILAAS), the helpers of
amend11_runs.py.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend16_runs.py dev|scored ENGINE_DIR ) &

``dev``: the dev questions of the mesh set (8), every cell. ``scored``: lane 1
Q0 (E then C), lane 2 QG (E then C) (S2, the NeuroLang build in ENGINE_DIR),
lane 3 S1E (E then C) (this folder). A relaunch resumes each cell at its first
question without a record. Results:
results/qwen38-27b-ilaas-a16-<arm>-<cond>/ (dev in .../dev/).
"""

import os
import subprocess
import sys
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, QWEN, cell, script
from heavy import heavy_turn

A = "qwen38-27b-ilaas-a16-"
EXPLICIT = {"PQ_SQL_RULES": "explicit"}
MESH = {"PQ_SET": "mesh"}


def lanes(engine):
    def e(c):
        return QWEN | MESH | {"PQ_MESH": c}
    return [(engine, [cell("S2", A + f"q0-{c}", e(c)) for c in "EC"]),
            (engine, [cell("S2", A + f"qg-{c}", e(c) | QG) for c in "EC"]),
            (HERE, [cell("S1", A + f"s1e-{c}", e(c) | EXPLICIT) for c in "EC"])]


def main():
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("dev", "scored")
    LOGS.mkdir(exist_ok=True)
    preflight()
    with heavy_turn(f"amendment 16 {phase} runs (3 lanes)"):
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
