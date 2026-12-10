"""The scored qwen runs of PROTOCOL.md, Amendment 18, on this Mac: S1, S1E,
S1X, Q0 and QG on the 120 scored questions of the hard set (``PQ_SET=hard``,
``PQ_MESH=E``), three runs each: run 1 in results/qwen38-27b-ilaas-a18-<arm>/,
runs 2 and 3 in ...-<arm>-rep2/ and ...-rep3/ (S3 runs on Margaret,
``margaret/a18s_client.sbatch``). One turn of the shared heavy-job lock
(heavy.py), three lanes at once (with the one S3 client, four ILAAS clients):
lane 1 QG, lane 2 Q0 (S2, the NeuroLang build in ENGINE_DIR), lane 3 S1, S1E,
S1X (this folder). Every lane does its run 1 first. A relaunch resumes each
cell at its first question without a record.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend18_scored_runs.py ENGINE_DIR ) &

ENGINE_DIR is the probquery folder of the engine build.
"""

import os
import subprocess
import sys
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, QWEN, UV
from heavy import heavy_turn

A = "qwen38-27b-ilaas-a18-"
EXPLICIT = {"PQ_SQL_RULES": "explicit"}
HARD = {"PQ_SET": "hard", "PQ_MESH": "E"}
UNSET = ("unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT "
         "PQ_CODE_RULES PQ_SET PQ_SQL_RULES")


def cmd(folder_cmd, tag, env):
    exports = " ".join(f"{k}={v}" for k, v in
                       (QWEN | HARD | env | {"PQ_RESULTS_TAG": tag}).items())
    return (f"( {UNSET}; export {exports}; {UV} run --no-sync --with duckdb "
            f"--with psutil python {folder_cmd} > {LOGS}/{tag}.log 2>&1 )")


def lane(folder, cells):
    """cells: (script and arguments, arm tag, env); runs 1, 2, 3 of each in
    this order: every run 1 first."""
    lines = [f"cd {folder}"]
    for rep in ("", "-rep2", "-rep3"):
        for script, tag, env in cells:
            lines.append(cmd(script, A + tag + rep, env))
    return "\n".join(lines)


def main():
    engine = Path(sys.argv[1]).resolve()
    LOGS.mkdir(exist_ok=True)
    lanes = [
        (engine, [("run.py S2 --no-lock", "qg", QG)]),
        (engine, [("run.py S2 --no-lock", "q0", {})]),
        (HERE, [("run.py S1 --no-lock", "s1", {}),
                ("run.py S1 --no-lock", "s1e", EXPLICIT),
                ("sql_strict_agent.py --no-lock", "s1x", EXPLICIT)]),
    ]
    with heavy_turn("amendment 18 scored qwen runs (3 lanes)"):
        procs = [subprocess.Popen(["/bin/bash", "-c", lane(f, c)],
                                  env=os.environ.copy()) for f, c in lanes]
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
