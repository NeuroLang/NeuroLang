"""The Sonnet 5.5 QG cell of PROTOCOL.md, Amendment 18, on this Mac (the
NeuroLang build is here): arm QG on the 120 scored questions of the hard set
(``PQ_SET=hard``, ``PQ_MESH=E``), one run, Anthropic API, cap 45 USD at list
price (``--max-usd``). S1E and S3 on Sonnet run on Margaret
(``margaret/a18_sonnet_client.sbatch``). One more lane next to the three of
amend18_scored_runs.py (no ILAAS client); takes no lock of its own.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend18_sonnet_runs.py ENGINE_DIR ) &

Results: results/sonnet55-anthropic-a18-qg/. A relaunch resumes.

``... amend18_sonnet_runs.py ENGINE_DIR s1e`` runs the S1E cell of Sonnet on
the Mac instead (Margaret has no copy of the BiomedSQL parquet tables S1
reads, Amendment 18's note of 2026-12-10), cap 36 USD, from this folder, after
the QG lane above has ended (the Mac keeps four workers at most).
Results: results/sonnet55-anthropic-a18-s1e/.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

from amend11_runs import HERE, LOGS, QG, UV

SONNET = {"PQ_PROVIDER": "anthropic", "PQ_MODEL": "claude-sonnet-5-5",
          "PQ_BASE_URL": "https://api.anthropic.com/v1/",
          "PQ_API_KEY_ENV": "ANTHROPIC_API_INRIA_KEY"}
TAG = "sonnet55-anthropic-a18-qg"
CAP = 45

if __name__ == "__main__":
    engine = Path(sys.argv[1]).resolve()
    env = SONNET | QG | {"PQ_SET": "hard", "PQ_MESH": "E", "PQ_RESULTS_TAG": TAG}
    exports = " ".join(f"{k}={v}" for k, v in env.items())
    unset = ("unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT "
             "PQ_CODE_RULES PQ_SET PQ_SQL_RULES PQ_PROVIDER")
    arm, folder, cap = "S2", engine, CAP
    if len(sys.argv) > 2 and sys.argv[2] == "s1e":
        TAG, arm, folder, cap = "sonnet55-anthropic-a18-s1e", "S1", HERE, 36
        env = SONNET | {"PQ_SET": "hard", "PQ_MESH": "E",
                        "PQ_SQL_RULES": "explicit", "PQ_RESULTS_TAG": TAG}
        while subprocess.run(["pgrep", "-f", "PQ_RESULTS_TAG=sonnet55-anthropic-a18-qg"],
                             capture_output=True).stdout.strip():
            time.sleep(60)
    exports = " ".join(f"{k}={v}" for k, v in env.items())
    sh = (f"cd {folder} && ( {unset}; export {exports}; {UV} run --no-sync "
          f"--with duckdb --with psutil python run.py {arm} --no-lock "
          f"--max-usd {cap} > {LOGS}/{TAG}.log 2>&1 )")
    subprocess.run(["/bin/bash", "-c", sh], env=os.environ.copy())
