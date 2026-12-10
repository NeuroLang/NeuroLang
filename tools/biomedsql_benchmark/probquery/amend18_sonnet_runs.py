"""The Sonnet 5.5 QG cell of PROTOCOL.md, Amendment 18, on this Mac (the
NeuroLang build is here): arm QG on the 120 scored questions of the hard set
(``PQ_SET=hard``, ``PQ_MESH=E``), one run, Anthropic API, cap 45 USD at list
price (``--max-usd``). S1E and S3 on Sonnet run on Margaret
(``margaret/a18_sonnet_client.sbatch``). One more lane next to the three of
amend18_scored_runs.py (no ILAAS client); takes no lock of its own.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend18_sonnet_runs.py ENGINE_DIR ) &

Results: results/sonnet55-anthropic-a18-qg/. A relaunch resumes.
"""

import os
import subprocess
import sys
from pathlib import Path

from amend11_runs import LOGS, QG, UV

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
    sh = (f"cd {engine} && ( {unset}; export {exports}; {UV} run --no-sync "
          f"--with duckdb --with psutil python run.py S2 --no-lock "
          f"--max-usd {CAP} > {LOGS}/{TAG}.log 2>&1 )")
    subprocess.run(["/bin/bash", "-c", sh], env=os.environ.copy())
