"""The S1X harness check of PROTOCOL.md, Amendment 18: one dev question per
template (H1-6 ... H20-6), run once, to see that the strict harness works.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb python amend18_strict_runs.py ) &

Not used for selection; a harness failure is fixed, a wrong answer is not
looked at. Results: results/qwen38-27b-ilaas-a18-s1x/dev/S1X.jsonl.
"""

import os
import subprocess

from amend11_runs import HERE, LOGS, QWEN

ENV = QWEN | {"PQ_SET": "hard", "PQ_MESH": "E", "PQ_SQL_RULES": "explicit",
              "PQ_RESULTS_TAG": "qwen38-27b-ilaas-a18-s1x"}
IDS = ",".join(f"H{i}-6" for i in range(1, 21))

if __name__ == "__main__":
    LOGS.mkdir(exist_ok=True)
    cmd = (f"cd {HERE} && /usr/local/bin/uv run --no-sync --with duckdb python "
           f"sql_strict_agent.py --dev --ids {IDS} > {LOGS}/a18-s1x-check.log 2>&1")
    subprocess.run(["/bin/bash", "-c", cmd], env=os.environ | ENV)
