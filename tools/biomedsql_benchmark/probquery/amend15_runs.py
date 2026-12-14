"""The local runs of PROTOCOL.md, amendment 15 (S1 and S1E, Sonnet 5.5 on
the Anthropic API): one turn of the shared heavy-job lock (heavy.py), two
lanes at once (S3 runs on Margaret, margaret/a15_client.sbatch: at most four
clients on the API in all).

    ( F=~/.secrets_env; . $F >/dev/null 2>&1; nohup /usr/local/bin/uv run \\
      --no-sync --with duckdb python amend15_runs.py dev|scored ) &

``dev``: the 44 fresh dev questions of S1 and S1E (one lane each). ``scored``:
lane 1 S1 fresh then S1 original, lane 2 S1E fresh then S1E original. Each
cell has its own cap (``--max-usd``, tokens at list price). A relaunch
resumes each cell at its first question without a record. Results:
results/sonnet55-anthropic-<arm>-<set>/ (dev in .../dev/).
"""

import os
import subprocess
import sys

from amend11_runs import FRESH, HERE, LOGS, UV
from heavy import heavy_turn

T = "sonnet55-anthropic-"
ROUTE = {"PQ_PROVIDER": "anthropic", "PQ_MODEL": "claude-sonnet-5-5",
         "PQ_BASE_URL": "https://api.anthropic.com/v1/",
         "PQ_API_KEY_ENV": "ANTHROPIC_API_INRIA_KEY"}
EXPLICIT = {"PQ_SQL_RULES": "explicit"}
DEV_CAP = {"s1": 3.0, "s1e": 3.5}           # with S3's 3.0: 9.5 of the 10
CAP = {"s1": 10.0, "s1e": 15.0}


def lanes(phase):
    def cell(arm, st):
        env = ROUTE | (EXPLICIT if arm == "s1e" else {}) | (
            FRESH if st == "fresh" else {}) | {"PQ_RESULTS_TAG": f"{T}{arm}-{st}"}
        cap = DEV_CAP[arm] if phase == "dev" else CAP[arm]
        return env, cap
    if phase == "dev":
        return [[cell("s1", "fresh")], [cell("s1e", "fresh")]]
    return [[cell("s1", "fresh"), cell("s1", "original")],
            [cell("s1e", "fresh"), cell("s1e", "original")]]


def script(cells, dev):
    lines = [f"cd {HERE}"]
    for env, cap in cells:
        exports = " ".join(f"{k}={v}" for k, v in env.items())
        lines.append(
            f"( unset PQ_SET PQ_SQL_RULES; export {exports}; {UV} run --no-sync"
            f" --with duckdb python run.py S1 --no-lock --max-usd {cap}"
            + (" --dev" if dev else "")
            + f" >> {LOGS}/a15_{env['PQ_RESULTS_TAG']}{'_dev' if dev else ''}.log 2>&1 )")
    return "\n".join(lines)


def main():
    phase = sys.argv[1]
    assert phase in ("dev", "scored")
    assert os.environ.get("ANTHROPIC_API_INRIA_KEY"), "no key in the environment"
    LOGS.mkdir(exist_ok=True)
    with heavy_turn(f"amendment 15 {phase} runs (2 lanes)"):
        procs = [subprocess.Popen(["/bin/bash", "-c", script(c, phase == "dev")],
                                  env=os.environ.copy()) for c in lanes(phase)]
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
