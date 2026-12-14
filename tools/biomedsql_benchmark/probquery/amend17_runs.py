"""The local runs of PROTOCOL.md, amendment 17 (Sonnet 5.5 on the Anthropic
API, the NeuroLang arms Q0 and QG): one turn of the shared heavy-job lock
(heavy.py), two lanes at once (the S2 lanes need about 14 to 16 GB each; the
Mac has 64 GB), so at most two clients on the API.

    # no model call: the build, the harness and the prompts
    uv run --no-sync --with duckdb python amend17_runs.py check ENGINE_DIR

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend17_runs.py dev|scored ENGINE_DIR ) &

    # an infrastructure failure, rerun once (records replace the failed ones)
    ( . ~/.secrets_env >/dev/null 2>&1; /usr/local/bin/uv run --no-sync \\
      --with duckdb --with psutil python amend17_runs.py rerun ENGINE_DIR \\
      q0-fresh P1a-0,P2b-3 )

ENGINE_DIR is the probquery folder of the S2 build (NeuroLang ``e3ff28833``
with the biomedsql engine and this harness, its own uv environment;
``/private/tmp/nl-a12-engine/tools/biomedsql_benchmark/probquery``; its
``results`` is a link to this folder's).

``dev``: the 44 fresh dev questions, one lane per arm. ``scored``: lane 1 Q0
fresh then Q0 original, lane 2 QG fresh then QG original (the two arms run
at the same time on each set: same-run controls). A relaunch resumes each
cell at its first question without a record. Each cell has its cap
(``--max-usd``, tokens at list price), read from ``results/amend17_numbers.json``
(written by ``amend17.py --pre``). Results:
results/sonnet55-anthropic-a17-<arm>-<set>/ (dev in .../dev/). The key
``ANTHROPIC_API_INRIA_KEY`` is in the environment of the shell that launches
the driver only; it is never printed or logged.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from heavy import heavy_turn

HERE = Path(__file__).resolve().parent
UV = "/usr/local/bin/uv"
LOGS = Path("/private/tmp/nlca_logs")
T = "sonnet55-anthropic-a17-"
COMMIT = "e3ff28833"
ROUTE = {"PQ_PROVIDER": "anthropic", "PQ_MODEL": "claude-sonnet-5-5",
         "PQ_BASE_URL": "https://api.anthropic.com/v1/",
         "PQ_API_KEY_ENV": "ANTHROPIC_API_INRIA_KEY"}
QG = {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1"}
FRESH = {"PQ_SET": "fresh"}
UNSET = ("PQ_SET PQ_GUIDANCE PQ_INSPECT PQ_SQL_RULES PQ_CODE_RULES PQ_MESH "
         "PQ_RESULTS_TAG")
# The files of the harness, the questions and the prompts that must be the
# same in the build as here (and as at the commit of Amendments 15 and 16).
FROZEN = ["arms.py", "datalog_agent.py", "run.py", "engine.py", "score.py",
          "classify_queries.py", "heavy.py", "build_tables.py", "questions.py",
          "gold.py", "questions.json", "questions_fresh.json", "gold.json",
          "gold_fresh.json", "schema_datalog.txt"]


def caps():
    est = json.loads((HERE / "results" / "amend17_numbers.json").read_text())
    return {k: v["cap_usd_list"] for k, v in est["estimates"]["cells"].items()}


def cell(arm, st, cap):
    env = ROUTE | (QG if arm == "qg" else {}) | (FRESH if st == "fresh" else {}) | {
        "PQ_RESULTS_TAG": f"{T}{arm}-{'fresh' if st == 'fresh' else 'original'}"}
    return env, cap[f"{arm} {st}"]


def lanes(phase):
    c = caps()
    if phase == "dev":
        return [[cell(a, "fresh", {f"{a} fresh": c[f"{a} dev"]})]
                for a in ("q0", "qg")]
    return [[cell(a, "fresh", c), cell(a, "orig", c)] for a in ("q0", "qg")]


def script(engine, cells, dev, ids=None, suffix=""):
    lines = [f"cd {engine}"]
    for env, cap in cells:
        env = dict(env, PQ_RESULTS_TAG=env["PQ_RESULTS_TAG"] + suffix)
        exports = " ".join(f"{k}={v}" for k, v in env.items())
        lines.append(
            f"( unset {UNSET}; export {exports}; {UV} run --no-sync --with duckdb"
            f" --with psutil python run.py S2 --no-lock --max-usd {cap}"
            + (" --dev" if dev else "") + (f" --ids {ids}" if ids else "")
            + f" >> {LOGS}/a17_{env['PQ_RESULTS_TAG']}{'_dev' if dev else ''}.log 2>&1 )")
    return "\n".join(lines)


def check(engine):
    """No model call: the build is NeuroLang e3ff28833, the harness files and
    prompts of the build are this folder's, the prompts are the frozen ones."""
    top = subprocess.run(["git", "-C", str(engine), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    bad = 0
    print(f"build at {top[:9]}: " + ("ok" if top.startswith(COMMIT) else "NOT " + COMMIT))
    bad += not top.startswith(COMMIT)
    for f in FROZEN:
        same = (HERE / f).read_bytes() == (engine / f).read_bytes()
        bad += not same
        print(f"{f}: {'identical' if same else 'DIFFERS'}")
    py = engine.parents[2] / ".venv" / "bin" / "python"
    r = subprocess.run([str(py), str(HERE / "check_prompts_default.py"), str(py)],
                       cwd=HERE, capture_output=True, text=True)
    print(r.stdout + r.stderr)
    bad += r.returncode != 0
    sys.exit(bad)


def main():
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("check", "dev", "scored", "rerun")
    if phase == "check":
        check(engine)
    assert os.environ.get("ANTHROPIC_API_INRIA_KEY"), "no key in the environment"
    LOGS.mkdir(exist_ok=True)
    if phase == "rerun":
        arm, st = sys.argv[3].split("-")
        c = cell(arm, "fresh" if st == "fresh" else "orig", caps())
        sh = script(engine, [c], False, sys.argv[4], "-rerun")
        with heavy_turn(f"amendment 17 rerun {sys.argv[3]}"):
            subprocess.run(["/bin/bash", "-c", sh], env=os.environ.copy())
        return
    with heavy_turn(f"amendment 17 {phase} runs (2 lanes)"):
        procs = [subprocess.Popen(["/bin/bash", "-c", script(engine, c, phase == "dev")],
                                  env=os.environ.copy()) for c in lanes(phase)]
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
