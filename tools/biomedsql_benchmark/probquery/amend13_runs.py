"""The runs of PROTOCOL.md, amendment 13, on this Mac: one turn of the shared
heavy-job lock (heavy.py), three lanes at once (at most four clients against
ILAAS, in total with amendment 12's, which must have finished and released its
turn first: the lock enforces the order, and the driver refuses to start while
an ``amend12_runs.py`` process lives).

    nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend13_runs.py scored ENGINE_DIR &       # ENGINE_DIR: /private/tmp/nl-a13-engine/tools/biomedsql_benchmark/probquery
    ... python amend13_runs.py rerun ENGINE_DIR        # the LLMError questions, once

Lanes of ``scored`` (each cell resumes at its first question without a record;
a lane stops after 5 LLM errors in a row, run.py's rule; relaunching the same
command continues it):
  1. S2-orig, first half of the 143 scored questions   (the NeuroLang build in ENGINE_DIR)
  2. S2-orig, second half (folder ...-s2orig-original-r)  (the same build)
  3. S0 (this folder; one call per question)
The key. ILAAS_API_KEY is exported by KEYFILE and is loaded ONLY in the
subshell of each client process (``. KEYFILE``), never in this driver's
environment, never printed or logged; sourcing resets PATH, so every binary is
called by its full path. The driver prints no environment. If the file is
renamed again, edit KEYFILE below.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from heavy import heavy_turn

KEYFILE = "~/.secrets_env"
HERE = Path(__file__).resolve().parent
UV = "/usr/local/bin/uv"
LOGS = Path("/private/tmp/nla13_logs")
T = "qwen38-27b-ilaas-"
QWEN = {"PQ_MODEL": "qwen-3.8-27b", "PQ_BASE_URL": "https://devllm.ilaas.fr/v1",
        "PQ_API_KEY_ENV": "ILAAS_API_KEY"}
UNSET = ("unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT "
         "PQ_CODE_RULES PQ_SET PQ_SQL_RULES PQ_RESULTS_TAG")


def scored_ids():
    return [q["id"] for q in json.load(open(HERE / "questions.json"))
            if q["split"] == "scored"]


def cells(engine):
    ids = scored_ids()
    half = len(ids) // 2
    return [(engine, "S2", T + "s2orig-original", ids[:half]),
            (engine, "S2", T + "s2orig-original-r", ids[half:]),
            (HERE, "S0", T + "s0-original", None)]


def client(folder, arm, tag, ids):
    """The shell command of one client: the key is sourced in its subshell only.
    Results go to the cell's folder of this checkout (ENGINE_DIR/results is a link)."""
    return (f"cd {folder} && ( . {KEYFILE} >/dev/null 2>&1; {UNSET}; "
            f"export PQ_MODEL={QWEN['PQ_MODEL']} PQ_BASE_URL={QWEN['PQ_BASE_URL']} "
            f"PQ_API_KEY_ENV={QWEN['PQ_API_KEY_ENV']} PQ_RESULTS_TAG={tag}; "
            f"exec {UV} run --no-sync --with duckdb --with psutil python run.py {arm} "
            f"--no-lock" + (f" --ids {','.join(ids)}" if ids else "")
            + f" > {LOGS}/{tag}.log 2>&1 )")


def preflight():
    """One short request, in the subshell that holds the key."""
    sh = (f". {KEYFILE} >/dev/null 2>&1; cd {HERE}; exec {UV} run --no-sync "
          f"--with duckdb python amend13_runs.py _preflight")
    r = subprocess.run(["/bin/bash", "-c", sh], capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode:
        sys.exit("preflight failed: " + r.stderr.strip()[-300:])


def _preflight():
    import arms
    arms.MODEL, arms.BASE_URL = QWEN["PQ_MODEL"], QWEN["PQ_BASE_URL"]
    arms.API_KEY_ENV, arms.OPENROUTER = QWEN["PQ_API_KEY_ENV"], False
    _, c = arms.openrouter_client()
    reply = c.complete([{"role": "user", "content": "Answer with one word: ok"}])
    print(f"preflight {arms.MODEL}: {reply.text.strip()[:20]!r}")


def failed_ids(tag):
    out = []
    for suffix in ("", "-r"):
        path = HERE / "results" / (tag + suffix) / ("S0.jsonl" if "s0" in tag else "S2.jsonl")
        if path.exists():
            out += [r["id"] for r in map(json.loads, open(path))
                    if r["error"].startswith("LLMError")]
    return out


def main():
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve() if sys.argv[2:] else HERE
    if phase == "_preflight":
        return _preflight()
    assert phase in ("scored", "rerun")
    if subprocess.run(["pgrep", "-f", "amend12_runs.py"], capture_output=True).stdout.strip():
        sys.exit("amendment 12's runs are still alive: wait for them to finish")
    LOGS.mkdir(exist_ok=True)
    preflight()
    with heavy_turn(f"amendment 13 {phase} runs (3 lanes)"):
        procs = []
        for folder, arm, tag, ids in cells(engine):
            if phase == "rerun":
                ids = failed_ids(T + ("s0-original" if arm == "S0" else "s2orig-original"))
                if not ids:
                    continue
                tag = tag[:-2] if tag.endswith("-r") else tag
                tag += "-rerun"
                if any(p[0] == tag for p in procs):
                    continue    # the two S2 halves rerun together, once
                procs.append((tag, subprocess.Popen(
                    ["/bin/bash", "-c", client(folder, arm, tag, ids)],
                    env=os.environ.copy())))
                continue
            procs.append((tag, subprocess.Popen(
                ["/bin/bash", "-c", client(folder, arm, tag, ids)],
                env=os.environ.copy())))
        for _, p in procs:
            p.wait()


if __name__ == "__main__":
    main()
