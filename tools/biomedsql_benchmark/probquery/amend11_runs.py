"""The scored runs of PROTOCOL.md, amendment 11, on this Mac: one turn of the
shared heavy-job lock (heavy.py) for all of them, four lanes at once (at most
four clients against ILAAS).

    OPENROUTER_API_KEY="$(zsh -ic 'printf "\\n%s\\n" "$OPENROUTER_API_KEY"' | tail -n 1)" \\
      nohup /bin/bash -c '. ~/.secret_env >/dev/null 2>&1; \\
      /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend11_runs.py ENGINE_DIR [--rehearse IDS]' &

(the OpenRouter key is read before ~/.secret_env, which breaks PATH, is
sourced). First one request per provider (``preflight``): the runs start
only if both answer. ``--rehearse P1a-6,P1b-6`` runs every lane on those dev
questions into folders ``rehearsal-<tag>`` (deleted after the check). An
interrupted lane is relaunched the same way: each cell resumes at its first
question without a record.

ENGINE_DIR is the probquery folder of the S2 build (NeuroLang e3ff28833 with
the biomedsql engine and this harness, its own uv environment); results go to
this folder's results/ (ENGINE_DIR/results is a link to it). Each lane runs
its cells one after the other; logs in /private/tmp/nlca_logs/.

* lane 1: S2 Q0 original (143), then the first half of S2 QG original;
* lane 2: S2 QG fresh (136), then the second half of S2 QG original (into
  the folder ...-qg-original-r);
* lane 3: qwen-3.8-27b S1 original, S1 fresh, S4 run A original, S4 run B
  original, S4 run B fresh;
* lane 4: Sonnet 5.5 S4 run A original, run B original, run B fresh.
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
QWEN = {"PQ_MODEL": "qwen-3.8-27b", "PQ_BASE_URL": "https://devllm.ilaas.fr/v1",
        "PQ_API_KEY_ENV": "ILAAS_API_KEY"}
QG = {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1"}
B = {"PQ_CODE_RULES": "guidance"}
FRESH = {"PQ_SET": "fresh"}


def cell(arm, tag, env, ids=None):
    return arm, tag, env, ids


def lanes(engine):
    scored = [q["id"] for q in json.load(open(HERE / "questions.json"))
              if q["split"] == "scored"]
    half = len(scored) // 2
    t = "qwen38-27b-ilaas-"
    return [
        (engine, [cell("S2", t + "q0-original", QWEN),
                  cell("S2", t + "qg-original", QWEN | QG, scored[:half])]),
        (engine, [cell("S2", t + "qg-fresh", QWEN | QG | FRESH),
                  cell("S2", t + "qg-original-r", QWEN | QG, scored[half:])]),
        (HERE, [cell("S1", t + "s1-original", QWEN),
                cell("S1", t + "s1-fresh", QWEN | FRESH),
                cell("S4", t + "s4a-original", QWEN),
                cell("S4", t + "s4b-original", QWEN | B),
                cell("S4", t + "s4b-fresh", QWEN | B | FRESH)]),
        (HERE, [cell("S4", "sonnet-s4a-original", {}),
                cell("S4", "sonnet-s4b-original", B),
                cell("S4", "sonnet-s4b-fresh", B | FRESH)]),
    ]


def script(folder, cells, rehearse=""):
    """The shell commands of a lane."""
    lines = [f"cd {folder}"]
    for arm, tag, env, ids in cells:
        unset = "unset PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE " \
                "PQ_INSPECT PQ_CODE_RULES PQ_SET PQ_SQL_RULES"
        if rehearse:
            tag, ids = "rehearsal-" + tag, rehearse.split(",")
        exports = " ".join(f"{k}={v}" for k, v in
                           (env | {"PQ_RESULTS_TAG": tag}).items())
        extra = " --with psutil" if arm == "S4" else ""
        lines.append(
            f"( {unset}; export {exports}; {UV} run --no-sync --with duckdb"
            f"{extra} python run.py {arm} --no-lock"
            + (" --dev" if rehearse else "")
            + (f" --ids {','.join(ids)}" if ids else "")
            + f" > {LOGS}/{tag}.log 2>&1 )")
    return "\n".join(lines)


def preflight():
    """One short request to each provider; raises if one fails."""
    import arms
    from neurolang_apps.utils.llm.providers import LLMError  # noqa: F401

    for env in (QWEN, {}):
        saved = {k: (getattr(arms, k)) for k in
                 ("MODEL", "BASE_URL", "API_KEY_ENV", "OPENROUTER")}
        arms.MODEL = env.get("PQ_MODEL", "anthropic/claude-sonnet-5.5")
        arms.BASE_URL = env.get("PQ_BASE_URL", "https://openrouter.ai/api/v1")
        arms.API_KEY_ENV = env.get("PQ_API_KEY_ENV", "OPENROUTER_API_KEY")
        arms.OPENROUTER = "openrouter.ai" in arms.BASE_URL
        try:
            _, client = arms.openrouter_client()
            reply = client.complete([{"role": "user",
                                      "content": "Answer with one word: ok"}])
            print(f"preflight {arms.MODEL}: {reply.text.strip()[:20]!r}, "
                  f"retries {client.retries}", flush=True)
        finally:
            for k, v in saved.items():
                setattr(arms, k, v)


def main():
    engine = Path(sys.argv[1]).resolve()
    rehearse = sys.argv[3] if sys.argv[2:3] == ["--rehearse"] else ""
    LOGS.mkdir(exist_ok=True)
    preflight()
    with heavy_turn("amendment 11 scored runs (4 lanes)"):
        procs = [subprocess.Popen(["/bin/bash", "-c",
                                   script(folder, cells, rehearse)],
                                  env=os.environ.copy())
                 for folder, cells in lanes(engine)]
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
