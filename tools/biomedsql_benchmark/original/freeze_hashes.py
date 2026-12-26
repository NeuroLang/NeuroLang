"""The sha256 of the files that ``run.py --scored`` checks.

    python freeze_hashes.py            # writes results/hashes_now.txt
    python freeze_hashes.py --freeze   # writes FROZEN.sha256 (at the freeze only)
    python freeze_hashes.py --r2 [--freeze]   # the second freeze
                                     # (PROTOCOL_R2.md): FILES_R2, written to
                                     # results/r2-e8c166cac/hashes_now.txt or
                                     # FROZEN_R2.sha256

Names are relative to this folder, the format of ``sha256sum``.
"""

import sys

from orig_common import HERE, RESULTS, sha256

FILES = [
    "questions.json", "schema.txt", "agents.py", "ex_score.py", "run.py",
    "nl_engine.py", "tables.py", "orig_common.py", "cost.py",
    "../probquery/arms.py", "results/prompts/S_system_prompt.txt",
    "results/prompts/N_system_prompt.txt",
    "results/prompts/N_syntax_reference.txt", "PROTOCOL.md", "ENGINE",
    "oracle_nl.py", "ties.py", "results/ties.txt", "leaks.py",
    "analysis.py", "margaret/agent.sbatch",
]
# The second freeze: the same files, with its engine, protocol amendment,
# run wrapper and job script in place of ENGINE and margaret/agent.sbatch.
FILES_R2 = [f for f in FILES if f not in ("ENGINE", "margaret/agent.sbatch")
            ] + ["ENGINE_R2", "PROTOCOL_R2.md", "run_r2.py",
                 "margaret/agent_r2.sbatch"]


def main(*args):
    r2 = "--r2" in args
    text = "".join(f"{sha256(HERE / name)}  {name}\n"
                   for name in (FILES_R2 if r2 else FILES))
    if r2:
        path = HERE / "FROZEN_R2.sha256" if "--freeze" in args else (
            RESULTS / "r2-e8c166cac" / "hashes_now.txt")
    else:
        path = HERE / "FROZEN.sha256" if "--freeze" in args else (
            RESULTS / "hashes_now.txt")
    path.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main(*sys.argv[1:])
