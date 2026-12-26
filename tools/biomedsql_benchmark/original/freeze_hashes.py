"""The sha256 of the files that ``run.py --scored`` checks.

    python freeze_hashes.py            # writes results/hashes_now.txt
    python freeze_hashes.py --freeze   # writes FROZEN.sha256 (at the freeze only)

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


def main(*args):
    text = "".join(f"{sha256(HERE / name)}  {name}\n" for name in FILES)
    path = HERE / "FROZEN.sha256" if "--freeze" in args else (
        RESULTS / "hashes_now.txt")
    path.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main(*sys.argv[1:])
