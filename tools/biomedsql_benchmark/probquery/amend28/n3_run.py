"""Amendment 28: the run.py of the engine's folder on questions_n28.json, with results in this folder. Started by runs28.py,
under the name that amend23_runs.run_cell starts. Nothing is written in the engine's folder.

    PQ_A28_ENGINE    the probquery folder of the engine, read only: arms, agents, tables' description and guidance come from it
    PQ_A28_ALONE     for S0: the prompt of alone28.py
    PQ_A28_CAP       USD: a cell stops once its file has cost it (Sonnet only)
The agents' prompts are those of Amendment 27 (a26_run.py there, PQ_A25_ADVICE, PQ_A25_PARTS, PQ_A26_GIVEN), word for word.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]      # the engine's files first
sys.path.insert(0, os.environ["PQ_A28_ENGINE"])


def setup():
    import arms
    arms.qfile = lambda stem: HERE / f"{stem}_{arms.SET}.json"
    import a26_run  # noqa: F401  (n3_harness, the guidance of the arms)
    import run
    run.HERE = HERE
    import alone28
    import sonnet_alone
    sonnet_alone.run = alone28.run
    return run


if __name__ == "__main__":
    from amend28_guard import outcomes_closed
    outcomes_closed()
    assert os.environ["PQ_SET"] == "n28"
    if os.environ.get("PQ_A28_CAP"):
        sys.argv += ["--max-usd", os.environ["PQ_A28_CAP"]]
    setup().main()
