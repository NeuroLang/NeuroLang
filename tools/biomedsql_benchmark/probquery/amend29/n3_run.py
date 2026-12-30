"""Amendment 29: the run.py of the engine's folder on questions_n29.json, with results in this folder. Started by runs29.py,
under the name that amend23_runs.run_cell starts. Nothing is written in the engine's folder.

    PQ_A29_ENGINE    the probquery folder of the engine, read only: arms, agents, tables' description and guidance come from it
    PQ_A29_ALONE     for S0: the prompt of alone29.py
    PQ_A29_CAP       USD: a cell stops once its file has cost it (Sonnet only)
The agents' prompts are those of Amendment 27 (a26_run.py there, PQ_A25_ADVICE, PQ_A25_PARTS, PQ_A26_GIVEN), word for word.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]      # the engine's files first
sys.path.insert(0, os.environ["PQ_A29_ENGINE"])


def setup():
    import arms
    arms.qfile = lambda stem: HERE / f"{stem}_{arms.SET}.json"
    import a26_run  # noqa: F401  (n3_harness, the guidance of the arms)
    import run
    run.HERE = HERE
    import alone29
    import sonnet_alone
    sonnet_alone.run = alone29.run
    return run


if __name__ == "__main__":
    from amend29_guard import outcomes_closed
    outcomes_closed()
    assert os.environ["PQ_SET"] == "n29"
    if os.environ.get("PQ_A29_CAP"):
        sys.argv += ["--max-usd", os.environ["PQ_A29_CAP"]]
    setup().main()
