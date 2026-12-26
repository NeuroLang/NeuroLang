"""The runs of PROTOCOL.md, Amendment 26: qwen-3.8-27b only, on this Mac, at most four clients.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend26_runs.py dev|scored EARLIER_ENGINE_DIR NEW_ENGINE_DIR ) &

Arms: s1ep (SQL with the advice), qgt (the NeuroLang of Amendment 25), qgs (the same with the new syntax). Reuses the cells
and the watchdog of amend23_runs.py. Development needs PROTOCOL26.at, the scored runs also APPROVED26. A relaunch resumes.
Results: results/qwen38-27b-ilaas-a26-<arm>[-r<k>]/[dev/].
"""
import json
import shutil
import sys
import threading
from pathlib import Path

import amend23_runs as a23
from heavy import heavy_turn

HERE = a23.HERE
SQL = {"PQ_SQL_RULES": "explicit"}
a23.TAG = "qwen38-27b-ilaas-a26-"
a23.SET = a23.SET | {"PQ_SET": "n5"}
a23.UNSET += " PQ_A25_ADVICE PQ_A25_PARTS PQ_A26_GIVEN"
PARTS = a23.QG | {"PQ_A25_PARTS": "1"}
a23.ARMS = {"s1ep": ("S1", SQL | {"PQ_A25_ADVICE": "1"}), "qgt": ("S2", PARTS), "qgs": ("S2", PARTS | {"PQ_A26_GIVEN": "1"})}
a23.questions = lambda split: [q for q in json.load(open(HERE / "questions_n5.json")) if q["split"] == split]
DEV = [[("s1ep", 1)], [("qgt", 1)], [("qgs", 1)]]
SCORED = [[("qgs", 1), ("qgt", 1)], [("qgt", 2), ("qgs", 2)], [("qgs", 3), ("qgt", 3)], [("s1ep", 1), ("s1ep", 2), ("s1ep", 3)]]


def main():
    phase = sys.argv[1]
    assert phase in ("dev", "scored")
    assert (HERE / "PROTOCOL26.at").exists(), "no model call before PROTOCOL26.at"
    assert phase == "dev" or (HERE / "APPROVED26").exists(), "no scored call before the user's approval"
    old, new = (Path(d).resolve() / "tools/biomedsql_benchmark/probquery" for d in sys.argv[2:4])
    for pq in (old, new):
        # run_cell starts n3_run.py: in the engines' folders that name is this amendment's a26_run.py
        (pq / "n5").mkdir(exist_ok=True)
        shutil.copy(HERE / "a26_run.py", pq / "n3_run.py")
        for f in ("amend23_replay.py", "a25_run.py", "n5/given_syntax.py", "questions_n5.json", "gold_n5.json"):
            shutil.copy(HERE / f, pq / f)
    a23.LOGS.mkdir(exist_ok=True)
    with heavy_turn(f"amendment 26 {phase} runs (qwen)"):
        ts = [threading.Thread(target=lambda lane=lane: [
            a23.run_cell(old if a == "qgt" else new, a, k, phase == "dev") for a, k in lane])
            for lane in (DEV if phase == "dev" else SCORED)]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
