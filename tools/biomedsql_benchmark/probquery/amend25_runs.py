"""The runs of PROTOCOL.md, Amendment 25: qwen-3.8-27b only, on this Mac, at most four clients.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend25_runs.py dev|scored OLD_ENGINE_DIR NEW_ENGINE_DIR ) &

Arms: s1e and s1ep (SQL), qg (old engine), qgt (new engine, guidance in two parts). Reuses the cells and the watchdog of amend23_runs.py. Nothing
starts before PROTOCOL25b.at exists. There is no paid lane here. A relaunch resumes.
Results: results/qwen38-27b-ilaas-a25-<arm>[-r<k>]/[dev/].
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
a23.TAG = "qwen38-27b-ilaas-a25-"
a23.SET = a23.SET | {"PQ_SET": "n4"}
a23.UNSET += " PQ_A25_ADVICE PQ_A25_PARTS"
a23.ARMS = {"s1e": ("S1", SQL), "s1ep": ("S1", SQL | {"PQ_A25_ADVICE": "1"}), "qg": ("S2", a23.QG),
            "qgt": ("S2", a23.QG | {"PQ_A25_PARTS": "1"})}
a23.questions = lambda split: [q for q in json.load(open(HERE / "questions_n4.json")) if q["split"] == split]
DEV = [[("s1e", 1)], [("s1ep", 1)], [("qg", 1)], [("qgt", 1)]]
SCORED = [[("qg", 1), ("qgt", 1)], [("qgt", 2), ("qg", 2)], [("qg", 3), ("s1e", 1), ("s1e", 2), ("s1e", 3)],
          [("qgt", 3), ("s1ep", 1), ("s1ep", 2), ("s1ep", 3)]]


def main():
    phase = sys.argv[1]
    assert phase in ("dev", "scored")
    assert (HERE / "PROTOCOL25b.at").exists(), "no model call before PROTOCOL25b.at"
    old, new = (Path(d).resolve() / "tools/biomedsql_benchmark/probquery" for d in sys.argv[2:4])
    for pq in (old, new):
        # run_cell starts n3_run.py: in the engines' folders that name is this amendment's a25_run.py
        shutil.copy(HERE / "a25_run.py", pq / "n3_run.py")
        for f in ("amend23_replay.py", "questions_n4.json", "gold_n4.json"):
            shutil.copy(HERE / f, pq / f)
    a23.LOGS.mkdir(exist_ok=True)
    with heavy_turn(f"amendment 25 {phase} runs (qwen)"):
        ts = [threading.Thread(target=lambda lane=lane: [
            a23.run_cell(old if a == "qg" else new, a, k, phase == "dev") for a, k in lane])
            for lane in (DEV if phase == "dev" else SCORED)]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
