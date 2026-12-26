"""The runs of PROTOCOL.md, Amendment 27, on this Mac: Sonnet 5.5 (Anthropic API) and qwen-3.8-27b (ILAAS, 0 USD).

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend27_runs.py dev|scored ENGINE_DIR ) &

Arms: s1ep (SQL with the advice), qgs (NeuroLang where // always means "given"), for each model. Reuses the cells and the
watchdog of amend23_runs.py. Every call, development included, needs PROTOCOL27.at and APPROVED27. At most four clients. Each
Sonnet file stops at its cap; the caps add up to CAP. A relaunch resumes.
Results: results/<model>-a27-<arm>[-r<k>]/[dev/].
"""
import json
import shutil
import sys
import threading
from pathlib import Path

import amend23_runs as a23
from amend18_sonnet_runs import SONNET
from heavy import heavy_turn

HERE = a23.HERE
CAPS = {"dev": {"s1ep": 0.6, "qgs": 0.9}, "scored": {"s1ep": 5.0, "qgs": 6.5}}    # USD, one file of Sonnet
CAP = sum(CAPS["dev"].values()) + 3 * sum(CAPS["scored"].values())
SQL = {"PQ_SQL_RULES": "explicit", "PQ_A25_ADVICE": "1"}
NL = a23.QG | {"PQ_A25_PARTS": "1", "PQ_A26_GIVEN": "1"}
MODELS = {"sonnet": ("sonnet55-anthropic-a27-", SONNET), "qwen": ("qwen38-27b-ilaas-a27-", {})}
a23.TAG = ""
a23.SET = a23.SET | {"PQ_SET": "n6"}
a23.UNSET += " PQ_A25_ADVICE PQ_A25_PARTS PQ_A26_GIVEN PQ_A27_CAP"
a23.questions = lambda split: [q for q in json.load(open(HERE / "questions_n6.json")) if q["split"] == split]
SCORED = [[("sonnet", "qgs", k) for k in (1, 2, 3)], [("sonnet", "s1ep", k) for k in (1, 2, 3)],
          [("qwen", "qgs", k) for k in (1, 2, 3)], [("qwen", "s1ep", k) for k in (1, 2, 3)]]


def main():
    phase, pq = sys.argv[1], Path(sys.argv[2]).resolve() / "tools/biomedsql_benchmark/probquery"
    assert phase in CAPS
    for f in ("PROTOCOL27.at", "APPROVED27"):
        assert (HERE / f).exists(), f"no model call before {f}"
    # run_cell starts n3_run.py: in the engine's folder that name is this amendment's a27_run.py
    shutil.copy(HERE / "a27_run.py", pq / "n3_run.py")
    for f in ("a26_run.py", "a25_run.py", "amend23_replay.py", "n5/given_syntax.py", "questions_n6.json", "gold_n6.json"):
        shutil.copy(HERE / f, pq / f)
    a23.ARMS = {tag + arm: (prog, env | model | ({"PQ_A27_CAP": str(CAPS[phase][arm])} if m == "sonnet" else {}))
                for m, (tag, model) in MODELS.items() for arm, prog, env in (("s1ep", "S1", SQL), ("qgs", "S2", NL))}
    a23.LOGS.mkdir(exist_ok=True)
    lanes = SCORED if phase == "scored" else [[lane[0]] for lane in SCORED]
    with heavy_turn(f"amendment 27 {phase} runs"):
        ts = [threading.Thread(target=lambda lane=lane: [
            a23.run_cell(pq, MODELS[m][0] + a, k, phase == "dev") for m, a, k in lane]) for lane in lanes]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
