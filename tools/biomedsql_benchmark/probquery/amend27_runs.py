"""The runs of PROTOCOL.md, Amendment 27, on this Mac: Sonnet 5.5 (Anthropic API) and qwen-3.8-27b (ILAAS, 0 USD).

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend27_runs.py dev|scored sonnet|qwen ENGINE_DIR ) &

Arms: s1ep (SQL with the advice), qgs (NeuroLang where // always means "given"), for each model. Reuses the cells and the
watchdog of amend23_runs.py. Every call, development included, needs PROTOCOL27b.at and APPROVED27. The two models run side by
side, each file of Sonnet in its own lane, Qwen in four. Each Sonnet file stops at its cap; the caps leave MARGIN USD under
STOP_USD for the calls in flight. A relaunch resumes.
The stop rule: a guard reads the records of NeuroLang as they come. At an internal error of the engine, or when amend27/STOP
exists, it writes amend27/STOP, ends every cell and exits; the other runner sees the file and does the same. An alarm that is not
the language's fault goes into amend27/CLEARED as "<file> <id>", with its reason in amend27/ALARMS.md, and STOP is removed.
Results: results/<model>-a27-<arm>[-r<k>]/[dev/].
"""
import builtins
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import psutil

import amend23_runs as a23
from amend18_sonnet_runs import SONNET
from heavy import heavy_turn

HERE = a23.HERE
CAPS = {"dev": {"s1ep": 0.6, "qgs": 0.9}, "scored": {"s1ep": 4.75, "qgs": 6.25}}    # USD, one file of Sonnet
CAP = sum(CAPS["dev"].values()) + 3 * sum(CAPS["scored"].values())
STOP_USD = 36.0
MARGIN = STOP_USD - CAP
STOP, CLEARED = HERE / "amend27/STOP", HERE / "amend27/CLEARED"
SQL = {"PQ_SQL_RULES": "explicit", "PQ_A25_ADVICE": "1"}
NL = a23.QG | {"PQ_A25_PARTS": "1", "PQ_A26_GIVEN": "1"}
MODELS = {"sonnet": ("sonnet55-anthropic-a27-", SONNET), "qwen": ("qwen38-27b-ilaas-a27-", {})}
a23.TAG = ""
a23.SET = a23.SET | {"PQ_SET": "n6"}
a23.UNSET += " PQ_A25_ADVICE PQ_A25_PARTS PQ_A26_GIVEN PQ_A27_CAP"
a23.questions = lambda split: [q for q in json.load(open(HERE / "questions_n6.json")) if q["split"] == split]


def internal_error(r):
    """Whether NeuroLang met an internal error in record *r*: in a tool call, or on the final program."""
    name = re.match(r"(\w+):", r.get("error") or "")
    return any("Internal error" in str(s.get("result")) for s in r.get("log") or []) or bool(
        name and isinstance(getattr(builtins, name[1], None), type))


def alarms():
    cleared = set(CLEARED.read_text().splitlines()) if CLEARED.exists() else set()
    for p in sorted(HERE.glob("results/*-a27-qgs*/**/S2.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.endswith("}") else {}
            name = f"{p.relative_to(HERE / 'results')} {r.get('id')}"
            if internal_error(r) and name not in cleared:
                yield name


def guard():
    while True:
        found = next(alarms(), None)
        if found and not STOP.exists():
            STOP.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} internal error: {found}\n")
        if STOP.exists():
            print("stopped:", STOP.read_text(), flush=True)
            for p in psutil.Process().children(recursive=True):
                try:
                    p.send_signal(signal.SIGKILL)
                except psutil.NoSuchProcess:
                    pass
            os._exit(3)
        time.sleep(3)


def main():
    phase, model, pq = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve() / "tools/biomedsql_benchmark/probquery"
    assert phase in CAPS and model in MODELS
    for f in ("PROTOCOL27b.at", "APPROVED27"):
        assert (HERE / f).exists(), f"no model call before {f}"
    # run_cell starts n3_run.py: in the engine's folder that name is this amendment's a27_run.py
    shutil.copy(HERE / "a27_run.py", pq / "n3_run.py")
    for f in ("a26_run.py", "a25_run.py", "amend23_replay.py", "n5/given_syntax.py", "questions_n6.json", "gold_n6.json"):
        shutil.copy(HERE / f, pq / f)
    tag, env = MODELS[model]
    a23.ARMS = {tag + arm: (prog, extra | env | ({"PQ_A27_CAP": str(CAPS[phase][arm])} if model == "sonnet" else {}))
                for arm, prog, extra in (("s1ep", "S1", SQL), ("qgs", "S2", NL))}
    a23.LOGS.mkdir(exist_ok=True)
    cells = [(a, k) for k in ((1,) if phase == "dev" else (1, 2, 3)) for a in ("qgs", "s1ep")]
    lanes = [[c] for c in cells] if model == "sonnet" else [cells[i::4] for i in range(4)]
    threading.Thread(target=guard, daemon=True).start()
    with heavy_turn(f"amendment 27 {phase} runs (qwen)") if model == "qwen" else nullcontext():
        ts = [threading.Thread(target=lambda lane=lane: [
            a23.run_cell(pq, tag + a, k, phase == "dev") for a, k in lane]) for lane in lanes if lane]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
