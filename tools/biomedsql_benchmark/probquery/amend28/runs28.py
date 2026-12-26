"""The runs of Amendment 28, on this Mac: qwen-3.8-27b (ILAAS, 0 USD); Sonnet 5.5, the primary model.

    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --project ENGINE_DIR --with duckdb --with psutil \\
      python runs28.py dev|scored qwen|sonnet ENGINE_DIR ) &
    python runs28.py failures                  # NeuroLang records without the reference answer, not listed before; no call

Arms: alone, alonebase, nl, sql. Modelled on amend27_runs.py: the cells and the watchdog of amend23_runs.py, at most four
clients, a relaunch resumes. No call before PROTOCOL28.at and APPROVED28, unless every file of FROZEN.sha256 is unchanged, the
engine is that of ENGINE and the outcomes cannot be read. Sonnet needs APPROVED28_SONNET too, runs alone and nl once, and each of
its files stops at its cap.
The stop rule: a guard reads the records of NeuroLang as they come. At an internal error of the engine, or when STOP exists, it
writes STOP, ends every cell and exits. An alarm that is not the language's fault goes into CLEARED as "<file> <id>", with its
reason in ALARMS.md, and STOP is removed. ``failures`` compares with the reference only; it reads no outcome.
Results: results/<model>-a28-<arm>[-r<k>]/[dev/].
"""
import json
import os
import signal
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import amend28_guard as guard28

HERE = Path(__file__).resolve().parent
PQ = Path.home() / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery"
SQL = {"PQ_SQL_RULES": "explicit", "PQ_A25_ADVICE": "1"}                                        # as amend27_runs.py
NL = {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1", "PQ_A25_PARTS": "1", "PQ_A26_GIVEN": "1"}          # as amend27_runs.py
ARMS = {"alone": ("S0", {"PQ_A28_ALONE": "plain"}), "alonebase": ("S0", {"PQ_A28_ALONE": "base"}), "nl": ("S2", NL), "sql": ("S1", SQL)}
CAPS = {"dev": {"alone": 0.8, "nl": 1.2}, "scored": {"alone": 8.4, "nl": 13.2}}    # USD, one file of Sonnet; 23.60 in all


def plan(model, phase):
    """The lanes: lists of (arm, run), each lane one client."""
    runs = (1, 2, 3) if phase == "scored" and model == "qwen" else (1,)
    if model == "sonnet":
        return [[(a, 1)] for a in CAPS[phase]]
    return [[(a, k) for k in runs] for a in ARMS]


def close(a, g):
    return a is not None and abs(a - g) <= min(max(0.05 * g, 1e-4), 0.01)        # score_lists.close


def failures():
    gold = json.load(open(HERE / "gold_n28.json"))
    text = {q["id"]: q["question"] for q in json.load(open(HERE / "questions_n28.json"))}
    seen = HERE / "results/failures_seen.txt"
    old = set(seen.read_text().splitlines()) if seen.exists() else set()
    for p in sorted(HERE.glob("results/*-a28-nl*/**/S2.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.endswith("}") else None
            name = r and f"{p.parent.relative_to(HERE / 'results')} {r['id']}"
            if r and name not in old and not close(r["answer"], gold[r["id"]]["gold"]):
                print(f"\n## {name}: {r['answer']}, reference {gold[r['id']]['gold']:.6g}\n{text[r['id']]}\n{r.get('final_query')}\n{r.get('error') or ''}")
                with seen.open("a") as f:
                    f.write(name + "\n")


def guard():
    import psutil
    while True:
        found = next(guard28.alarms(), None)
        if found and not guard28.STOP.exists():
            guard28.STOP.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} internal error: {found}\n")
        if guard28.STOP.exists():
            print("stopped:", guard28.STOP.read_text(), flush=True)
            for p in psutil.Process().children(recursive=True):
                try:
                    p.send_signal(signal.SIGKILL)
                except psutil.NoSuchProcess:
                    pass
            os._exit(3)
        time.sleep(3)


def cells(a23, model, phase, engine):
    """The settings of amend23_runs.py for these runs."""
    from amend11_runs import QWEN
    from amend18_sonnet_runs import SONNET
    tag, env = {"qwen": ("qwen38-27b-ilaas-a28-", QWEN), "sonnet": ("sonnet55-anthropic-a28-", SONNET)}[model]
    a23.TAG, a23.RES, a23.QWEN = tag, HERE / "results", env
    a23.UV = f"/usr/local/bin/uv --project {engine}"
    a23.SET = {"PQ_SET": "n28", "PQ_N3_TABLES": str(a23.TABLES), "PYTHONDONTWRITEBYTECODE": "1",
               "PQ_A28_ENGINE": str(engine / "tools/biomedsql_benchmark/probquery")}
    a23.UNSET += " PQ_A25_ADVICE PQ_A25_PARTS PQ_A26_GIVEN PQ_A27_CAP PQ_A28_ALONE PQ_A28_CAP"
    a23.questions = lambda split: [q for q in json.load(open(HERE / "questions_n28.json")) if q["split"] == split]
    a23.ARMS = {a: (prog, extra | ({"PQ_A28_CAP": str(CAPS[phase][a])} if model == "sonnet" and a in CAPS[phase] else {}))
                for a, (prog, extra) in ARMS.items()}


def main():
    if sys.argv[1] == "failures":
        return failures()
    phase, model, engine = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    assert phase in CAPS and model in ("qwen", "sonnet")
    guard28.allowed(model, engine)
    sys.dont_write_bytecode = True
    sys.path.append(str(PQ))
    import amend23_runs as a23
    from heavy import heavy_turn
    cells(a23, model, phase, engine)
    a23.LOGS.mkdir(exist_ok=True)
    threading.Thread(target=guard, daemon=True).start()
    with heavy_turn(f"amendment 28 {phase} runs (qwen)") if model == "qwen" else nullcontext():
        ts = [threading.Thread(target=lambda lane=lane: [a23.run_cell(HERE, a, k, phase == "dev") for a, k in lane]) for lane in plan(model, phase)]
        [t.start() for t in ts]
        [t.join() for t in ts]


if __name__ == "__main__":
    main()
