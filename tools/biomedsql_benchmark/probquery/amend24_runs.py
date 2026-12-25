"""The runs of PROTOCOL.md, Amendment 24.

    python amend24_runs.py plan                                   # writes results/amend24_plan.txt, no model call
    ( . ~/.secrets_env >/dev/null 2>&1; nohup /usr/local/bin/uv run --no-sync --with duckdb --with psutil \\
      python amend24_runs.py dev|1|2|3 ENGINE_DIR ) &             # guided NeuroLang, qwen-3.8-27b, on this Mac

Reuses the cells and the watchdog of amend23_runs.py. Nothing starts before PROTOCOL24.at exists. Runs 2 and 3 and the
Sonnet cells start only if the reading of run 1 allows it (Amendment 24). A relaunch resumes.
Results: results/qwen38-27b-ilaas-a24-qg[-r<k>]/[dev/].
"""
import json
import shutil
import sys
from pathlib import Path

import amend23_runs as a23
from heavy import heavy_turn

HERE, RES = a23.HERE, a23.RES
CAP = 24    # USD, all the paid calls of this amendment
PRICES = {"qg": "sonnet55-anthropic-a19-qg/S2.jsonl", "s1e": "sonnet55-anthropic-a19-s1e/S1.jsonl",
          "s3": "sonnet55-anthropic-a18-s3/S3.jsonl"}


def plan():
    n = len(a23.questions("scored"))
    lines = ["# Amendment 24 plan (amend24_runs.py plan; no model call)", f"{n} scored questions, one run on Sonnet 5.5",
             "price = mean list price per question of the same model and arm in an earlier amendment"]
    total = 0
    for arm, f in PRICES.items():
        cs = [r["usage"]["list_cost"] for r in map(json.loads, open(RES / f)) if "list_cost" in r.get("usage", {})]
        m = sum(cs) / len(cs)
        total += m * n
        lines.append(f"  sonnet {arm:3s} {m:.4f} USD x {n} = {m * n:5.2f} USD   ({f})")
    lines += [f"  total {total:.2f} USD; cap {CAP} USD over all paid calls", "  qwen: billed 0 USD (ILAAS)"]
    (RES / "amend24_plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if sys.argv[1] == "plan":
        return plan()
    phase, engine = sys.argv[1], Path(sys.argv[2]).resolve()
    assert phase in ("dev", "1", "2", "3")
    assert (HERE / "PROTOCOL24.at").exists(), "no model call before PROTOCOL24.at"
    a23.TAG = "qwen38-27b-ilaas-a24-"
    pq = engine / "tools/biomedsql_benchmark/probquery" if (engine / "tools").exists() else engine
    # run_cell starts n3_run.py: in the engine's folder that name is this amendment's a24_run.py
    shutil.copy(HERE / "a24_run.py", pq / "n3_run.py")
    shutil.copy(HERE / "amend23_replay.py", pq / "amend23_replay.py")
    a23.LOGS.mkdir(exist_ok=True)
    with heavy_turn(f"amendment 24 run {phase} (qwen, NeuroLang master)"):
        a23.run_cell(pq, "qg", 0 if phase == "dev" else int(phase), phase == "dev")


if __name__ == "__main__":
    main()
