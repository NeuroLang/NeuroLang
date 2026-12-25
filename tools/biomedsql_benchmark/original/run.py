"""Run one arm on the questions, one run per question, resumably.

    python run.py N|S --scored --tag TAG [--max-usd X] [--budget-dir D]
    python run.py N|S --smoke --tag TAG          # unscored harness check

``--scored``: the 544 scored questions (``questions.json``). Refuses to start
unless ``PROTOCOL.at`` exists and every file of ``FROZEN.sha256`` has its
hash. Records go to ``results/<TAG>/<ARM>.jsonl``.

``--smoke``: at most 5 development items of ``B/items.json`` that are not
among the 546 (``data/smoke_items.json``, from ``make_smoke.py``), qwen only
(refuses PQ_PROVIDER=anthropic); records go to
``results/smoke-unscored/<TAG>/<ARM>.jsonl``. Not evidence of anything.

The run stops when the cost of the records in ``--budget-dir`` (default the
TAG folder: both arms of a model) reaches ``--max-usd``, priced by
``cost.py``; and after 5 LLM errors in a row. Keys come from the
environment only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from cost import usd
from ex_score import score
from orig_common import DATA, HERE, RESULTS, gold_rows, load_questions

MAX_LLM_ERRORS = 5


def frozen_changes():
    """The files of FROZEN.sha256 whose hash differs (or which are missing)."""
    bad = []
    for line in (HERE / "FROZEN.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = HERE / name
        if not path.exists() or hashlib.sha256(
                path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    return bad


def questions(smoke):
    if smoke:
        return json.load(open(DATA / "smoke_items.json"))[:5]
    scored = {q["id"] for q in json.load(open(HERE / "questions.json"))
              if q["scored"]}
    return [q for q in load_questions() if q["uuid"] in scored]


def records(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["N", "S"])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scored", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--budget-dir", default="")
    args = ap.parse_args()
    if args.scored:
        assert (HERE / "PROTOCOL.at").exists(), \
            "no scored call before PROTOCOL.at is committed"
        changed = frozen_changes()
        assert not changed, f"files changed since the freeze: {changed}"
        folder = RESULTS / args.tag
    else:
        assert os.environ.get("PQ_PROVIDER") != "anthropic", \
            "the smoke test runs on qwen only"
        assert os.environ.get("PQ_MODEL") == "qwen-3.8-27b", \
            "the smoke test runs on qwen-3.8-27b only"
        folder = RESULTS / "smoke-unscored" / args.tag
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / f"{args.arm}.jsonl"
    budget = Path(args.budget_dir) if args.budget_dir else folder
    todo_all = questions(args.smoke)
    seen = {r["id"] for r in records(out_path)}
    todo = [q for q in todo_all if q["uuid"] not in seen]
    if not todo:
        print("nothing to run")
        return
    if args.arm == "S":
        from agents import SqlArm
        run = SqlArm().run
    else:
        from agents import DatalogArm
        run = DatalogArm().run
    failures = 0
    with open(out_path, "a") as out:
        for q in todo:
            spent = sum(usd(r["usage"]) for f in budget.glob("*.jsonl")
                        for r in records(f))
            if args.max_usd and spent >= args.max_usd:
                print(f"budget {args.max_usd} USD reached ({spent:.2f})")
                break
            if failures >= MAX_LLM_ERRORS:
                print(f"{failures} LLM errors in a row: stopping; a new run "
                      "resumes here")
                break
            rec = {"id": q["uuid"], "template": q["template_uuid"],
                   "arm": args.arm, "smoke": args.smoke}
            rec.update(run(q["question"]))
            ran = rec.get("final_query") is not None and "rows" in rec
            rows = rec.pop("rows", [])
            rec.update(score(q["uuid"], gold_rows(q),
                             [tuple(r) for r in rows], ran))
            rec["n_gold"] = len(gold_rows(q))
            rec["rows_head"] = [list(map(str, r)) for r in rows[:20]]
            failures = failures + 1 if rec["error"].startswith(
                "LLMError") else 0
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()
            print(f"{args.arm} {q['uuid']}: EX {rec['ex']} JAC "
                  f"{rec['jaccard']:.2f} rows {rec['rows']}/{rec['n_gold']} "
                  f"steps {rec['steps']} {rec['seconds']}s "
                  f"{rec['error'][:80]}", flush=True)


if __name__ == "__main__":
    main()
