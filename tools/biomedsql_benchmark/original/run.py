"""Run one arm on the questions, one run per question, resumably.

    python run.py N|S --scored --tag TAG [--max-usd X]
    python run.py N|S --smoke --tag TAG          # unscored harness check

``--scored``: the 544 scored questions (``questions.json``). Refuses to start
unless ``PROTOCOL.at`` exists and every file of ``FROZEN.sha256`` has its
hash. Records go to ``results/<TAG>/<ARM>.jsonl``.

``--shard K/M``: the K-th of M clients of an arm (K from 0): it takes the
questions K, K+M, ... of the fixed order and writes ``<ARM>.<K>.jsonl``; a
question with a record in any file of the arm is not run again.

**Resume.** Each question is attempted once. A start of a run is logged in
``results/<TAG>/runs.log`` (time, Slurm job, arm, shard, records, questions
left). A question without a record (the job or the node stopped) is run by
the next start. A run stops after MAX_LLM_ERRORS errors of the model's
endpoint in a row (an outage); at the next start those trailing records, and
only they, are moved to ``<ARM>[.<K>].set_aside.jsonl``, logged in
``runs.log``, and their questions attempted again. Any other record is
final, an isolated endpoint error included (no answer).

``--smoke``: at most 5 development items of ``B/items.json`` that are not
among the 546 (``data/smoke_items.json``, from ``make_smoke.py``), qwen only
(refuses PQ_PROVIDER=anthropic); records go to
``results/smoke-unscored/<TAG>/<ARM>.jsonl``. Not evidence of anything.

The scored questions are taken in one fixed random order (seed 26), the
same for both arms, so that a run stopped by its budget leaves a random
sample of questions. The run stops when the cost of the arm's records
reaches ``--max-usd`` (0: no budget), priced by ``cost.py``; and after 5
LLM errors in a row. Keys come from the environment only.
"""

import argparse
import hashlib
import json
import os
import random
import time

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
    out = [q for q in load_questions() if q["uuid"] in scored]
    random.Random(26).shuffle(out)
    return out


def records(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def log(folder, text):
    line = (f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} job "
            f"{os.environ.get('SLURM_JOB_ID', '-')} {text}")
    with open(folder / "runs.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def set_aside_outage(folder, out_path):
    """Move the trailing records of an outage (MAX_LLM_ERRORS or more
    endpoint errors in a row at the end of the file) aside; their ids."""
    recs = records(out_path)
    n = 0
    while n < len(recs) and recs[-1 - n]["error"].startswith("LLMError"):
        n += 1
    if n < MAX_LLM_ERRORS:
        return []
    keep, aside = recs[:-n], recs[-n:]
    with open(out_path.with_suffix(".set_aside.jsonl"), "a") as f:
        f.writelines(json.dumps(r, default=str) + "\n" for r in aside)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in keep))
    tmp.replace(out_path)
    ids = [r["id"] for r in aside]
    log(folder, f"{out_path.name}: {n} trailing endpoint errors set aside "
                f"and attempted again: {' '.join(ids)}")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["N", "S"])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scored", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    k, m = map(int, args.shard.split("/"))
    assert 0 <= k < m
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
    out_path = folder / (f"{args.arm}.jsonl" if m == 1
                         else f"{args.arm}.{k}.jsonl")
    set_aside_outage(folder, out_path)
    todo_all = questions(args.smoke)[k::m]
    files = [folder / f"{args.arm}.jsonl"] + sorted(
        folder.glob(f"{args.arm}.[0-9].jsonl"))
    seen = {r["id"] for f in files for r in records(f)}
    todo = [q for q in todo_all if q["uuid"] not in seen]
    log(folder, f"start {args.arm} shard {k}/{m}: {len(seen)} records of "
                f"the arm, {len(todo)} of {len(todo_all)} questions left")
    if not todo:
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
            spent = sum(usd(r["usage"]) for r in records(out_path))
            if args.max_usd and spent >= args.max_usd:
                print(f"budget {args.max_usd} USD reached ({spent:.2f})")
                break
            if failures >= MAX_LLM_ERRORS:
                log(folder, f"{args.arm} shard {k}/{m}: {failures} "
                            "endpoint errors in a row: stopped")
                break
            rec = {"id": q["uuid"], "template": q["template_uuid"],
                   "arm": args.arm, "smoke": args.smoke}
            rec.update(run(q["question"]))
            ran = rec.get("final_query") is not None and "rows" in rec
            rows = rec.pop("rows", [])
            rec.update(score(q["uuid"], gold_rows(q),
                             [tuple(r) for r in rows], ran))
            rec["ran"] = ran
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
    log(folder, f"end {args.arm} shard {k}/{m}: "
                f"{len(records(out_path))} records in {out_path.name}")


if __name__ == "__main__":
    main()
