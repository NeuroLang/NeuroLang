"""Relative error of Scallop's approximate top-3 mode (PROTOCOL.md (f) 4).

    python approx_error.py DATA_ROOT RUNS_DIR OUT.json

For every (query, size, anchor) where a ``scallop-topk`` run finished, the
top-3 answers are recomputed in process (untimed; checked equal to the timed
run's) and compared with the agreed exact answer: ``|approx - exact| / |exact|``
per answer; the median and the maximum over the answers are reported.

Reference of the exact answer: NeuroLang's default run of the grid (checked
equal to the closed form of S1 to S5 to 1e-9); for S6, whose timed runs hold
only the sum, NeuroLang's per-gene relation (untimed re-run of the same
program without the aggregate), checked against the closed form per gene; for
U1 and U2 the answer of a finished exact run (NeuroLang or ProbLog default),
and undefined where none finished.  An answer that top-3 does not return has
error 1.
"""

import json
import sys
from pathlib import Path

import numpy as np

import run_one
from check import agree, label_of
from queries import QUERIES, load_tables, uncertain_rows

PER_GENE = (
    "p(u, PROB) :- test_evidence(d, u, 'AD') & dataset_reliable(d)\n"
    "ans(u, PROB) :- test_evidence(d, u, 'AD') & dataset_reliable(d)"
)


def relative_errors(approx, exact):
    errs = []
    for k, e in exact.items():
        a = approx.get(k, 0.0)
        errs.append(abs(a - e) / abs(e) if e else (0.0 if a == 0 else float("inf")))
    return errs


def exact_per_gene(directory):
    """NeuroLang's per-gene answers of S6 (no aggregate)."""
    q = dict(QUERIES["S6"], nl=PER_GENE)
    saved = run_one.QUERIES["S6"]
    run_one.QUERIES["S6"] = q
    try:
        answers, _, _ = run_one.run_neurolang("S6", directory)
    finally:
        run_one.QUERIES["S6"] = saved
    return answers


def main(root, runs_dir, out):
    runs = {}
    for f in Path(runs_dir).glob("*.json"):
        r = json.load(open(f))
        if not r.get("cap2") and r["status"] == "ok":
            runs.setdefault((label_of(r), r["query"], r["size"]), []).append(r)
    rows = []
    for (label, query, size), rs in sorted(runs.items(), key=lambda kv: (kv[0][1], str(kv[0][2]))):
        if label != "scallop-topk:default":
            continue
        directory = Path(root) / (f"n{size}" if isinstance(size, int) else size)
        q = QUERIES[query]
        approx, _, _ = run_one.run_scallop(query, directory, 3)
        timed = {tuple(k): v for k, v in rs[0]["answers"]}
        same = all(abs(approx.get(k, 0) - v) <= 1e-12 for k, v in timed.items()) and len(approx) == len(timed)
        row = {"query": query, "size": size, "tuples": uncertain_rows(query, directory),
               "rerun_equals_timed": bool(same)}
        # reference
        reference, source = None, None
        if query == "S6":
            reference, source = exact_per_gene(directory), "NeuroLang per gene"
            closed = q["closed"](load_tables(directory, q["tables"]))
            te = load_tables(directory, q["tables"])["test_evidence"]
            rel = load_tables(directory, q["tables"])["dataset_reliable"].set_index("dataset").prob
            te = te[te.disease == "AD"].copy()
            te["q"] = te.prob * te.dataset.map(rel).fillna(0.0)
            per_gene = te.groupby("gene").q.apply(lambda p: 1 - float(np.prod(1 - p)))
            cf = {(g,): float(v) for g, v in per_gene.items()}
            row["reference_vs_closed_form"] = agree(reference, cf)[1:]
            approx_cmp = approx_per_gene(directory)
        else:
            for name in ("neurolang:default", "problog:default", "scallop-exact:default"):
                for r in runs.get((name, query, size), []):
                    reference = {tuple(k): v for k, v in r["answers"]}
                    source = name
                    break
                if reference is not None:
                    break
            if reference is not None and q["closed"] is not None:
                closed = q["closed"](load_tables(directory, q["tables"]))
                row["reference_vs_closed_form"] = agree(reference, closed)[1:]
            approx_cmp = approx
        if reference is None:
            row.update(reference=None, median=None, max=None)
        else:
            errs = relative_errors(approx_cmp, reference)
            row.update(reference=source, n_answers=len(errs),
                       median=float(np.median(errs)), max=float(np.max(errs)),
                       mean=float(np.mean(errs)))
        rows.append(row)
        print(query, size, row.get("median"), row.get("max"), flush=True)
    json.dump(rows, open(out, "w"), indent=1)


def approx_per_gene(directory):
    """Top-3's per-gene answers of S6 (no sum)."""
    saved = run_one.QUERIES["S6"]
    run_one.QUERIES["S6"] = dict(saved, scallop_post=None)
    try:
        answers, _, _ = run_one.run_scallop("S6", directory, 3)
    finally:
        run_one.QUERIES["S6"] = saved
    return answers


if __name__ == "__main__":
    main(*sys.argv[1:4])
