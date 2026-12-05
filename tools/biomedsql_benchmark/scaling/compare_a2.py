"""NeuroLang at f212ec64b against 2658dd89d (PROTOCOL.md, amendment 2 (e) 3, (f)).

    python compare_a2.py RESULTS_DIR

Reads ``runs/`` (the new NeuroLang runs and the reused ProbLog and Scallop
runs), ``runs_2658dd8/`` (the superseded NeuroLang runs), ``runs_cold/`` and
the two ``summary.json``; writes ``compare_a2.json`` and ``compare_a2.md``:

* per NeuroLang cell, old against new: status, answers (largest absolute and
  relative difference of the first ok repeats; equal when either is <= 1e-9)
  and the solver that answered;
* the floor of every chain: the median of its cell medians at n = 100, 316,
  1000, before and after;
* the cold-cache run at n = 100 against the warm median of the same task;
* per query, where default ProbLog is faster than NeuroLang (the chosen option
  set): the sizes, before and after.
"""

import json
import sys
from pathlib import Path

import numpy as np

from check import agree

FLOOR_SIZES = (100, 316, 1000)


def runs_of(directory):
    out = {}
    for f in Path(directory).glob("neurolang_*.json"):
        r = json.load(open(f))
        if not r.get("cap2"):
            out.setdefault((r["config"], r["query"], r["size"]), []).append(r)
    return out


def cells_of(summary, system="neurolang"):
    return {(c["config"], c["query"], c["size"]): c for c in summary["cells"]
            if c["system"] == system}


def chosen(summary, q):
    return next(c["config"] for c in summary["chains"]
                if c["system"] == "neurolang" and c["query"] == q and c["chosen"])


def main(out):
    out = Path(out)
    new_s = json.load(open(out / "summary.json"))
    old_s = json.load(open(out / "superseded_2658dd8" / "summary.json"))
    new_r, old_r = runs_of(out / "runs"), runs_of(out / "runs_2658dd8")
    new_c, old_c = cells_of(new_s), cells_of(old_s)
    report = {"cells": [], "floors": [], "cold": [], "problog_faster": []}
    for key in sorted(set(new_c) | set(old_c), key=str):
        a, b = old_c.get(key), new_c.get(key)
        row = {"config": key[0], "query": key[1], "size": key[2],
               "old": a and a["status"], "new": b and b["status"],
               "old_time": a and a.get("time"), "new_time": b and b.get("time"),
               "old_solver": a and (a.get("info") or {}).get("solver"),
               "new_solver": b and (b.get("info") or {}).get("solver")}
        ok_old = [r for r in old_r.get(key, []) if r["status"] == "ok"]
        ok_new = [r for r in new_r.get(key, []) if r["status"] == "ok"]
        if ok_old and ok_new:
            same, absd, reld = agree({tuple(k): v for k, v in ok_old[0]["answers"]},
                                     {tuple(k): v for k, v in ok_new[0]["answers"]})
            row.update(answers_equal=bool(same), abs=absd, rel=reld)
        row["regression"] = bool(
            row["old"] != row["new"] or row.get("answers_equal") is False
            or row["old_solver"] != row["new_solver"])
        report["cells"].append(row)
    for q in sorted({k[1] for k in new_c}):
        for config in sorted({k[0] for k in new_c if k[1] == q}):
            f = {}
            for name, cells in (("old", old_c), ("new", new_c)):
                t = [cells[(config, q, n)]["time"] for n in FLOOR_SIZES
                     if (config, q, n) in cells and "time" in cells[(config, q, n)]]
                f[name] = float(np.median(t)) if len(t) == len(FLOOR_SIZES) else None
            report["floors"].append({"query": q, "config": config, **f})
    for f in sorted(Path(out, "runs_cold").glob("neurolang_*.json")):
        r = json.load(open(f))
        warm = new_c.get((r["config"], r["query"], r["size"]))
        warm_runs = new_r.get((r["config"], r["query"], r["size"]), [])
        row = {"query": r["query"], "size": r["size"], "status": r["status"],
               "node": r["env"]["node"],
               "warm_nodes": sorted({w["env"]["node"] for w in warm_runs}),
               "grammar_cache": r["env"].get("grammar_cache")}
        if r["status"] == "ok":
            row.update(cold=r["times"]["load"] + r["times"]["infer"],
                       cold_wall=r["wall"])
        if warm and "time" in warm:
            row.update(warm=warm["time"], warm_wall=warm["wall"])
        if "cold" in row and "warm" in row:
            row["cold_minus_warm"] = row["cold"] - row["warm"]
        report["cold"].append(row)
    for q in ("S1", "S2", "S3", "S4", "S5", "S6"):
        pb = {c["size"]: c for c in new_s["cells"] if c["system"] == "problog"
              and c["config"] == "default" and c["query"] == q and isinstance(c["size"], int)}
        row = {"query": q}
        for name, summary, cells in (("old", old_s, old_c), ("new", new_s, new_c)):
            config = chosen(summary, q)
            faster = [n for n, c in sorted(pb.items())
                      if c["status"] == "ok" and (config, q, n) in cells
                      and "time" in cells[(config, q, n)]
                      and c["time"] < cells[(config, q, n)]["time"]]
            row[name] = faster
            row[name + "_tuples"] = max((pb[n]["tuples"] for n in faster), default=None)
        report["problog_faster"].append(row)
    json.dump(report, open(out / "compare_a2.json", "w"), indent=1)

    md = ["### NeuroLang cells, 2658dd8 against f212ec64b\n",
          f"{len(report['cells'])} cells; regressions (status, answers to 1e-9 or solver differ): "
          f"{sum(r['regression'] for r in report['cells'])}; largest answer difference "
          f"{max((r.get('abs', 0) for r in report['cells']), default=0):.2g} absolute.\n",
          "| Query | Options | n | status old / new | time old / new (s) | answers equal | solver |",
          "|---|---|---|---|---|---|---|"]
    for r in report["cells"]:
        t = " / ".join("·" if x is None else f"{x:.2f}" for x in (r["old_time"], r["new_time"]))
        md.append(f"| {r['query']} | {r['config']} | {r['size']} | {r['old']} / {r['new']} | {t} | "
                  f"{r.get('answers_equal', '·')} | {','.join(r['new_solver'] or ['·'])} |")
    md += ["\n### Floor: median of the cell medians at n = 100, 316, 1000 (s)\n",
           "| Query | Options | 2658dd8 | f212ec64b | difference |", "|---|---|---|---|---|"]
    for r in report["floors"]:
        if r["old"] is None or r["new"] is None:
            md.append(f"| {r['query']} | {r['config']} | {r['old']} | {r['new']} | · |")
        else:
            md.append(f"| {r['query']} | {r['config']} | {r['old']:.2f} | {r['new']:.2f} | {r['new'] - r['old']:+.2f} |")
    md += ["\n### Cold grammar cache at n = 100 (one run, first process of the task) against the warm median (same task)\n",
           "| Query | status | node | cold (s) | warm (s) | cold - warm (s) |", "|---|---|---|---|---|---|"]
    for r in report["cold"]:
        f = lambda k: f"{r[k]:.2f}" if k in r else "·"  # noqa: E731
        md.append(f"| {r['query']} | {r['status']} | {r['node']} | {f('cold')} | {f('warm')} | "
                  + (f"{r['cold_minus_warm']:+.2f}" if "cold_minus_warm" in r else "·") + " |")
    md += ["\n### Sizes n at which default ProbLog is faster than NeuroLang (median load + infer)\n",
           "| Query | 2658dd8 | f212ec64b | largest tuples, old / new |", "|---|---|---|---|"]
    for r in report["problog_faster"]:
        md.append(f"| {r['query']} | {', '.join(map(str, r['old'])) or 'none'} | "
                  f"{', '.join(map(str, r['new'])) or 'none'} | {r['old_tuples']} / {r['new_tuples']} |")
    Path(out, "compare_a2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:2]))


if __name__ == "__main__":
    main(sys.argv[1])
