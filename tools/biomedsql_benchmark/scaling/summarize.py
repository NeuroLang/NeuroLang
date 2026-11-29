"""Aggregate the runs of ``driver.py`` into ``results/summary.json``.

    python summarize.py DATA_ROOT RESULTS_RUNS_DIR OUT_DIR

Per (system, query, size): the status of every repeat, the median of the
primary time ``load + infer`` (in-process, imports excluded), of the process
wall time and of the phases, and the peak memory (max over repeats).  Per
(system, query): the empirical slopes (PROTOCOL.md: sizes with n >= 1000 and
all repeats ok, at least 3 points).  ``tuples`` is the number of uncertain
tuples the query loads at each size, read from the data (kept in the summary
so that the data can be deleted).
"""

import json
import sys
from pathlib import Path

import numpy as np

from queries import QUERIES, uncertain_rows

SYSTEMS = ["neurolang", "problog", "scallop-exact", "scallop-topk"]
MIN_N = 1000


OOM_MARKERS = ("calloc failed", "malloc failed")


def reclassify(r):
    """``error`` runs whose stderr is a C allocation failure are ``oom``.

    ``driver.py`` knew ``MemoryError`` and Python/Rust allocation messages;
    pysdd's C library prints ``calloc failed`` when the address-space cap is
    hit.  The run is the same, only its label changes (PROTOCOL.md amendment).
    """
    if r["status"] == "error" and any(
        m in r.get("stderr_tail", "") for m in OOM_MARKERS
    ):
        r["status"] = "oom"
    return r


def slope(points, last=None):
    """Least-squares slope of log y on log x (the last ``last`` points)."""
    points = points[-last:] if last else points
    if len(points) < 3:
        return None
    x, y = np.log(np.array(points, float)).T
    return float(np.polyfit(x, y, 1)[0])


def main(root, runs_dir, out):
    runs = {}
    for f in Path(runs_dir).glob("*.json"):
        r = reclassify(json.load(open(f)))
        runs.setdefault((r["system"], r["query"], r["size"]), []).append(r)
    sizes = sorted({k[2] for k in runs})
    tuples = {
        q: {n: uncertain_rows(q, Path(root) / f"n{n}") for n in sizes
            if (Path(root) / f"n{n}").exists()}
        for q in QUERIES
    }
    cells, slopes = [], []
    for system in SYSTEMS:
        for q in QUERIES:
            fit, fit_wall = [], []
            for n in sizes:
                rs = sorted(runs.get((system, q, n), []), key=lambda r: r["repeat"])
                if not rs:
                    cells.append({"system": system, "query": q, "size": n,
                                  "status": "not run", "tuples": tuples[q].get(n)})
                    continue
                ok = [r for r in rs if r["status"] == "ok"]
                cell = {
                    "system": system, "query": q, "size": n,
                    "tuples": tuples[q].get(n),
                    "status": "ok" if len(ok) == len(rs) else rs[0]["status"],
                    "repeats": [r["status"] for r in rs],
                    "max_rss_mb": max(r["max_rss_mb"] for r in rs),
                    "wall_all": [r["wall"] for r in rs],
                }
                if ok:
                    t = [r["times"]["load"] + r["times"]["infer"] for r in ok]
                    cell.update(
                        time=float(np.median(t)), time_min=min(t), time_max=max(t),
                        wall=float(np.median([r["wall"] for r in ok])),
                        phases={k: float(np.median([r["times"][k] for r in ok]))
                                for k in ok[0]["times"]},
                        n_answers=ok[0]["n_answers"],
                        info=ok[0]["info"],
                    )
                else:
                    cell["stderr_tail"] = rs[0].get("stderr_tail", "")
                    if rs[0]["status"] == "timeout":
                        cell["wall"] = rs[0]["wall"]
                cells.append(cell)
                if cell["status"] == "ok" and n >= MIN_N:
                    fit.append((cell["tuples"], cell["time"]))
                    fit_wall.append((cell["tuples"], cell["wall"]))
            slopes.append({
                "system": system, "query": q, "points": len(fit),
                "slope": slope(fit), "slope_wall": slope(fit_wall),
                # exploratory, added after the runs: the three largest sizes
                "slope_tail": slope(fit, 3), "slope_tail_wall": slope(fit_wall, 3),
            })
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"sizes": sizes, "tuples": tuples, "cells": cells, "slopes": slopes},
              open(out / "summary.json", "w"), indent=1)
    print(len(cells), "cells")


if __name__ == "__main__":
    main(*sys.argv[1:4])
