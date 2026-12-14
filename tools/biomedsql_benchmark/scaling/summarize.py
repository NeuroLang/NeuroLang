"""Aggregate the runs of ``driver.py`` into ``results/summary.json``.

    python summarize.py DATA_ROOT RUNS_DIR AGREE_JSON TUNING_JSON OUT_DIR

RUNS_DIR and TUNING_JSON may list several, separated by ``:`` (amendment 3:
``runs:provsql/runs``, ``tuning.json:provsql/tuning.json``).

Per (system, option set, query, size): the status of every repeat, the median
and the min and max of the primary time ``load + infer`` (in process, imports
excluded), the process wall time, the phases and the peak memory (max over
repeats).  ``size`` is an int (synthetic sizes) or ``real`` / ``realscaled``.
A cell is ``ok`` when all 3 repeats are ``ok``, a failure (``timeout``,
``oom``, ``error``) when all fail the same way, ``mixed`` otherwise.  A cell
that is ``ok`` but not exact (``agree.json``) is ``inexact``.  ``cap2`` is the
double-cap run at the failing size, kept apart.  ``tuples`` is the number of
uncertain tuples the query loads, read from the data (kept in the summary so
that the data can be deleted).

Per chain, the two slope ranges of PROTOCOL.md (d): n >= 10^3 and n >= 10^5,
on the median of ``load + infer`` over ok-and-exact synthetic sizes, at least
3 points, with the standard error of the slope; the slope of the wall time.
"""

import json
import sys
from pathlib import Path

import numpy as np

from queries import QUERIES, uncertain_rows

SYSTEMS = ["neurolang", "problog", "scallop-exact", "scallop-topk", "provsql"]
RANGES = {"n>=1e3": 1000, "n>=1e5": 100000}
FAILS = ("timeout", "oom", "error")


def slope(points):
    """Least-squares slope of log y on log x and its standard error."""
    if len(points) < 3:
        return None, None
    x, y = np.log(np.array(points, float)).T
    (a, b), res, *_ = np.polyfit(x, y, 1, full=True)
    dof = len(x) - 2
    if dof <= 0 or not len(res):
        return float(a), None
    se = float(np.sqrt(res[0] / dof / np.sum((x - x.mean()) ** 2)))
    return float(a), se


def main(root, runs_dir, agree_json, tuning_json, out):
    runs, cap2 = {}, {}
    files = [f for d in runs_dir.split(":") for f in Path(d).glob("*.json")]
    for f in files:
        r = json.load(open(f))
        key = (r["system"], r.get("config", "default"), r["query"], r["size"])
        (cap2 if r.get("cap2") else runs).setdefault(key, []).append(r)
    exact = {}
    for e in json.load(open(agree_json)):
        for label, v in e["systems"].items():
            exact[(label, e["query"], e["size"])] = v["exact"]
    chosen = {(r["system"], r["query"]): r["chosen"]
              for t in tuning_json.split(":") for r in json.load(open(t))}
    sizes = sorted({k[3] for k in runs if isinstance(k[3], int)})
    anchors = sorted({k[3] for k in runs if isinstance(k[3], str)})
    tuples = {}
    for q in QUERIES:
        tuples[q] = {}
        for n in sizes + anchors:
            d = Path(root) / (f"n{n}" if isinstance(n, int) else n)
            if d.exists():
                tuples[q][str(n)] = uncertain_rows(q, d)
    if Path(out, "summary.json").exists():  # keep tuple counts when the data are gone
        old = json.load(open(Path(out) / "summary.json"))["tuples"]
        for q in QUERIES:
            for n, v in old.get(q, {}).items():
                tuples[q].setdefault(n, v)
    cells, chains = [], []
    keys = sorted({k[:3] for k in runs}, key=lambda k: (SYSTEMS.index(k[0]), k[2], k[1]))
    for system, config, q in keys:
        label = f"{system}:{config}"
        fit = {name: [] for name in RANGES}
        fit_wall = {name: [] for name in RANGES}
        for n in sizes + anchors:
            rs = sorted(runs.get((system, config, q, n), []), key=lambda r: r["repeat"])
            if not rs:
                continue
            ok = [r for r in rs if r["status"] == "ok"]
            statuses = [r["status"] for r in rs]
            if len(ok) == len(rs):
                status = "ok"
                if exact.get((label, q, n)) is False and system != "scallop-topk":
                    status = "inexact"
            elif not ok and len(set(statuses)) == 1:
                status = statuses[0]
            else:
                status = "mixed"
            cell = {
                "system": system, "config": config, "query": q, "size": n,
                "tuples": tuples[q].get(str(n)), "status": status, "repeats": statuses,
                "max_rss_mb": max(r["max_rss_mb"] for r in rs),
                "wall_all": [r["wall"] for r in rs],
                "nodes": sorted({r["env"]["node"] for r in rs}),
                "load_before": [r.get("load_before") for r in rs],
            }
            if ok:
                t = [r["times"]["load"] + r["times"]["infer"] for r in ok]
                cell.update(
                    time=float(np.median(t)), time_min=min(t), time_max=max(t),
                    wall=float(np.median([r["wall"] for r in ok])),
                    phases={k: float(np.median([r["times"][k] for r in ok]))
                            for k in ok[0]["times"]},
                    n_answers=ok[0]["n_answers"], info=ok[0]["info"],
                )
            if status not in ("ok", "inexact"):
                cell["stderr_tail"] = next((r.get("stderr_tail", "") for r in rs if r["status"] != "ok"), "")
            c2 = cap2.get((system, config, q, n))
            if c2:
                r = c2[0]
                cell["cap2"] = {"status": r["status"], "wall": r["wall"],
                                "max_rss_mb": r["max_rss_mb"]}
                if r["status"] == "ok":
                    cell["cap2"]["time"] = r["times"]["load"] + r["times"]["infer"]
            cells.append(cell)
            if status == "ok" and isinstance(n, int):
                for name, lo in RANGES.items():
                    if n >= lo:
                        fit[name].append((cell["tuples"], cell["time"]))
                        fit_wall[name].append((cell["tuples"], cell["wall"]))
        entry = {"system": system, "config": config, "query": q,
                 "chosen": chosen.get((system, q)) == config,
                 "default": config == "default"}
        for name in RANGES:
            s, se = slope(fit[name])
            sw, _ = slope(fit_wall[name])
            entry[name] = {"points": len(fit[name]), "slope": s, "se": se, "slope_wall": sw}
        chains.append(entry)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"sizes": sizes, "anchors": anchors, "tuples": tuples, "cells": cells,
               "chains": chains}, open(out / "summary.json", "w"), indent=1)
    print(len(cells), "cells,", len(chains), "chains")


if __name__ == "__main__":
    main(*sys.argv[1:6])
