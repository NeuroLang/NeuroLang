"""ProvSQL's outputs of PROTOCOL.md, amendment 3, from results/provsql/summary.json
(which holds every system's cells: ``summarize.py`` run on ``runs:provsql/runs``).

    python provsql_report.py [RESULTS_DIR]       # default results/provsql

Writes, in RESULTS_DIR:

* ``table4_provsql.md``: ProvSQL's column group of the article's scaling table
  (Table 9 of ARTICLE.md, Table 4 of the paper): per query and option set, the
  largest size completed (all repeats ok and exact), its median time, and the
  size and status where the chain failed;
* ``curves.csv``: the effective-time curves of every system (query, system,
  options, size, uncertain tuples, status, median / min / max ``load + infer``,
  peak memory), the data of the paper's effective-time figure;
* ``methods.md``: the ProvSQL methods that answered each cell
  (``provsql.last_eval_method``);
* ``prediction.md``: the registered prediction, query by query (amendment 3 (f)).
"""

import csv
import json
import sys
from pathlib import Path

ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "U1", "U2"]


def fmt_time(t):
    return f"{t:.2f} s" if t < 10 else f"{t:.0f} s"


def chain_cells(s, system, config, q):
    return sorted((c for c in s["cells"] if c["system"] == system
                   and c["config"] == config and c["query"] == q
                   and isinstance(c["size"], int)), key=lambda c: c["size"])


def summary_of(cells):
    ok = [c for c in cells if c["status"] == "ok"]
    fail = next((c for c in cells if c["status"] != "ok"), None)
    done = f"{ok[-1]['size']}: {fmt_time(ok[-1]['time'])}" if ok else "none"
    fails = (f"{fail['size']}: {fail['status']}" if fail else "·")
    return ok, fail, done, fails


def verdict(q, chain):
    """Amendment 3 (f): the prediction for one chain."""
    ok = chain["ok"]
    finished = bool(ok) and ok[-1]["size"] == 1_000_000
    slope = chain["slope"]
    if q in ("S2", "S3", "S4", "S5"):
        if not finished or (slope is not None and slope >= 1.2):
            return "held"
        if slope is not None and slope < 1.0:
            return "failed"
        return "partly"
    if q == "S6":
        if finished and slope is not None and 0.8 <= slope <= 1.2:
            return "held"
        return "failed (" + ("not finished" if not finished else
                             f"slope {slope:.2f}") + ")"
    return "no prediction"


def main(out="results/provsql"):
    out = Path(out)
    s = json.load(open(out / "summary.json"))
    chains = [c for c in s["chains"] if c["system"] == "provsql"]
    slopes = {(c["config"], c["query"]): c for c in chains}
    rows = ["| Query | Options | completed (largest n: time) | fails at | slope n ≥ 10³ | slope n ≥ 10⁵ | methods at the largest n |",
            "|---|---|---|---|---|---|---|"]
    methods = ["| Query | Options | n | status | methods |", "|---|---|---|---|---|"]
    pred = ["| Query | Options | largest n | slope n ≥ 10³ | prediction |", "|---|---|---|---|---|"]
    for q in ORDER:
        for config in ("default", "provenance=boolean", "method=compilation"):
            cells = chain_cells(s, "provsql", config, q)
            if not cells:
                continue
            ok, fail, done, fails = summary_of(cells)
            ch = slopes.get((config, q), {})
            a, b = ch.get("n>=1e3", {}), ch.get("n>=1e5", {})
            sl = lambda r: ("·" if not r or r.get("slope") is None
                            else f"{r['slope']:.2f} ± {r['se']:.2f} ({r['points']})"
                            if r.get("se") is not None else f"{r['slope']:.2f} ({r['points']})")
            meth = ",".join(ok[-1]["info"].get("methods", [])) if ok else "·"
            label = config + (" (not eligible)" if config == "provenance=boolean" else "")
            rows.append(f"| {q} | {label} | {done} | {fails} | {sl(a)} | {sl(b)} | {meth} |")
            for c in cells + [c for c in s["cells"] if c["system"] == "provsql"
                              and c["config"] == config and c["query"] == q
                              and isinstance(c["size"], str)]:
                m = ",".join((c.get("info") or {}).get("methods", [])) or "·"
                methods.append(f"| {q} | {config} | {c['size']} | {c['status']} | {m} |")
            v = verdict(q, {"ok": ok, "slope": a.get("slope") if a else None})
            pred.append(f"| {q} | {label} | {ok[-1]['size'] if ok else 'none'} | "
                        f"{sl(a)} | {v} |")
    (out / "table4_provsql.md").write_text(
        "ProvSQL 1.14.0 on the scaling grid (median `load + infer` of 3 repeats; "
        "amendment 3).\n\n" + "\n".join(rows) + "\n")
    (out / "methods.md").write_text("\n".join(methods) + "\n")
    (out / "prediction.md").write_text(
        "Prediction (amendment 3 (f)): like the grounding systems on S2-S5 "
        "(held: fails before 10^6 or slope >= 1.2; failed: finishes 10^6 with "
        "slope < 1.0), linear on S6 (held: finishes 10^6, slope in [0.8, 1.2]); "
        "judged on the default.\n\n" + "\n".join(pred) + "\n")
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "system", "options", "size", "tuples", "status",
                    "time_median", "time_min", "time_max", "max_rss_mb"])
        for c in sorted(s["cells"], key=lambda c: (c["query"], c["system"], c["config"], str(c["size"]))):
            w.writerow([c["query"], c["system"], c["config"], c["size"], c["tuples"],
                        c["status"], c.get("time"), c.get("time_min"), c.get("time_max"),
                        c["max_rss_mb"]])
    print((out / "table4_provsql.md").read_text())
    print((out / "prediction.md").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:2])
