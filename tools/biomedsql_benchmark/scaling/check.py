"""Correctness checks of PROTOCOL.md.

    python check.py micro DATA_ROOT OUT.json     # every system vs possible worlds
    python check.py agree DATA_ROOT RESULTS_DIR OUT.json
                                                  # closed forms, system vs system

``micro``: for each micro instance (``micro<seed>``) and query, all 2^m
possible worlds of the uncertain rows the query reads are enumerated
(m <= 20); the semantics of the query on one world is ``queries.QUERIES[q]
['worlds']``, written independently of every system.  The four systems are run
in process (not timed) and compared with the enumeration.

``agree``: at every size where a system finished, its answers are compared
with the closed form of the query (read-once shapes) and, between systems that
finished (exact modes), with each other.  Tolerance: absolute and relative
1e-9 (the relative one matters where the answer is small).
"""

import json
import sys
from pathlib import Path

import numpy as np

from queries import QUERIES, RELATIONS, UNCERTAIN, load_tables

TOL = 1e-9
EXACT = ("neurolang", "problog", "scallop-exact")
MAX_LINEAGE = 20
RELATIONS_SHORT = [v[1] for v in RELATIONS.values()]


def bruteforce(query, tables):
    q = QUERIES[query]
    fixed = {RELATIONS[n][1]: [tuple(r) for r in tables[n][RELATIONS[n][0]].itertuples(index=False, name=None)]
             for n in q["tables"] if n not in UNCERTAIN}
    lineage = []
    for n in q["tables"]:
        if n in UNCERTAIN:
            cols = RELATIONS[n][0]
            for row, p in zip(tables[n][cols].itertuples(index=False, name=None), tables[n].prob):
                lineage.append((RELATIONS[n][1], tuple(row), float(p)))
    m = len(lineage)
    assert m <= MAX_LINEAGE, (query, m)
    worlds = ((np.arange(2**m, dtype=np.int64)[:, None] >> np.arange(m)) & 1).astype(bool)
    p = np.array([x[2] for x in lineage])
    weight = np.prod(np.where(worlds, p, 1 - p), axis=1) if m else np.ones(1)
    shorts = sorted({x[0] for x in lineage})
    acc = {}
    for mask, w in zip(worlds, weight):
        if w == 0:
            continue
        world = {s: [] for s in RELATIONS_SHORT}
        world.update(fixed)
        for keep, (s, row, _) in zip(mask, lineage):
            if keep:
                world[s].append(row)
        for key, v in q["worlds"](world).items():
            acc[key] = acc.get(key, 0.0) + w * v
    if query == "S5":
        pb = acc.get("b", 0.0)
        return {(): acc.get("a_and_b", 0.0) / pb if pb > 0 else float("nan")}, m
    return {k: v for k, v in acc.items() if v != 0.0}, m


def compare(a, b):
    """Largest absolute and relative difference of two answer dicts."""
    absd = reld = 0.0
    for k in set(a) | set(b):
        x, y = a.get(k, 0.0), b.get(k, 0.0)
        if np.isnan(x) and np.isnan(y):
            continue
        d = abs(x - y)
        absd = max(absd, d)
        reld = max(reld, d / max(abs(x), abs(y), 1e-300))
    return absd, reld


def agree(a, b):
    absd, reld = compare(a, b)
    return absd <= TOL or reld <= TOL, absd, reld


def micro(root, out):
    import run_one

    results = []
    for directory in sorted(Path(root).glob("micro*"), key=lambda p: int(p.name[5:])):
        for query in QUERIES:
            q = QUERIES[query]
            tables = load_tables(directory, q["tables"])
            truth, m = bruteforce(query, tables)
            row = {"data": directory.name, "query": query, "lineage": m,
                   "truth": [[list(k) if isinstance(k, tuple) else k, v] for k, v in truth.items()]}
            nonzero = any(v > 0 and not np.isnan(v) for v in truth.values())
            row["nondegenerate"] = bool(nonzero and not any(np.isnan(v) for v in truth.values()))
            for system in ("neurolang", "problog", "scallop-exact", "scallop-topk"):
                try:
                    if system == "neurolang":
                        ans, _, info = run_one.run_neurolang(query, directory)
                    elif system == "problog":
                        ans, _, info = run_one.run_problog(query, directory)
                    else:
                        k = run_one.EXACT_K if system == "scallop-exact" else 3
                        ans, _, info = run_one.run_scallop(query, directory, k)
                    ok, absd, reld = agree(ans, truth)
                    row[system] = {"ok": bool(ok), "abs": absd, "rel": reld, "info": info}
                except Exception as e:  # noqa: BLE001
                    row[system] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            results.append(row)
            print(directory.name, query, m, row["nondegenerate"],
                  {s: row[s].get("ok", row[s].get("error", "?")) for s in
                   ("neurolang", "problog", "scallop-exact", "scallop-topk")}, flush=True)
    json.dump(results, open(out, "w"), indent=1)


def collect(results_dir):
    runs = {}
    for f in Path(results_dir).glob("*.json"):
        r = json.load(open(f))
        runs.setdefault((r["system"], r["query"], r["size"]), []).append(r)
    return runs


def agree_all(root, results_dir, out):
    runs = collect(results_dir)
    report = []
    for query, q in QUERIES.items():
        sizes = sorted({k[2] for k in runs if k[1] == query})
        for n in sizes:
            truth = None
            if q["closed"] is not None:
                truth = q["closed"](load_tables(Path(root) / f"n{n}", q["tables"]))
            answers = {}
            for system in EXACT + ("scallop-topk",):
                ok = [r for r in runs.get((system, query, n), []) if r["status"] == "ok"]
                if not ok:
                    continue
                answers[system] = [
                    {tuple(k): v for k, v in r["answers"]} for r in ok
                ]
            entry = {"query": query, "size": n, "systems": {}}
            for system, reps in answers.items():
                e = {"repeats_identical": all(compare(reps[0], r)[0] == 0 for r in reps)}
                if truth is not None:
                    ok, absd, reld = agree(reps[0], truth)
                    e["closed_form"] = {"ok": bool(ok), "abs": absd, "rel": reld}
                entry["systems"][system] = e
            names = [s for s in EXACT if s in answers]
            entry["pairs"] = {}
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    ok, absd, reld = agree(answers[a][0], answers[b][0])
                    entry["pairs"][f"{a}~{b}"] = {"ok": bool(ok), "abs": absd, "rel": reld}
            if "scallop-topk" in answers and names:
                absd, reld = compare(answers["scallop-topk"][0], answers[names[0]][0])
                entry["topk_vs_" + names[0]] = {"abs": absd, "rel": reld}
            report.append(entry)
    json.dump(report, open(out, "w"), indent=1)
    bad = [e for e in report
           if any(not p["ok"] for p in e["pairs"].values())
           or any(not v.get("closed_form", {"ok": True})["ok"]
                  for s, v in e["systems"].items() if s in EXACT)]
    print(f"{len(report)} (query, size) cells, {len(bad)} with a disagreement")
    for e in bad:
        print(e["query"], e["size"], e["pairs"], {s: v.get("closed_form") for s, v in e["systems"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "micro":
        micro(*sys.argv[2:4])
    else:
        agree_all(*sys.argv[2:5])
