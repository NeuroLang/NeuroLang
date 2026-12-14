"""Correctness checks of PROTOCOL.md.

    python check.py micro DATA_ROOT OUT.json [SYSTEMS]
                                                  # every system vs possible worlds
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


def run_system(system, query, directory, cfg):
    import run_one

    if system == "neurolang":
        return run_one.run_neurolang(query, directory, cfg)
    if system == "problog":
        return run_one.run_problog(query, directory, cfg)
    if system == "provsql":
        return run_one.run_provsql(query, directory, cfg)
    k = cfg.get("k", run_one.DEFAULTS[system]["k"])
    return run_one.run_scallop(query, directory, k)


def micro(root, out, systems=None):
    """Possible worlds against every option set of the menu (``menu.py``).

    ``systems``: optional comma-separated systems to run (all by default).
    """
    import menu
    import run_one

    results = []
    systems = (systems.split(",") if systems else
               ["neurolang", "problog", "scallop-exact", "scallop-topk"])
    for directory in sorted(Path(root).glob("micro*"), key=lambda p: int(p.name[5:])):
        for query in QUERIES:
            q = QUERIES[query]
            tables = load_tables(directory, q["tables"])
            truth, m = bruteforce(query, tables)
            row = {"data": directory.name, "query": query, "lineage": m,
                   "truth": [[list(k) if isinstance(k, tuple) else k, v] for k, v in truth.items()]}
            nonzero = any(v > 0 and not np.isnan(v) for v in truth.values())
            row["nondegenerate"] = bool(nonzero and not any(np.isnan(v) for v in truth.values()))
            row["runs"] = {}
            for system in systems:
                configs = ([{}] if system == "scallop-topk" else
                           [{"k": run_one.EXACT_K}] if system == "scallop-exact" else
                           menu.options(system, query))
                for cfg in configs:
                    label = f"{system}:{run_one.config_id(system, cfg)}"
                    try:
                        ans, _, info = run_system(system, query, directory, cfg)
                        ok, absd, reld = agree(ans, truth)
                        row["runs"][label] = {"ok": bool(ok), "abs": absd, "rel": reld, "info": info}
                    except Exception as e:  # noqa: BLE001
                        row["runs"][label] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            results.append(row)
            print(directory.name, query, m, row["nondegenerate"],
                  {s: v.get("ok", v.get("error", "?")) for s, v in row["runs"].items()}, flush=True)
    json.dump(results, open(out, "w"), indent=1)


def label_of(r):
    return f"{r['system']}:{r.get('config', 'default')}"


def collect(results_dir):
    """Runs of the standard caps, by (label, query, size); ``cap2`` runs apart.
    *results_dir* may list several directories separated by ``:``."""
    runs = {}
    files = [f for d in str(results_dir).split(":") for f in Path(d).glob("*.json")]
    for f in files:
        r = json.load(open(f))
        if r.get("cap2"):
            continue
        runs.setdefault((label_of(r), r["query"], r["size"]), []).append(r)
    return runs


def reference_answers(answers):
    """The agreed exact answer when there is no closed form: the first exact
    default run (NeuroLang, ProbLog, Scallop exact, in this order)."""
    for label in ("neurolang:default", "problog:default", "scallop-exact:default",
                  "provsql:default"):
        if label in answers:
            return label
    return None


def agree_all(root, results_dir, out):
    """Per (query, size) cell and run label: closed form, reference, pairs.

    ``exact`` is True when the run's answers agree with the reference (the
    closed form of S1 to S6; otherwise the agreed exact run) to 1e-9.  A run
    that does not is ``inexact``: expected for a finite-k Scallop, a finding
    for any other exact run.  Anchors (``real``, ``realscaled``) are sizes
    whose data are in ``root/<name>``.
    """
    runs = collect(results_dir)
    report = []
    for query, q in QUERIES.items():
        sizes = sorted({k[2] for k in runs if k[1] == query}, key=str)
        for n in sizes:
            directory = Path(root) / (f"n{n}" if isinstance(n, int) else n)
            truth = None
            if q["closed"] is not None and directory.exists():
                truth = q["closed"](load_tables(directory, q["tables"]))
            answers = {}
            for (label, qq, nn), rs in runs.items():
                if qq != query or nn != n:
                    continue
                ok = [r for r in rs if r["status"] == "ok"]
                if ok:
                    answers[label] = [{tuple(k): v for k, v in r["answers"]} for r in ok]
            ref = reference_answers(answers)
            entry = {"query": query, "size": n, "reference":
                     "closed form" if truth is not None else ref, "systems": {}}
            exact_labels = [l for l in answers if not l.startswith("scallop-topk")]
            for label, reps in answers.items():
                e = {"repeats_identical": all(compare(reps[0], r)[0] == 0 for r in reps)}
                # ProvSQL (amendment 3): every repeat is checked, not only the
                # first (its Moebius route was found nondeterministic)
                checked = reps if label.startswith("provsql") else reps[:1]
                res = []
                if truth is not None:
                    res = [agree(r, truth) for r in checked]
                    ok, absd, reld = res[0]
                    e["closed_form"] = {"ok": bool(ok), "abs": absd, "rel": reld}
                    e["exact"] = all(bool(x[0]) for x in res)
                elif ref is not None:
                    res = [agree(r, answers[ref][0]) for r in checked]
                    ok, absd, reld = res[0]
                    e["exact"] = all(bool(x[0]) for x in res)
                    e["vs_reference"] = {"ok": bool(ok), "abs": absd, "rel": reld}
                else:
                    e["exact"] = None
                if len(res) > 1:
                    e["repeats_exact"] = [bool(x[0]) for x in res]
                entry["systems"][label] = e
            entry["pairs"] = {}
            for i, a in enumerate(exact_labels):
                for b in exact_labels[i + 1:]:
                    ok, absd, reld = agree(answers[a][0], answers[b][0])
                    entry["pairs"][f"{a}~{b}"] = {"ok": bool(ok), "abs": absd, "rel": reld}
            report.append(entry)
    json.dump(report, open(out, "w"), indent=1)
    bad = []
    for e in report:
        for label, v in e["systems"].items():
            if label.startswith("scallop-topk") or v["exact"] is not False:
                continue
            if label.startswith("scallop-exact:") and label != "scallop-exact:default":
                continue  # a finite k is expected to be inexact at some sizes
            bad.append((e["query"], e["size"], label))
    print(f"{len(report)} (query, size) cells, {len(bad)} unexpected disagreements")
    for b in bad:
        print(*b)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "micro":
        micro(*sys.argv[2:5])
    else:
        agree_all(*sys.argv[2:5])
