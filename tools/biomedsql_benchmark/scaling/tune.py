"""Dev tuning of PROTOCOL.md (amendment 1): the menu on sizes 10^3 and 10^4.

    python tune.py run SYSTEM QUERY DATA_ROOT DEV_DIR
    python tune.py select DATA_ROOT DEV_DIR OUT.json [OUT.md] [SYSTEM ...]

``run``: every option set of ``menu.options(system, query)`` on the dev sizes
(``menu.DEV_SIZES``), one run each at the standard caps (``driver.py --dev``:
one repeat, 10^4 is skipped when 10^3 failed).  Scallop's k grid is run in
increasing order and stops at the first k that finishes and is exact at both
sizes, when the query has a closed form.

``select``: the rule, applied mechanically (never revisited after the grid):

* a run counts when it finished (``ok``) and its answers agree to 1e-9
  (absolute or relative) with the closed form (S1 to S6) or, for U1 and U2,
  with the other finished runs of the dev set (the default's if it finished);
* an option's score is ``(number of dev sizes finished and exact, in order,
  time at the largest of them)``;
* ProbLog, NeuroLang: the best option is the one with the highest count, then
  the lowest time at that size; it replaces the default only when its count
  is higher or its time is at least 10% lower at the same size.  When no
  option finishes at any dev size, the default is kept;
* Scallop exact: the smallest k with the highest count of dev sizes finished
  and exact; when no k finishes at any dev size, the default (k = 10^9).
"""

import json
import sys
from pathlib import Path

import driver
import menu
from check import agree
from queries import QUERIES, load_tables
from run_one import DEFAULTS, config_id

IMPROVEMENT = 0.9


def dev_file(dev, system, cfg, query, n):
    return Path(dev) / f"{system}_{driver.safe(config_id(system, cfg))}_{query}_{n}_r1.json"


def answers_of(record):
    return {tuple(k): v for k, v in record["answers"]}


def closed(query, root, n):
    q = QUERIES[query]
    if q["closed"] is None:
        return None
    return q["closed"](load_tables(Path(root) / f"n{n}", q["tables"]))


def run(system, query, root, dev):
    options = menu.options(system, query)
    for cfg in options:
        done = []
        for n in menu.DEV_SIZES:
            driver.main(system, json.dumps(cfg), query, root, dev, [n], [], True)
            f = dev_file(dev, system, cfg, query, n)
            r = json.load(open(f)) if f.exists() else {"status": "error"}
            exact = False
            if r["status"] == "ok" and closed(query, root, n) is not None:
                exact = agree(answers_of(r), closed(query, root, n))[0]
            done.append(r["status"] == "ok" and exact)
            if r["status"] != "ok":
                break
        if (system == "scallop-exact" and len(done) == len(menu.DEV_SIZES)
                and all(done)):
            break


def evaluate(system, query, root, dev):
    """Per option: the dev records and whether each is exact."""
    rows = []
    reference = {}
    for n in menu.DEV_SIZES:
        reference[n] = closed(query, root, n)
        if reference[n] is None:
            for s in ("problog", "neurolang", "provsql"):
                f = dev_file(dev, s, {}, query, n)
                if reference[n] is None and f.exists() and json.load(open(f))["status"] == "ok":
                    reference[n] = answers_of(json.load(open(f)))
    for cfg in menu.options(system, query):
        if cfg in menu.INELIGIBLE.get(system, []):
            continue
        sizes = []
        for n in menu.DEV_SIZES:
            f = dev_file(dev, system, cfg, query, n)
            if not f.exists():
                sizes.append({"size": n, "status": "not run"})
                continue
            r = json.load(open(f))
            entry = {"size": n, "status": r["status"]}
            if r["status"] == "ok":
                entry["time"] = r["times"]["load"] + r["times"]["infer"]
                entry["exact"] = (None if reference[n] is None
                                  else bool(agree(answers_of(r), reference[n])[0]))
            sizes.append(entry)
        count = 0
        for e in sizes:
            if e["status"] == "ok" and e.get("exact") is True:
                count += 1
            else:
                break
        rows.append({"config": config_id(system, cfg), "options": cfg,
                     "sizes": sizes, "count": count,
                     "time": sizes[count - 1].get("time") if count else None})
    return rows


def choose(system, rows):
    default = next(r for r in rows if r["config"] == "default")
    if system == "scallop-exact":
        top = max(r["count"] for r in rows)
        if top == 0:
            return default, "no k finished and exact at a dev size: default"
        pick = min((r for r in rows if r["count"] == top), key=lambda r: r["options"]["k"])
        return pick, f"smallest k finished and exact at {top} dev size(s)"
    scored = [r for r in rows if r["count"]]
    if not scored:
        return default, "no option finished at a dev size: default"
    best = min(scored, key=lambda r: (-r["count"], r["time"]))
    if best is default:
        return default, "default is the best"
    if best["count"] > default["count"]:
        return best, f"finishes {best['count']} dev size(s), default {default['count']}"
    if best["time"] <= IMPROVEMENT * default["time"]:
        return best, (f"{best['time']:.3g} s against the default's "
                      f"{default['time']:.3g} s at the largest dev size both finish")
    return default, "no option at least 10% faster than the default"


def select(root, dev, out, md=None, systems=("neurolang", "problog", "scallop-exact")):
    report, lines = [], ["| System | Query | Chosen option set | Reason |", "|---|---|---|---|"]
    for system in systems:
        for query in QUERIES:
            rows = evaluate(system, query, root, dev)
            best, reason = choose(system, rows)
            report.append({"system": system, "query": query, "chosen": best["config"],
                           "chosen_options": best["options"], "reason": reason, "options": rows})
            lines.append(f"| {system} | {query} | `{best['config']}` | {reason} |")
    json.dump(report, open(out, "w"), indent=1)
    if md:
        Path(md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(*sys.argv[2:6])
    else:
        select(*sys.argv[2:6], *([tuple(sys.argv[6:])] if sys.argv[6:] else []))
