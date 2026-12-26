"""Faithful programs: equal to the enumerated gold (|difference| <= 1e-6, 1e-3 on the stored tables' rounding) on
every database where the question has a value."""
import collections
import glob
import json
import math


def load(*dirs):
    """The enumerated values and the programs' values of the label files of *dirs*; a later directory replaces an earlier one."""
    gold, val = {}, collections.defaultdict(dict)
    for f in (f for d in dirs for f in sorted(glob.glob(f"{d}/*.jsonl"))):
        for r in map(json.loads, open(f)):
            if "gold" in f.rsplit("/", 1)[1]:
                gold[r["key"], r["db"]] = r.get("values", {})
            else:
                val[r["key"]][r["db"]] = r
    return gold, val


def answered(rec):
    """Without the databases on which the engine gave no value: a time limit, or a query that the solvers refuse."""
    refused = ("timeout", "InterruptException", "NonLiftableException")
    return {db: r for db, r in rec.items() if not any(e in r.get("error", "") for e in refused)}


def equal(a, b):
    return abs(a - b) <= 1e-6 * max(1, abs(b))


def agree(rec, gold, qid, which="gold"):
    """(databases with equal value, databases compared, errors) of one program against one event."""
    ok = n = err = 0
    for db, r in rec.items():
        g = gold[qid, db].get(which)
        if g is None or math.isnan(g):
            continue
        n += 1
        err += "error" in r
        ok += "value" in r and equal(r["value"], g)
    return ok, n, err


if __name__ == "__main__":
    import sys

    gold, val = load(*sys.argv[1:])
    out = collections.defaultdict(collections.Counter)
    errs = collections.Counter()
    for k, rec in val.items():
        q, lang, j = k.split("|")
        ok, n, err = agree(rec, gold, q)
        out[lang]["faithful" if ok == n else "all errors" if err == n else "partly wrong"] += 1
        if err:
            errs[lang, next(r["error"] for r in rec.values() if "error" in r)[:90]] += 1
    print({k: dict(v) for k, v in out.items()})
    for e in errs.most_common(25):
        print(e)
