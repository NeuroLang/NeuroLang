"""Post hoc, written after the readings: the fixed analysis with corrected labels. results.json does not change.

    python h2/posthoc.py        # labels/tangled.jsonl.gz (databases of tangled.py) to results_posthoc.json

The checkers named errors in programs labelled right, so all programs ran on 20 new databases. A label is wrong if its
program differs there from the enumerated value. A second correction leaves out the real errors in ProvSQL whose only
wrong values are 1 where the true value is 0: ProvSQL gives 1 for `NULL | b`, and the guide does not tell it.
"""
import collections
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import analyse
from faithful import agree, answered, equal

H = Path(__file__).resolve().parent


def load(*names):
    gold, val = {}, collections.defaultdict(dict)
    for n in names:
        for r in map(json.loads, gzip.open(H / "labels" / f"{n}.jsonl.gz", "rt")):
            if "values" in r:
                gold[r["key"], r["db"]] = r["values"]
            else:
                val[r["key"]][r["db"]] = r
    return gold, val


def again(items):
    """The results of the fixed analysis on *items*, without touching results.json."""
    with tempfile.TemporaryDirectory() as d:
        json.dump(items, open(Path(d) / "items.json", "w"))
        shutil.copytree(H / "readings", Path(d) / "readings")
        analyse.H = Path(d)
        analyse.main()
        return json.load(open(Path(d) / "results.json"))


def main():
    items = json.load(open(H / "items.json"))
    gold, val = load("tangled")
    wrong, unseen = [], []
    for i in items:
        if i["kind"] == "right":
            ok, n, _ = agree(answered(val[i["item"]]), gold, i["question"])
            if ok < n:
                wrong.append(i["item"])
            elif not n:
                unseen.append(i["item"])
    gold, val = load("gold", "stored", "test")
    null = []
    for i in items:
        if i["kind"] == "real" and i["lang"] == "provsql":
            bad = [(r.get("value"), gold[i["question"], db].get("gold")) for db, r in answered(val[i["item"]]).items()]
            bad = [(v, g) for v, g in bad if v is None or g is None or not equal(v, g)]
            if bad and all(b == (1, 0) for b in bad):
                null.append(i["item"])
    p, _ = analyse.scores()
    models = list(analyse.CONFIG["readings"])
    questions = {i["question"] for i in items if i["item"] in wrong}
    right = [i for i in items if i["kind"] == "right" and i["item"] not in wrong]
    out = {
        "labelled right, but wrong": {k: {m: p[m, k] for m in models} for k in wrong},
        "no value on the new databases": unseen,
        "real errors from NULL | b": {k: {m: p[m, k] for m in models} for k in null},
        "right programs flagged at 50, of": {m: {l: [sum(p[m, i["item"]] >= 50 for i in right if i["lang"] == l),
                                                     sum(i["lang"] == l for i in right)] for l in analyse.LANGS}
                                             for m in models},
        "without the wrong labels": again([i for i in items if i["item"] not in wrong]),
        "without their questions, in every language": again(
            [i for i in items if i["kind"] == "real" or i["question"] not in questions]),
        "without the wrong labels and NULL | b": again([i for i in items if i["item"] not in wrong + null]),
    }
    json.dump(out, open(H / "results_posthoc.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
