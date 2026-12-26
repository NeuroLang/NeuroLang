"""Every analysis of the protocol, from readings/*.jsonl to results.json. Written before the first reading.

    python h2/analyse.py            # the results
    python h2/analyse.py invented   # the same code on invented scores, to test it; writes nothing
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

from stats import auc, catch, gap, interval, primary

H = Path(__file__).resolve().parent
CONFIG = json.load(open(H / "config.json"))
LANGS = ("sql", "provsql", "neurolang")


def scores():
    """{(checker, item): mean p_wrong of its valid readings}, and the count of readings that gave no valid answer."""
    got, bad = collections.defaultdict(list), collections.Counter()
    for f in sorted((H / "readings").glob("*.jsonl")):
        for r in map(json.loads, open(f)):
            try:
                got[r["model"], r["item"]].append(min(100, max(0, json.loads(r["text"])["p_wrong"])))
            except (KeyError, ValueError, TypeError):
                got[r["model"], r["item"]]
                bad[r["model"]] += 1
    return {k: float(np.mean(v)) if v else 50.0 for k, v in got.items()}, bad


def invented(items, seed=0):
    rng = np.random.default_rng(seed)
    shift = {"sql": 10, "provsql": 25, "neurolang": 25}
    return {(m, i["item"]): float(np.clip(rng.normal(30 + shift[i["lang"]] * (i["kind"] != "right"), 15), 0, 100))
            for m in CONFIG["readings"] for i in items}, collections.Counter()


def main(fake=False):
    items = json.load(open(H / "items.json"))
    p, bad = invented(items) if fake else scores()
    ts = sorted({i["template"] for i in items})
    models = [m for m in CONFIG["readings"] if any(k[0] == m for k in p)]
    first = [m for m in CONFIG["primary"] if m in models]

    def table(checkers, wrong="planted", keep=lambda i: True, langs=LANGS):
        """{(checker, lang): (scores, wrong, template)} of the right programs and the wrong ones of a kind."""
        out = {}
        for m in checkers:
            for l in langs:
                s = [i for i in items if i["lang"] == l and i["kind"] in ("right", wrong) and keep(i)]
                out[m, l] = (np.array([p[m, i["item"]] for i in s]), np.array([i["kind"] != "right" for i in s]),
                             np.array([ts.index(i["template"]) for i in s]))
        return out

    def by_language(t, stat):
        return {l: float(np.mean([stat(s[~w], s[w]) for (_, k), (s, w, _) in t.items() if k == l])) for l in LANGS}

    def compare(t, stat=primary):
        lo, hi = interval(t, stat, draws=CONFIG["draws"])
        return {**by_language(t, stat), "gap": float(gap(t, stat)), "low": float(lo), "high": float(hi)}

    def one_language(t, lang):
        """The gap of one probabilistic language: the other one is replaced by it."""
        return {(m, "neurolang" if l != "sql" else l): v for (m, l), v in t.items() if l in ("sql", lang)} | {
            (m, "provsql"): v for (m, l), v in t.items() if l == lang}

    flagged = lambda right, wrong, a=None, b=None: float(np.average(wrong >= 50, weights=b))
    rejected = lambda right, wrong, a=None, b=None: float(np.average(right >= 50, weights=a))
    own = {q for q in {i["question"] for i in items} if all(
        i["origin"] == "own" for i in items if i["question"] == q and i["kind"] != "real")}
    main_table = table(first)
    out = {
        "primary": compare(main_table),
        "catch at 10% false rejections": compare(main_table, catch),
        "area under the curve": compare(main_table, auc),
        "flagged at 50, wrong programs": compare(main_table, flagged),
        "flagged at 50, right programs": compare(main_table, rejected),
        "neurolang - sql": compare(one_language(main_table, "neurolang")),
        "provsql - sql": compare(one_language(main_table, "provsql")),
        "real errors": compare(table(first, "real")),
        "real errors, wrong answer": compare(table(first, "real", lambda i: i["error"] in (None, "real: wrong answer"))),
        "real errors, right by luck": compare(table(first, "real", lambda i: i["error"] in (None, "real: right by luck"))),
        "agent's own right programs only": compare(table(first, keep=lambda i: i["question"] in own)),
        "checkers": {m: compare(table([m])) for m in models},
        "errors": {e: by_language(table(first, keep=lambda i, e=e: i["error"] in (None, e)), flagged)
                   for e in sorted({i["error"] for i in items if i["kind"] == "planted"})},
        "invalid readings": dict(bad),
    }
    r = out["primary"]
    cost = out["flagged at 50, right programs"]["gap"]
    out["decision"] = {
        "supported": r["low"] > 0,
        "F1 interval includes 0": r["low"] <= 0,
        "F2 the checkers do not check": min(out["area under the curve"][l] for l in LANGS[1:]) <= CONFIG["fail"]["auc"],
        "F3 reversed for two checkers": sum(c["gap"] < 0 for c in out["checkers"].values()) >= 2,
        "F4 more right programs flagged": cost >= CONFIG["fail"]["cost"],
        "ceiling": r["sql"] >= CONFIG["fail"]["ceiling"],
    }
    if not fake:
        json.dump(out, open(H / "results.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] == ["invented"])
