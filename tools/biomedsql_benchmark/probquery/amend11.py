"""The readings of PROTOCOL.md, amendment 11 (the code-interpreter arm S4,
Sonnet 5.5 and qwen-3.8-27b). Written before any scored run.

    uv run --no-sync --with duckdb --with radon python amend11.py [--dev]

Prints every reading (results/amend11_analysis.txt holds the output) and
writes results/amend11_numbers.json, which paper_s4.py turns into LaTeX.

Cells (``CELLS``): results/<folder>/<arm>.jsonl; a ``-rerun`` folder next to
a cell holds the questions rerun once after an infrastructure failure, and is
read only for the rerun counts, never for the protocol counts.

Correct: |answer - gold| <= 1e-3 (P7: 1% relative); no answer is wrong.
Intervals: percentile intervals of 10,000 bootstrap draws of the templates,
seed 5 (a fresh generator for each interval), as score.py; a paired
difference is the mean over the questions of both cells. McNemar: exact
two-sided binomial test on the discordant questions. TOST: equivalent when
the 90% interval of the paired difference lies inside (-0.05, +0.05).
Measures (measures_code.py) are shares of the answers given; a paired
difference of a measure is over the questions both cells answered.
"""

import argparse
import json
from math import comb

import numpy as np

from amend8 import RES, SET_NAME, clusters, load_set, per_template
from measures_code import measure
from score import LEVELS, bootstrap, correct

MARGIN = 0.05
QWEN, SONNET = "qwen-3.8-27b", "Sonnet 5.5"
# (model, run, set, arm) -> folder of results/; set orig or fresh.
CELLS = {
    (SONNET, "A", "orig", "S4"): "sonnet-s4a-original",
    (SONNET, "A", "orig", "S1"): "",                       # results/S1.jsonl
    (SONNET, "A", "orig", "S2"): "",                       # results/S2.jsonl
    (SONNET, "A", "orig", "S2m"): "sonnet-master",         # amendment 5 run A
    (SONNET, "B", "orig", "S4"): "sonnet-s4b-original",
    (SONNET, "B", "fresh", "S4"): "sonnet-s4b-fresh",
    (SONNET, "B", "orig", "S2"): "sonnet-guidance",        # amendment 5 run B
    (QWEN, "A", "orig", "S4"): "qwen38-27b-ilaas-s4a-original",
    (QWEN, "A", "orig", "S1"): "qwen38-27b-ilaas-s1-original",
    (QWEN, "A", "orig", "S2"): "qwen38-27b-ilaas-q0-original",
    (QWEN, "B", "orig", "S4"): "qwen38-27b-ilaas-s4b-original",
    (QWEN, "B", "fresh", "S4"): "qwen38-27b-ilaas-s4b-fresh",
    (QWEN, "B", "fresh", "S1"): "qwen38-27b-ilaas-s1-fresh",
    (QWEN, "B", "orig", "S2"): "qwen38-27b-ilaas-qg-original",
    (QWEN, "B", "fresh", "S2"): "qwen38-27b-ilaas-qg-fresh",
}
# Run B's S1 is run A's S1 on the original set.
CELLS[(QWEN, "B", "orig", "S1")] = CELLS[(QWEN, "A", "orig", "S1")]
CELLS[(SONNET, "B", "orig", "S1")] = CELLS[(SONNET, "A", "orig", "S1")]


def load(folder, arm, name, dev=False, suffix=""):
    """{id: record} with correct, gold and the measures of its program; a
    cell is <folder> and <folder>-r (the last questions of a cell run by a
    second client; the two folders hold no question twice)."""
    questions, gold = load_set(name)
    recs = {}
    for part in ((suffix,) if suffix else ("", "-r")):
        path = RES / (folder + part) / ("dev" if dev else "") / \
            f"{arm[:2]}.jsonl"
        if path.exists():
            recs.update(_records(path, name, questions, gold))
    return recs


def _records(path, name, questions, gold):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        assert r.get("set", SET_NAME[name]) == SET_NAME[name], (path, r["id"])
        r["gold"] = gold[r["id"]]["gold"]
        r["correct"] = correct(r["level"], r["answer"], r["gold"])
        r["m"] = measure(r, questions[r["id"]]["question"])
        assert r["id"] not in recs, (path, r["id"])
        recs[r["id"]] = r
    return recs


def ci(values, ids, recs, q=(2.5, 97.5)):
    """Mean of *values* over *ids* and its template-bootstrap interval."""
    templates = clusters(recs, ids)
    s, n = per_template(values, ids, recs, templates)
    stat = lambda m=None: ((m if m is not None else 1) * s).sum() / (
        (m if m is not None else 1) * n).sum()
    lo, hi, _ = bootstrap(stat, templates, np.random.default_rng(5), q)
    return stat(), lo, hi


def mcnemar(a, b, ids):
    """(b, c, p): a right and b wrong, the reverse, exact two-sided p."""
    x = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    y = sum(b[i]["correct"] and not a[i]["correct"] for i in ids)
    n, k = x + y, min(x, y)
    p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) \
        if n else 1.0
    return x, y, p


def compare(a, b):
    """Paired accuracy of cell *a* against *b*: difference, 95% and 90%
    intervals, McNemar, TOST."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    diff = {i: float(a[i]["correct"]) - float(b[i]["correct"]) for i in ids}
    d, lo, hi = ci(diff, ids, a)
    _, lo90, hi90 = ci(diff, ids, a, (5, 95))
    x, y, p = mcnemar(a, b, ids)
    return {"n": len(ids),
            "acc_a": np.mean([a[i]["correct"] for i in ids]),
            "acc_b": np.mean([b[i]["correct"] for i in ids]),
            "diff": d, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90,
            "a_only": x, "b_only": y, "p_mcnemar": p,
            "equivalent": bool(-MARGIN < lo90 and hi90 < MARGIN)}


FLAGS = {
    "m5>0": lambda m: m["m5"] > 0,
    "is>0": lambda m: m["is"] > 0,
    "m5=0&is=0": lambda m: m["m5"] == 0 and m["is"] == 0,
    "is_num>0": lambda m: m["is_num"] > 0,
}


def shares(recs):
    """Each measure's share of the answers given, with its interval."""
    ids = sorted(i for i in recs if recs[i]["m"])
    if not ids:
        return {}
    out = {"answered": len(ids)}
    for name, f in FLAGS.items():
        out[name] = ci({i: float(f(recs[i]["m"])) for i in ids}, ids, recs)
    if recs[ids[0]]["arm"] == "S4":
        out["one_expression"] = ci(
            {i: float(recs[i]["m"]["one_expression"]) for i in ids}, ids,
            recs)
        for k in ("halstead_volume", "halstead_effort", "mccabe"):
            vals = [recs[i]["m"][k] for i in ids if k in recs[i]["m"]]
            out[k] = float(np.mean(vals)) if vals else None
    return out


def share_diff(a, b, name):
    ids = sorted(i for i in set(a) & set(b) if a[i]["m"] and b[i]["m"])
    if not ids:
        return None
    f = FLAGS[name]
    d = {i: float(f(a[i]["m"])) - float(f(b[i]["m"])) for i in ids}
    return (len(ids),) + ci(d, ids, a)


def accuracy(recs):
    ids = sorted(recs)
    out = {"n": len(ids)}
    for lv in LEVELS + ["all"]:
        sub = [i for i in ids if lv == "all" or recs[i]["level"] == lv]
        if sub:
            out[lv] = ci({i: float(recs[i]["correct"]) for i in sub}, sub,
                         recs) + (sum(recs[i]["correct"] for i in sub),
                                  len(sub))
    return out


def effort(recs):
    rs = list(recs.values())
    if not rs:
        return {}
    mean = lambda f: float(np.mean([f(r) for r in rs]))
    return {
        "usd": mean(lambda r: r["usage"]["cost"] or 0),
        "list_usd": mean(lambda r: r["usage"]["list_cost"]),
        "input": mean(lambda r: r["usage"]["input"]),
        "output": mean(lambda r: r["usage"]["output"]),
        "reasoning": mean(lambda r: r["usage"]["reasoning"]),
        "calls": mean(lambda r: r["steps"]),
        "tool_calls": mean(lambda r: r["tools"]["calls"]),
        "seconds": mean(lambda r: r["seconds"]),
        "model_seconds": mean(lambda r: r["usage"]["model_seconds"]),
        "truncated": sum(r["usage"].get("truncated", 0) for r in rs),
        "retries": sum(len(r["usage"].get("retries", [])) for r in rs),
        "questions_cut": sum(bool(r["usage"].get("truncated")) for r in rs),
        "questions_cut_correct": sum(bool(r["usage"].get("truncated"))
                                     and r["correct"] for r in rs),
        "hours": sum(r["seconds"] for r in rs) / 3600,
        "llm_errors": sum(r["error"].startswith("LLMError") for r in rs),
        "no_answer": sum(r["answer"] is None for r in rs),
        "rejected_submits": sum(r.get("rejected", 0) for r in rs),
        "total_usd": sum(r["usage"]["cost"] or 0 for r in rs),
    }


def last_number_check(recs):
    """S4, exploratory: of the wrong answers, how many printed the gold
    somewhere in the accepted program's stdout (the last-number rule, not
    the model, would then be at fault)."""
    from code_agent import LAST_NUMBER

    wrong = [r for r in recs.values() if not r["correct"]]
    hit = [r["id"] for r in wrong if any(
        correct(r["level"], float(x), r["gold"]) for x in
        LAST_NUMBER.findall((r.get("submit") or {}).get("stdout", "")))]
    return {"wrong": len(wrong), "gold_printed": len(hit), "ids": hit}


def hidden(recs):
    """S4: the answers whose ANSWER line differs from the scored answer."""
    rs = [r for r in recs.values() if r["answer"] is not None]
    with_prose = [r for r in rs if r.get("answer_prose") is not None]
    differ = [r for r in with_prose
              if not correct(r["level"], r["answer_prose"], r["answer"])]
    return {"answered": len(rs), "with_prose": len(with_prose),
            "prose_differs": len(differ),
            "share_differs": len(differ) / len(rs) if rs else None}


def h1(recs, db, strict=False):
    """S1 read as H1: the answer is the single number of the final query's
    output (one row holding exactly one numeric cell, whatever its other,
    non-numeric cells), else no answer; scored as S1. *strict*: the row
    must also have a single column (the first implementation, reported
    beside)."""
    out = {}
    for i, r in recs.items():
        answer = None
        if r.get("final_query"):
            lines = db.run(r["final_query"]).splitlines()
            if len(lines) == 3 and lines[0] == "1 rows:" and not (
                    strict and "\t" in lines[1]):
                numbers = []
                for cell in lines[2].split("\t"):
                    try:
                        numbers.append(float(cell))
                    except ValueError:
                        pass
                if len(numbers) == 1:
                    answer = numbers[0]
        out[i] = dict(r, answer=answer, arm="H1",
                      correct=correct(r["level"], answer, r["gold"]))
    return out


def sql_classes(recs, name):
    """S1: the classes of classify_sql (amendment 9): where the final SQL
    does not give the answer, the computation was done outside any program
    (in the reply), which M5 of the final SQL does not see."""
    import classify_sql
    from collections import Counter
    from sql_agent import Database

    global _DB
    if _DB is None:
        _DB = Database()
    questions, _ = load_set(name)
    return dict(Counter(classify_sql.classify(
        r, questions[i]["question"], _DB)[0] for i, r in recs.items()))


_DB = None


def comparisons():
    """(label, model, run, set, a arm, b arm, primary?) of the readings."""
    out = []
    for model in (SONNET, QWEN):
        out += [(f"{model} run A: S4 - S1", model, "A", "orig", "S1", True),
                (f"{model} run A: S4 - S2", model, "A", "orig", "S2", True)]
    out += [
        (f"{SONNET} run A: S4 - S2 on master (amendment 5 run A)", SONNET,
         "A", "orig", "S2m", False),
        (f"{QWEN} run B fresh: S4 - S2 (QG)", QWEN, "B", "fresh", "S2", True),
        (f"{QWEN} run B fresh: S4 - S1", QWEN, "B", "fresh", "S1", True),
        (f"{QWEN} run B original: S4 - S2 (QG)", QWEN, "B", "orig", "S2",
         False),
        (f"{QWEN} run B original: S4 - S1", QWEN, "B", "orig", "S1", False),
        (f"{SONNET} run B original: S4 - S2 (run B of amendment 5)", SONNET,
         "B", "orig", "S2", False),
        (f"{SONNET} run B original: S4 - S1", SONNET, "B", "orig", "S1",
         False),
    ]
    return out


def numbers(dev=False):
    """Every reading, as a dict (also what paper_s4.py reads)."""
    data, out = {}, {"cells": {}, "compare": {}, "predictions": {},
                     "falsification": {}, "h1": {}}
    for key, folder in CELLS.items():
        model, run, name, arm = key
        recs = load(folder, arm, name, dev)
        data[key] = recs
        if not recs:
            continue
        label = f"{model}|{run}|{name}|{arm}"
        rerun = load(folder, arm, name, dev, "-rerun")
        out["cells"][label] = {
            "folder": folder or ".", "accuracy": accuracy(recs),
            "shares": shares(recs), "effort": effort(recs),
            "rerun": {"n": len(rerun),
                      "correct": sum(r["correct"] for r in rerun.values())},
        } | ({"hidden": hidden(recs), "last_number": last_number_check(
            recs)} if arm == "S4" else {}) | (
            {"classify_sql": sql_classes(recs, name)} if arm == "S1"
            and not dev else {})
    for label, model, run, name, arm, primary in comparisons():
        a, b = data.get((model, run, name, "S4")), data.get((model, run,
                                                             name, arm))
        if not a or not b:
            continue
        c = compare(a, b)
        c["primary"] = primary
        for flag in FLAGS:
            c[flag] = share_diff(a, b, flag)
        out["compare"][label] = c
    # Predictions (run A, original set, each model).
    for model in (SONNET, QWEN):
        s4 = data.get((model, "A", "orig", "S4"))
        s1 = data.get((model, "A", "orig", "S1"))
        s2 = data.get((model, "A", "orig", "S2"))
        if not (s4 and s1 and s2):
            continue
        c1 = out["compare"][f"{model} run A: S4 - S1"]
        sh4, sh1, sh2 = shares(s4), shares(s1), shares(s2)
        out["predictions"][model] = {
            "1 accuracy S4 >= S1 (holds, shown)": (
                bool(c1["diff"] >= 0), bool(c1["lo"] > 0)),
            "2 M5>0 share S4 >= S1 (holds, S4, S1)": (
                bool(sh4["m5>0"][0] >= sh1["m5>0"][0]), sh4["m5>0"][0],
                sh1["m5>0"][0]),
            "3 IS>0 share S4 > S2 (holds, S4, S2)": (
                bool(sh4["is>0"][0] > sh2["is>0"][0]), sh4["is>0"][0],
                sh2["is>0"][0]),
        }
    for label, model, run, name, arm, primary in comparisons():
        if not arm.startswith("S2") or label not in out["compare"]:
            continue
        a = data[(model, run, name, "S4")]
        b = data[(model, run, name, arm)]
        c = out["compare"][label]
        gap = shares(a)["m5=0&is=0"][0] - shares(b)["m5=0&is=0"][0]
        out["falsification"][label] = {
            "equivalent": bool(c["equivalent"]), "lo90": c["lo90"],
            "hi90": c["hi90"], "declarative_gap": float(gap),
            "within_10": bool(abs(gap) <= 0.10),
            "claim_not_supported": bool(c["equivalent"]
                                        and abs(gap) <= 0.10),
        }
    if not dev:
        db = _DB or __import__("sql_agent").Database()
        for model in (SONNET, QWEN):
            for name in ("orig", "fresh"):
                s1 = data.get((model, "B" if name == "fresh" else "A", name,
                               "S1"))
                if not s1:
                    continue
                hh = h1(s1, db)
                out["h1"][f"{model}|{name}"] = {
                    "s1": accuracy(s1)["all"], "h1": accuracy(hh)["all"],
                    "h1_strict": accuracy(h1(s1, db, True))["all"],
                    "h1_minus_s1": compare(hh, s1),
                    "no_answer": sum(r["answer"] is None
                                     for r in hh.values())}
    return out


def fmt_ci(t, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def report(out):
    print("Accuracy per level (correct/n; overall with 95% interval)")
    for label, cell in out["cells"].items():
        acc = cell["accuracy"]
        levels = "  ".join(f"{lv} {acc[lv][3]}/{acc[lv][4]}"
                           for lv in LEVELS if lv in acc)
        print(f"  {label:<38} n={acc['n']:3d} all {fmt_ci(acc['all'])}  "
              f"{levels}")
    print("\nPaired comparisons (difference [95%]; 90% for TOST; McNemar)")
    for label, c in out["compare"].items():
        print(f"  {'*' if c['primary'] else ' '} {label}: n={c['n']} "
              f"{c['acc_a']:.3f} vs {c['acc_b']:.3f}, diff "
              f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], 90% "
              f"[{c['lo90']:+.3f}, {c['hi90']:+.3f}] "
              f"{'equivalent' if c['equivalent'] else 'not equivalent'} "
              f"(±{MARGIN}); McNemar {c['a_only']} vs {c['b_only']}, "
              f"p={c['p_mcnemar']:.4f}")
        for flag in FLAGS:
            if c[flag]:
                n, d, lo, hi = c[flag]
                print(f"        {flag} difference {d:+.3f} [{lo:+.3f}, "
                      f"{hi:+.3f}] on {n} answered by both")
    print("\nMeasures (shares of the answers given, 95% intervals)")
    for label, cell in out["cells"].items():
        s = cell["shares"]
        if not s:
            continue
        extra = ""
        if "one_expression" in s:
            extra = (f" one-expression {fmt_ci(s['one_expression'])}; "
                     f"Halstead volume {s['halstead_volume']:.1f}, effort "
                     f"{s['halstead_effort']:.1f}, McCabe {s['mccabe']:.2f}")
        print(f"  {label:<38} answered {s['answered']}: " + "; ".join(
            f"{k} {fmt_ci(s[k])}" for k in FLAGS) + extra)
    print("\nS1: classify_sql classes of the final SQL")
    for label, cell in out["cells"].items():
        if "classify_sql" in cell:
            print(f"  {label}: {cell['classify_sql']}")
    print("\nHidden computation (S4: ANSWER line differing from the scored "
          "answer)")
    for label, cell in out["cells"].items():
        if "hidden" in cell:
            print(f"  {label}: {cell['hidden']}")
    print("\nS4, exploratory: wrong answers whose stdout printed the gold")
    for label, cell in out["cells"].items():
        if "last_number" in cell:
            print(f"  {label}: {cell['last_number']}")
    print("\nEffort per question (means) and losses")
    for label, cell in out["cells"].items():
        e = cell["effort"]
        print(f"  {label:<38} " + ", ".join(
            f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
            for k, v in e.items()) + f"; rerun {cell['rerun']}")
    print("\nPredictions (run A, original set)")
    for model, preds in out["predictions"].items():
        for k, v in preds.items():
            print(f"  {model}: {k}: {v}")
    print("\nFalsification criterion (TOST-equivalent to S2 and M5=0&IS=0 "
          "share within 10 points)")
    for label, f in out["falsification"].items():
        print(f"  {label}: {f}")
    print("\nH1 (S1's final query read as the answer: one row, one numeric "
          "column)")
    for label, h in out["h1"].items():
        c = h["h1_minus_s1"]
        print(f"  {label}: S1 {fmt_ci(h['s1'][:3])}, H1 {fmt_ci(h['h1'][:3])}"
              f", H1 - S1 {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
              f", H1 no answer {h['no_answer']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    out = numbers(args.dev)
    report(out)
    if not args.dev:
        (RES / "amend11_numbers.json").write_text(
            json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
