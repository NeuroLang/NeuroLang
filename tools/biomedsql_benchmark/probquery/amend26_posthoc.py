"""Amendment 26, post hoc (not in the protocol): the form of the wrong programs of the two NeuroLang. No model call.
Writes results/amend26_posthoc.txt.

1. The programs with a count or an expected value, one // and the study after it, the form behind most wrong programs of Amendment 25
   (amend25_posthoc.py). In the earlier syntax the // comes before the event there; in the new one, before what is known.
2. The final programs where a name quantified by exists(...) is also in the same rule outside of it: they are two variables.
   In PROB[exists(r; a(s, r)) // l(r)], where the exists(...) is the whole event, the engine wrongly takes the two for one
   (found on 2026-12-26 after the run), so its answer can be the reference by accident. The readings are computed again
   with these answers counted as wrong, for this amendment and for the new NeuroLang of Amendment 25.
3. The records with a TypeError, and those with the error of a variable named like an aggregate ('int' object is not iterable)."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n5.json"))
out = ["# Amendment 26, written by amend26_posthoc.py, post hoc"]


def quantified(rule):
    """The names of the exists(...) of *rule*, and the rule without them."""
    names = set()
    while (m := re.search(r"exists\(\s*(\w+(?:\s*,\s*\w+)*)\s*;", rule)):
        depth, end = 1, m.start() + len("exists(")
        while depth and end < len(rule):
            depth += {"(": 1, ")": -1}.get(rule[end], 0)
            end += 1
        names |= set(re.findall(r"\w+", m[1]))
        inner = rule[m.end():end - 1]
        names |= quantified(inner)[0]
        rule = rule[:m.start()] + " " + rule[end:]
    return names, rule


def reused(query):
    for rule in re.split(r"\n(?=\s*\w+\([^\n]*:-)", query or ""):
        rule = re.sub(r"'[^']*'", "", rule)
        names, rest = quantified(rule)
        if names & set(re.findall(r"\w+", rest)):
            return True
    return False


for arm, title in (("qgt", "NeuroLang, earlier syntax"), ("qgs", "NeuroLang, // always given")):
    form, reuse, total, type_error, aggregate = Counter(), Counter(), Counter(), 0, 0
    for k in (1, 2, 3):
        for line in open(H / f"results/qwen38-27b-ilaas-a26-{arm}-r{k}/S2.jsonl"):
            type_error += "TypeError" in line
            aggregate += "object is not iterable" in line
            r = json.loads(line)
            q = " ".join((r["final_query"] or "").split())
            ok = bool(close(r["answer"], gold[r["id"]]["gold"]))
            total[ok] += 1
            three = [c for c in re.findall(r"(?:PROB|EXPECT)\[[^\]]*\]", q) if "COUNT(" in c or c.startswith("EXPECT")]
            form[ok] += any(c.count("//") == 1 and "selected_study(" in c.split("//")[1] for c in three)
            reuse[ok] += reused(r["final_query"])
    out += [f"{title}: {total[False]} wrong of {sum(total.values())}",
            f"  count or expected value, one // and the study after it: {form[True]} right, {form[False]} wrong",
            f"  a name of exists(...) also used outside of it: {reuse[True]} right, {reuse[False]} wrong",
            f"  records with a TypeError {type_error}, with the error of a variable named like an aggregate {aggregate}"]
import amend26 as a26  # noqa: E402  (it writes its own files again, the same)

R = dict(a26.R)
for arm in ("qgt", "qgs"):
    R[arm] = np.array([[ok and not reused(r["final_query"]) for ok, r in zip(oks, rs)] for oks, rs in zip(a26.R[arm], a26.recs[arm])], float)
    lo, hi = a26.ci(R[arm].mean(0))[1:]
    out.append(f"with the answers right by accident counted as wrong, {a26.ARMS[arm][1]}: right {R[arm].mean():.3f} [{lo:.3f}, {hi:.3f}]")
for title, x, y in (("new syntax minus earlier", "qgs", "qgt"), ("new syntax minus SQL with the advice", "qgs", "s1ep"),
                    ("earlier syntax minus SQL with the advice", "qgt", "s1ep")):
    d = (R[x] - R[y]).mean(0)
    out.append(f"  {title}: {a26.show(a26.ci(d))}; ten other types {a26.show(a26.ci(d, ~a26.new))}")
gold25 = json.load(open(H / "gold_n4.json"))
rs = [json.loads(l) for k in (1, 2, 3) for l in open(H / f"results/qwen38-27b-ilaas-a25-qgt-r{k}/S2.jsonl")]
ok = [bool(close(r["answer"], gold25[r["id"]]["gold"])) for r in rs]
out.append(f"Amendment 25, new NeuroLang: {sum(ok)} right of {len(rs)}, {sum(o and reused(r['final_query']) for o, r in zip(ok, rs))} of them "
           "with a name of exists(...) also used outside of it")
(H / "results/amend26_posthoc.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
