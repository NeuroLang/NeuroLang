"""Amendment 23, POST HOC (written after the NeuroLang records were read; not a registered reading): how the
wrong answers of NeuroLang and SQL are wrong. Reads the result files only.

    python amend23_posthoc.py    # writes results/amend23_posthoc.txt and results/amend23_posthoc_macros.tex

  no study chosen   the final program never uses selected_study: "some study" replaces "a study", so the support
                    is taken over all studies at once (NeuroLang only)
  joint             the answer is the reference times the share of studies about the concept (within 5 %): the
                    probability that the study is about the concept AND the event, not the event GIVEN the concept
"""
import json
from collections import Counter
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
gold = json.load(open(H / "gold_n3.json"))
N = json.load(open(H / "results" / "amend23_build_schaefer400.json"))["n_train"]
out, mac = ["# Amendment 23, post hoc: the wrong answers by cause (amend23_posthoc.py)"], {}


def cause(r, g, datalog):
    a = r.get("answer")
    if close(a, g["gold"]):
        return "right"
    if a is None:
        return "no answer"
    if datalog and "selected_study" not in (r.get("final_query") or ""):
        return "no study chosen"
    joint = g["gold"] * g["n_train"] / N
    if g["kind"] not in ("given", "reverse") and abs(a - joint) <= 0.05 * joint:
        return "joint"
    return "other"


for arm, f, name, key in (("qg", "S2", "NeuroLang, guided", "Nl"), ("s1e", "S1", "SQL, rules by hand", "Sql")):
    c, by = Counter(), {}
    for k in (1, 2, 3):
        for r in map(json.loads, open(H / "results" / f"qwen38-27b-ilaas-a23-{arm}-r{k}" / f"{f}.jsonl")):
            w = cause(r, gold[r["id"]], arm == "qg")
            c[w] += 1
            by.setdefault(w, Counter())[gold[r["id"]]["kind"]] += 1
    out.append(f"{name}: {sum(c.values())} answers")
    out += [f"  {w:16s} {n:4d}   " + ", ".join(f"{k} {v}" for k, v in by[w].most_common()) for w, n in c.most_common()]
    for w, t in (("right", "Right"), ("no study chosen", "NoStudy"), ("joint", "Joint"), ("other", "Other"), ("no answer", "None")):
        mac[f"RAp{key}{t}"] = c[w]
    mac[f"RAp{key}All"] = sum(c.values())
(H / "results" / "amend23_posthoc.txt").write_text("\n".join(out) + "\n")
(H / "results" / "amend23_posthoc_macros.tex").write_text("% written by amend23_posthoc.py; POST HOC\n" + "".join(
    f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print("\n".join(out))
