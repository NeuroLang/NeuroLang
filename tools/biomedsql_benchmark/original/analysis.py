"""The analysis of a scored run, written and hashed before any scored call.

    python analysis.py TAG            # results/TAG/analysis.{txt,json,tex}
    python analysis.py TAG --smoke    # the same on results/smoke-unscored/TAG
                                      # (a test of this script; no 544 check)

Reads the records of both arms (``N.jsonl`` or ``N.<k>.jsonl``, and
``S.jsonl``; the ``set_aside`` files of run.py are not records). Each of
the 544 scored questions must have exactly one record per arm.

* A question is **right** when EX is 1; **no answer** when the arm gave no
  accepted final query or its final query, run again, did not give a
  result (error, timeout, memory limit); **wrong** otherwise.
* **EX** and **JAC** per arm: the mean over the questions, in percent.
* **N - S**: the mean over questions of EX(N) - EX(S), paired, in points,
  with two 95% intervals (percentile bootstrap, DRAWS draws, seed 26):
  over templates (the templates resampled with all their questions, the
  ratio of sums, as ``power.py``) and over questions.
* **Verdict**: NeuroLang does not lose when the lower end of the interval
  over templates is above -MARGIN points.
* Beside it: the same on the 524 questions whose gold is not cut
  arbitrarily by its LIMIT (all but the 20 of ``results/ties.txt`` whose
  cut falls inside tied rows or has no ORDER BY), on the 512 not cut and on
  the 32 cut; EX per template; right / wrong / no answer counts; steps,
  tokens, seconds and the list-price cost of ``cost.py`` per question
  (qwen on ILAAS is billed 0 USD).

LaTeX macros: prefix ``\\bo``, letters only (``\\boExN``, ``\\boDiffLoT``...).
"""

import json
import re
import sys

import numpy as np

from cost import usd
from orig_common import HERE, RESULTS

MARGIN = 10.0
DRAWS, SEED = 10000, 26


def cut_sets():
    """(all 32 cut ids, the 20 whose cut is arbitrary) from ties.txt."""
    cut, arbitrary = set(), set()
    for line in (RESULTS / "ties.txt").read_text().splitlines():
        m = re.match(r"(Q\d+\.\d+)\s", line)
        if not m:
            continue
        cut.add(m.group(1))
        tied = re.search(r"\s(\d+) \(gold keeps (\d+)\)", line)
        if "any subset" in line or (tied and int(tied.group(1))
                                    > int(tied.group(2))):
            arbitrary.add(m.group(1))
    return cut, arbitrary


def load(folder, arm):
    files = [folder / f"{arm}.jsonl"] + sorted(folder.glob(f"{arm}.[0-9].jsonl"))
    recs = [json.loads(l) for f in files if f.exists() for l in open(f)]
    by = {}
    for r in recs:
        assert r["id"] not in by, f"two records of {r['id']} in {arm}"
        by[r["id"]] = r
    return by


def outcome(r):
    if r["ex"] == 1:
        return "right"
    ran = r.get("ran", r.get("final_query") is not None
                and not r.get("error"))
    return "wrong" if ran else "no answer"


def no_answer_kind(r):
    e = (r.get("error") or "").lower()
    if e.startswith("llmerror"):
        return "error of the model's endpoint"
    if "no final answer" in e or r.get("final_query") is None:
        return "no accepted final query"
    if "timed out" in e or ("took more than" in e and e.rstrip(".").endswith(" s")):
        return "final query over the time limit"
    if " mb" in e or "memory" in e:
        return "final query over the memory limit"
    return "final query gave no result"


def intervals(d, groups, rng):
    """95% intervals of the mean of d: over templates, over questions."""
    d = np.asarray(d, float)
    names = sorted(set(groups))
    sums = np.array([d[[g == t for g in groups]].sum() for t in names])
    sizes = np.array([sum(g == t for g in groups) for t in names])
    idx = rng.integers(len(names), size=(DRAWS, len(names)))
    by_t = np.percentile(sums[idx].sum(1) / sizes[idx].sum(1), [2.5, 97.5])
    qidx = rng.integers(len(d), size=(DRAWS, len(d)))
    by_q = np.percentile(d[qidx].mean(1), [2.5, 97.5])
    return [float(x) for x in by_t], [float(x) for x in by_q]


def compare(ids, N, S, tmpl, rng):
    if not ids:
        return None
    en = np.array([N[i]["ex"] for i in ids], float)
    es = np.array([S[i]["ex"] for i in ids], float)
    d = (en - es) * 100
    t, q = intervals(d, [tmpl[i] for i in ids], rng)
    return {"n": len(ids), "templates": len({tmpl[i] for i in ids}),
            "ex_N": 100 * en.mean(), "ex_S": 100 * es.mean(),
            "jac_N": 100 * np.mean([N[i]["jaccard"] for i in ids]),
            "jac_S": 100 * np.mean([S[i]["jaccard"] for i in ids]),
            "diff": float(d.mean()), "ci_templates": t, "ci_questions": q}


def per_question(recs):
    n = len(recs)
    tot = lambda f: sum(f(r) for r in recs) / n  # noqa: E731
    return {"steps": tot(lambda r: r.get("steps", 0)),
            "input_tokens": tot(lambda r: r["usage"].get("input", 0) or 0),
            "output_tokens": tot(lambda r: r["usage"].get("output", 0) or 0),
            "seconds": tot(lambda r: r.get("seconds", 0)),
            "list_usd": tot(lambda r: usd(r["usage"])),
            "total_hours": sum(r.get("seconds", 0) for r in recs) / 3600}


def tex_name(s):
    return "".join(w.capitalize() for w in re.findall(r"[A-Za-z]+", s))


def main(tag, smoke=False):
    folder = (RESULTS / "smoke-unscored" / tag) if smoke else RESULTS / tag
    N, S = load(folder, "N"), load(folder, "S")
    scored = [q for q in json.load(open(HERE / "questions.json"))
              if q["scored"]]
    tmpl = {q["id"]: q["template"] for q in scored}
    if smoke:
        ids = sorted(set(N) & set(S))
        tmpl = {i: N[i]["template"] for i in ids}
    else:
        ids = [q["id"] for q in scored]
        assert len(ids) == 544
        for arm, recs in (("N", N), ("S", S)):
            missing = set(ids) - set(recs)
            extra = set(recs) - set(ids)
            assert not missing and not extra, (arm, len(missing), extra)
    cut, arbitrary = cut_sets()
    assert smoke or (len(cut), len(arbitrary)) == (32, 20)
    rng = np.random.default_rng(SEED)
    out = {"tag": tag, "margin": MARGIN, "draws": DRAWS, "seed": SEED}
    out["all"] = compare(ids, N, S, tmpl, rng)
    out["unambiguous"] = compare([i for i in ids if i not in arbitrary],
                                 N, S, tmpl, rng)
    out["not_cut"] = compare([i for i in ids if i not in cut], N, S, tmpl, rng)
    out["cut"] = compare([i for i in ids if i in cut], N, S, tmpl, rng)
    lo = out["all"]["ci_templates"][0]
    out["does_not_lose"] = bool(lo > -MARGIN)
    out["outcomes"] = {arm: {k: sum(outcome(recs[i]) == k for i in ids)
                             for k in ("right", "wrong", "no answer")}
                       for arm, recs in (("N", N), ("S", S))}
    out["per_question"] = {arm: per_question([recs[i] for i in ids])
                           for arm, recs in (("N", N), ("S", S))}
    out["per_template"] = {
        t: {"n": sum(tmpl[i] == t for i in ids),
            "ex_N": 100 * np.mean([N[i]["ex"] for i in ids if tmpl[i] == t]),
            "ex_S": 100 * np.mean([S[i]["ex"] for i in ids if tmpl[i] == t])}
        for t in sorted({tmpl[i] for i in ids},
                        key=lambda t: int(t[1:]))}
    out["no_answer_kinds"] = {arm: {} for arm in "NS"}
    for arm, recs in (("N", N), ("S", S)):
        kinds = out["no_answer_kinds"][arm]
        for i in ids:
            if outcome(recs[i]) == "no answer":
                k = no_answer_kind(recs[i])
                kinds[k] = kinds.get(k, 0) + 1

    a = out["all"]
    fmt = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"  # noqa: E731
    lines = [f"# Analysis of {tag}{' (smoke, unscored)' if smoke else ''} "
             "(analysis.py)",
             f"questions {a['n']} in {a['templates']} templates; 95% "
             f"intervals, percentile bootstrap, {DRAWS} draws, seed {SEED}", ""]
    for key, label in (("all", "all questions (primary)"),
                       ("unambiguous", "without the 20 arbitrary cuts"),
                       ("not_cut", "gold not cut by its LIMIT"),
                       ("cut", "gold cut by its LIMIT")):
        c = out[key]
        if c is None:
            continue
        lines.append(
            f"{label:32s} n {c['n']:3d}  EX N {c['ex_N']:5.1f}  S "
            f"{c['ex_S']:5.1f}  JAC N {c['jac_N']:5.1f}  S {c['jac_S']:5.1f}"
            f"  N-S {c['diff']:+5.1f}  templates {fmt(c['ci_templates'])}"
            f"  questions {fmt(c['ci_questions'])}")
    lines += ["", f"verdict (lower end over templates {lo:+.1f} vs "
              f"-{MARGIN:.0f}): NeuroLang "
              f"{'does not lose' if out['does_not_lose'] else 'loses'}", ""]
    for arm in "NS":
        o, p = out["outcomes"][arm], out["per_question"][arm]
        lines.append(
            f"{arm}: right {o['right']}  wrong {o['wrong']}  no answer "
            f"{o['no answer']};  per question {p['steps']:.1f} steps, "
            f"{p['input_tokens']:.0f} input and {p['output_tokens']:.0f} "
            f"output tokens, {p['seconds']:.0f} s, {p['list_usd']:.4f} USD "
            f"at list price (billed 0); {p['total_hours']:.1f} h in all")
    for arm in "NS":
        lines += ["", f"{arm}, no answer, by kind:"] + [
            f"  {n:4d}  {e}"
            for e, n in out["no_answer_kinds"][arm].items()]
    lines += ["", "template    n   EX N   EX S"] + [
        f"{t:8s} {v['n']:4d}  {v['ex_N']:5.1f}  {v['ex_S']:5.1f}"
        for t, v in out["per_template"].items()]
    (folder / "analysis.txt").write_text("\n".join(lines) + "\n")
    (folder / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")

    macros = {"Margin": f"{MARGIN:.0f}", "Verdict": "does not lose"
              if out["does_not_lose"] else "loses"}
    for key in ("all", "unambiguous", "not_cut", "cut"):
        c = out[key]
        if c is None:
            continue
        k = "" if key == "all" else tex_name(key)
        macros.update({
            f"N{k}": str(c["n"]), f"ExN{k}": f"{c['ex_N']:.1f}",
            f"ExS{k}": f"{c['ex_S']:.1f}", f"JacN{k}": f"{c['jac_N']:.1f}",
            f"JacS{k}": f"{c['jac_S']:.1f}", f"Diff{k}": f"{c['diff']:.1f}",
            f"DiffLoT{k}": f"{c['ci_templates'][0]:.1f}",
            f"DiffHiT{k}": f"{c['ci_templates'][1]:.1f}",
            f"DiffLoQ{k}": f"{c['ci_questions'][0]:.1f}",
            f"DiffHiQ{k}": f"{c['ci_questions'][1]:.1f}"})
    for arm in "NS":
        o, p = out["outcomes"][arm], out["per_question"][arm]
        macros.update({f"Right{arm}": str(o["right"]),
                       f"Wrong{arm}": str(o["wrong"]),
                       f"NoAnswer{arm}": str(o["no answer"]),
                       f"Steps{arm}": f"{p['steps']:.1f}",
                       f"Seconds{arm}": f"{p['seconds']:.0f}",
                       f"Usd{arm}": f"{p['list_usd']:.3f}"})
    (folder / "analysis.tex").write_text(
        "% written by analysis.py\n" + "".join(
            f"\\newcommand{{\\bo{k}}}{{{v}}}\n" for k, v in macros.items()))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv[2:])
