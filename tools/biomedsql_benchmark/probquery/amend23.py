"""Amendment 23: the readings of PROTOCOL.md, from the result files only.

    uv run --no-sync --with duckdb --with numpy --with networkx --with radon python amend23.py [--res DIR]
    # writes results/amend23_analysis.txt and results/amend23_macros.tex

Part A reads results/amend23_heldout_{schaefer400,destrieux}.json. Part B reads
results/qwen38-27b-ilaas-a23-{s0,s1e,qg}-r{1,2,3}/, questions_n3.json and gold_n3.json. No model call.
Right: |answer - gold| <= min(max(0.05 gold, 1e-4), 0.01) (score_lists.close); no answer is wrong.
Intervals: 95 %, 10,000 draws of questions within each type, the three runs of a question kept together, seed 23.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from score_lists import close

H = Path(__file__).resolve().parent
ARMS = {"s0": ("S0", "LLM alone"), "s1e": ("S1", "SQL, probability rules by hand"), "qg": ("S2", "NeuroLang, guided")}
RUNS, DRAWS = 3, 10000
KINDS = ["one", "any", "both", "onlyfirst", "twoplus", "expected", "given", "reverse"]
WORD = {"half": "Half", "integrated": "Integ", "count": "Count"}
out, mac = [], {}


def P(s=""):
    out.append(s)
    print(s)


def ci(x, f="{:.3f}"):
    return f"{f.format(x['point'])} [{f.format(x['ci'][0])}, {f.format(x['ci'][1])}]"


def part_a(res):
    for atlas in ("schaefer400", "destrieux"):
        p = res / f"amend23_heldout_{atlas}.json"
        if not p.exists():
            P(f"## Part A, {atlas}: no file")
            continue
        r = json.load(open(p))
        A = atlas[:4].capitalize()
        P(f"## Part A, {atlas}: {r['n_train']} training and {r['n_heldout']} held-out studies, {r['n_concepts']} concepts")
        mac[f"RA{A}Held"], mac[f"RA{A}Train"] = f"{r['n_heldout']:,}", f"{r['n_train']:,}"
        for ev, d in r["events"].items():
            for name, s in d.items():
                line = f"  {ev:8s}{name:11s}" + "  ".join(f"{k} {ci(s[k])}" for k in ("base_rate", "gap", "rece", "ece5", "skill"))
                P(line)
                for k in ("gap", "rece", "skill"):
                    t = f"RA{A}{ev.capitalize()}{WORD[name]}{k.capitalize()}"
                    mac[t], mac[t + "Lo"], mac[t + "Hi"] = (f"{v:.2f}" if k == "gap" else f"{v:.3f}" for v in (s[k]["point"], *s[k]["ci"]))
                if name != "count":
                    x = s["rece_minus_count"]
                    P(f"  {'':8s}{'':11s}rece minus the count's {ci(x, '{:+.3f}')}: {x['reading']}")
                    t = f"RA{A}{ev.capitalize()}{WORD[name]}Diff"
                    mac[t], mac[t + "Lo"], mac[t + "Hi"] = (f"{v:+.3f}" for v in (x["point"], *x["ci"]))
        P("  half minus count, both scored on the count's outcome: " + "; ".join(
            f"{k} {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for k, v in r["common_outcome_half_minus_count"].items()))
        P()


def reason(r):
    e = r.get("error") or ""
    if r.get("answer") is not None:
        return "a number"
    if r.get("wall_clock_stub"):
        return "none: watchdog"
    if "steps" in e:
        return "none: step limit"
    return "none: " + (e[:40] or "no error text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=H / "results")
    res = ap.parse_args().res
    P("# Amendment 23, written by amend23.py")
    part_a(res)
    qs = {q["id"]: q for q in json.load(open(H / "questions_n3.json")) if q["split"] == "scored"}
    gold = json.load(open(H / "gold_n3.json"))
    ids = list(qs)
    kind = np.array([gold[i]["kind"] for i in ids])
    X, recs = {}, {}
    P(f"## Part B: {len(ids)} questions, qwen-3.8-27b")
    for a, (f, label) in ARMS.items():
        runs = []
        for k in range(1, RUNS + 1):
            p = res / f"qwen38-27b-ilaas-a23-{a}-r{k}" / f"{f}.jsonl"
            rs = {r["id"]: r for r in map(json.loads, open(p))} if p.exists() else {}
            if set(rs) != set(ids):
                P(f"  {label}, run {k}: {len(rs)} of {len(ids)} records")
            runs.append(rs)
        if all(set(r) == set(ids) for r in runs):
            recs[a] = runs
            X[a] = np.array([[close(r[i].get("answer"), gold[i]["gold"]) for i in ids] for r in runs], float)
    if not X:
        P("  no complete arm yet")
    rng = np.random.default_rng(23)
    draws = np.concatenate([rng.choice(np.flatnonzero(kind == k), (DRAWS, (kind == k).sum())) for k in KINDS], 1)

    def boot(v):
        return {"point": v.mean(), "ci": np.percentile(v[draws].mean(1), [2.5, 97.5])}
    for a, x in X.items():
        b = boot(x.mean(0))
        P(f"  {ARMS[a][1]}: right {ci(b)}; by run {', '.join(str(int(v)) for v in x.sum(1))} of {len(ids)}; "
          f"right in all three runs {int((x.sum(0) == RUNS).sum())}")
        P("    by type: " + ", ".join(f"{k} {x[:, kind == k].mean():.2f}" for k in KINDS))
        P("    by wording: " + ", ".join(f"{w} {x[:, np.array([qs[i]['template'] == w for i in ids])].mean():.2f}" for w in ("W0", "W1")))
        c = Counter(reason(r[i]) for r in recs[a] for i in ids)
        P("    answers: " + "; ".join(f"{k} x{n}" for k, n in c.most_common()))
        u = [r[i] for r in recs[a] for i in ids]
        P(f"    per question: {np.mean([r.get('seconds', 900) for r in u]):.0f} s, {np.mean([r['steps'] for r in u]):.1f} replies, "
          f"{np.mean([r['usage'].get('list_cost', 0) for r in u]):.3f} USD at list price, billed {sum(r['usage'].get('cost') or 0 for r in u):.2f} USD in all")
        t = "RAq" + {"s0": "Alone", "s1e": "Sql", "qg": "Nl"}[a]
        for s, v in (("", b["point"]), ("Lo", b["ci"][0]), ("Hi", b["ci"][1])):
            mac[t + s] = f"{100 * v:.0f}"
        # secondary: the answers against the held-out studies
        err = np.array([[abs(r[i]["answer"] - gold[i]["heldout"]) if r[i].get("answer") is not None else np.nan for i in ids] for r in recs[a]])
        ok = np.array([k != "expected" for k in kind])
        P(f"    distance of its answers to the held-out studies' value, probabilities only: median {np.nanmedian(err[:, ok]):.4f}, "
          f"mean {np.nanmean(err[:, ok]):.4f} ({int(np.isfinite(err[:, ok]).sum())} answers)")
        mac[t + "HeldErr"] = f"{np.nanmean(err[:, ok]):.3f}"
        if a != "s0":
            import measures_code as mc
            m = [mc.measure(r[i], qs[i]["question"]) for r in recs[a] for i in ids]
            m = [v["m5"] > 0 for v in m if v]
            P(f"    final programs that write a probability rule by hand: {sum(m)} of {len(m)}")
            mac[t + "Hand"] = f"{100 * np.mean(m):.0f}" if m else "--"
    if X:
        g = np.array([gold[i]["gold"] for i in ids]); h = np.array([gold[i]["heldout"] for i in ids]); ok = kind != "expected"
        P(f"  the reference answers against the held-out studies' value, probabilities only: median {np.median(abs(g - h)[ok]):.4f}, mean {abs(g - h)[ok].mean():.4f}")
        mac["RAqGoldHeldErr"] = f"{abs(g - h)[ok].mean():.3f}"
    for a, b, role in (("qg", "s1e", "primary"), ("qg", "s0", "secondary"), ("s1e", "s0", "secondary")):
        if a in X and b in X:
            d = X[a].mean(0) - X[b].mean(0)
            v = boot(d)
            read = "higher" if v["ci"][0] > 0 else "lower" if v["ci"][1] < 0 else "not settled"
            P(f"  {ARMS[a][1]} minus {ARMS[b][1]} ({role}): {ci(v, '{:+.3f}')}: {read}; questions better {int((d > 0).sum())}, worse {int((d < 0).sum())}")
            t = "RAqNlMinus" + {"s1e": "Sql", "s0": "Alone"}[b] if a == "qg" else "RAqSqlMinusAlone"
            for s, z in (("", v["point"]), ("Lo", v["ci"][0]), ("Hi", v["ci"][1])):
                mac[t + s] = f"{100 * z:+.0f}"
    (res / "amend23_analysis.txt").write_text("\n".join(out) + "\n")
    digits = str.maketrans({"4": "", "0": ""})
    (res / "amend23_macros.tex").write_text("% written by amend23.py; do not edit\n" + "".join(
        f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}\n" for k, v in mac.items()))


if __name__ == "__main__":
    main()
