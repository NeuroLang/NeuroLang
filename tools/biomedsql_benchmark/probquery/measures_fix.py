"""The IRI fix of measures_code.py and its hand check (no model call).

Amendment 16's MeSH programs name classes by IRI (``<http://.../Neoplasms,%20
Connective%20and%20Soft%20Tissue>``). measures_code.py read the ``/`` of an IRI
as a division and the ``20`` of ``%20`` as a number, so a declarative Datalog
program with a MeSH IRI counted as "a probability rule applied by hand" (M5 >
0). The fix masks every ``<scheme:...>`` before the Datalog measures.

    uv run --no-sync --with networkx --with duckdb --with radon --with numpy python measures_fix.py --draw
    uv run --no-sync --with networkx --with duckdb --with radon --with numpy python measures_fix.py

``--draw`` prints the programs of the hand-check sample (seed 2026121611) with
no measure, to be labelled by reading them against the M5 definition of
measures_code.py. The default run reads only result files and writes
``results/measures_fix_analysis.txt`` and ``results/measures_fix_macros.tex``:
M5 > 0 before and after the fix on every cell of Amendment 16 and on every
other result folder with an IRI, the records that change, and the agreement of
the old and the fixed classifier with the hand labels.
"""

import json
import random
import re
import sys
from pathlib import Path

import amend16
import measures_code as mc

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SEED = 2026121611
NEW_IRI = mc.IRI
OLD_IRI = re.compile(r"(?!)")            # matches nothing: the old classifier
QUESTIONS = {**{q["id"]: q["question"] for q in mc.json.load(open(mc.qfile("questions")))},
             **{k: v["question"] for k, v in amend16.QUESTIONS.items()}}


def measures(code, lang, question, iri):
    """The measures of one program with the IRI mask *iri* (old: none)."""
    mc.IRI = iri
    try:
        fn = mc.datalog_measures if lang == "datalog" else mc.sql_measures
        return fn(code, question)
    finally:
        mc.IRI = NEW_IRI


def records(folders):
    """(folder, record) of every answered S1/S2/S3 record of the folders."""
    out = []
    for folder in folders:
        for path in sorted((RES / folder).rglob("*.jsonl")):
            if "dev" in path.parts:
                continue
            for line in open(path):
                r = json.loads(line)
                if r.get("arm") in ("S1", "S2", "S3") or path.stem in ("S1", "S2", "S3"):
                    arm = r.get("arm") or path.stem
                    if r.get("final_query") and (r.get("answer") is not None
                                                 or r.get("value") is not None):
                        out.append((folder, path.stem, r))
    return out


def a16(prefix, conds="EC"):
    return [f"{amend16.T}{prefix}-{c}{s}" for c in conds for s in ("", "-rerun")
            if (RES / f"{amend16.T}{prefix}-{c}{s}").exists()]


def pools():
    iri = [x for x in records(sorted(p.name for p in RES.iterdir() if p.is_dir()))
           if x[1] == "S2" and "<http" in x[2]["final_query"]]
    dl_plain = [x for x in records(a16("q0", "C") + a16("qg", "C"))
                if "<http" not in x[2]["final_query"]]
    return {"datalog with IRI": ("datalog", iri),
            "datalog without IRI (MeSH control)": ("datalog", dl_plain),
            "SQL, S1E (MeSH)": ("sql", records(a16("s1e"))),
            "SQL, ProvSQL S3 (MeSH)": ("sql", records(a16("s3")))}


SIZES = {"datalog with IRI": 20, "datalog without IRI (MeSH control)": 10,
         "SQL, S1E (MeSH)": 15, "SQL, ProvSQL S3 (MeSH)": 15}


def draw():
    out = {}
    for name, (lang, pool) in pools().items():
        pool = sorted(pool, key=lambda x: (x[0], x[1], x[2]["id"]))
        random.Random(SEED).shuffle(pool)
        out[name] = (lang, pool[:SIZES[name]])
    return out


# (M5 > 0) by hand, in the order of the draw, read against the M5 definition of
# measures_code.py before any count of the sample was looked at
HAND = {
    "datalog with IRI": [0] * 20,
    "datalog without IRI (MeSH control)": [0] * 10,
    "SQL, S1E (MeSH)": [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    "SQL, ProvSQL S3 (MeSH)": [0] * 15,
}


def exact_upper(k, n, alpha=0.05):
    """Upper end of the one-sided 95% Clopper-Pearson interval of k of n."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def main():
    out, mac = [], {}
    P = out.append
    P("M5 fix: IRIs are names, not arithmetic (measures_code.py), no model call")
    P("\n1. Hand check: M5 > 0 by reading the program, against the old and the "
      "fixed classifier")
    tot = {"old": [0, 0], "new": [0, 0]}
    for name, (lang, sample) in draw().items():
        hand = HAND[name]
        assert len(hand) == len(sample), name
        row = {}
        for tag, iri in (("old", OLD_IRI), ("new", NEW_IRI)):
            auto = [int(measures(r["final_query"], lang, QUESTIONS.get(r["id"], ""),
                                 iri)["m5"] > 0) for _, _, r in sample]
            fp = sum(a > h for a, h in zip(auto, hand))
            fn = sum(a < h for a, h in zip(auto, hand))
            row[tag] = (fp, fn)
            tot[tag][0] += fp + fn
            tot[tag][1] += len(hand)
        P(f"  {name}: n={len(hand)}, hand M5>0 {sum(hand)}; old: "
          f"{row['old'][0]} false positive, {row['old'][1]} false negative; "
          f"fixed: {row['new'][0]} false positive, {row['new'][1]} false negative")
    for tag in ("old", "new"):
        k, n = tot[tag]
        P(f"  all {n} programs, {tag}: {k} wrong ({100 * k / n:.0f}%), one-sided "
          f"95% upper bound {100 * exact_upper(k, n):.0f}%")
        mac[f"HandWrong{tag.capitalize()}"] = str(k)
    mac["HandN"] = str(tot["new"][1])
    mac["HandUpperNew"] = f"{100 * exact_upper(*tot['new']):.0f}"
    P("\n2. M5 > 0 and IS > 0 on every cell of Amendment 16 (the answers given), "
      "old and fixed")
    for c in amend16.CONDS:
        for a in amend16.ARMS:
            lang = "datalog" if a in ("Q0", "QG") else "sql"
            recs = [r for r in amend16.load(a, c, False).values()
                    if r["value"] is not None and r.get("final_query")]
            vals = {}
            for tag, iri in (("old", OLD_IRI), ("new", NEW_IRI)):
                ms = [measures(r["final_query"], lang,
                               amend16.QUESTIONS[r["id"]]["question"], iri)
                      for r in recs]
                vals[tag] = (sum(m["m5"] > 0 for m in ms) / len(ms),
                             sum(m["is"] > 0 for m in ms) / len(ms))
            P(f"  {a} {c} (n={len(recs)}): M5>0 {100 * vals['old'][0]:.0f}% -> "
              f"{100 * vals['new'][0]:.0f}%, IS>0 {100 * vals['old'][1]:.0f}% -> "
              f"{100 * vals['new'][1]:.0f}%")
            mac[f"MFiveOld{amend16.NAME[a]}{c}"] = f"{100 * vals['old'][0]:.0f}"
            mac[f"MFiveNew{amend16.NAME[a]}{c}"] = f"{100 * vals['new'][0]:.0f}"
            mac[f"ISNew{amend16.NAME[a]}{c}"] = f"{100 * vals['new'][1]:.0f}"
    P("\n3. Every result folder with a Datalog program holding an IRI: records "
      "whose M5 > 0 changes, M5 > 0 old -> fixed")
    folders = sorted(p.name for p in RES.iterdir() if p.is_dir())
    changed = unchanged_noiri = 0
    for folder in folders:
        recs = [r for f_, s_, r in records([folder]) if s_ == "S2"]
        if not any("<http" in r["final_query"] for r in recs):
            continue
        old = [measures(r["final_query"], "datalog", "", OLD_IRI)["m5"] > 0 for r in recs]
        new = [measures(r["final_query"], "datalog", "", NEW_IRI)["m5"] > 0 for r in recs]
        n_chg = sum(o != n for o, n in zip(old, new))
        changed += n_chg
        P(f"  {folder} (n={len(recs)}): {100 * sum(old) / len(recs):.0f}% -> "
          f"{100 * sum(new) / len(recs):.0f}%, {n_chg} records change")
    P("\n4. Records outside those folders and records without an IRI")
    for folder in folders:
        for f_, s_, r in records([folder]):
            if s_ != "S2" or "<http" in r["final_query"]:
                continue
            o = measures(r["final_query"], "datalog", "", OLD_IRI)
            n = measures(r["final_query"], "datalog", "", NEW_IRI)
            unchanged_noiri += 1
            assert o == n, (folder, r["id"])
    P(f"  {unchanged_noiri} Datalog answers without an IRI: measures identical "
      "before and after the fix (asserted); SQL and Python measures are not "
      "touched, so the original-question rows of Table 2 do not move.")
    (RES / "measures_fix_analysis.txt").write_text("\n".join(out) + "\n")
    lines = ["% generated by measures_fix.py; do not edit"]
    for k, v in sorted(mac.items()):
        lines.append(f"\\newcommand{{\\mf{k}}}{{{v}}}")
    (RES / "measures_fix_macros.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if "--draw" in sys.argv:
        for name, (lang, sample) in draw().items():
            for k, (folder, stem, r) in enumerate(sample):
                print(f"### {name} #{k} {folder} {r['id']}")
                print(f"Q: {QUESTIONS.get(r['id'], '?')}")
                print(r["final_query"])
                print()
    else:
        main()
