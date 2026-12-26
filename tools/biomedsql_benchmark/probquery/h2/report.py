"""The results in words and tables, from results.json, results_posthoc.json and readings/.

    python h2/report.py         # RESULTS_H2.md, and h2_macros.tex for the paper
"""
import json
from pathlib import Path

from checkers import spent

H = Path(__file__).resolve().parent
LANGS = ("sql", "provsql", "neurolang")
r, p = (json.load(open(H / f"{n}.json")) for n in ("results", "results_posthoc"))
fixed, real = p["without the wrong labels"], p["without the wrong labels and NULL | b"]
wrong, null, flags = (p[k] for k in ("labelled right, but wrong", "real errors from NULL | b",
                                     "right programs flagged at 50, of"))
names = {"claude-sonnet-5-6": "Sonnet", "claude-haiku-5-5": "Haiku", "claude-opus-5-6": "Opus"}
pct = lambda x: f"{100 * x:.1f}"
row = lambda name, a: f"| {name} | " + " | ".join(pct(a[l]) for l in LANGS) + (
    f" | {100 * a['gap']:+.1f} | {100 * a['low']:+.1f} to {100 * a['high']:+.1f} |")
HEAD = "| | SQL | ProvSQL | NeuroLang | Gap | 95% interval |\n|---|---|---|---|---|---|"
ROWS = {"Catch rate at 1% to 20% false rejections (primary)": "primary",
        "Planted errors flagged at 50": "flagged at 50, wrong programs",
        "Right programs flagged at 50": "flagged at 50, right programs",
        "Real errors, catch rate": "real errors",
        "of which wrong answer": "real errors, wrong answer",
        "of which right on the stored tables": "real errors, right by luck"}
table = lambda out: "\n".join([HEAD] + [row(k, out[v]) for k, v in ROWS.items()])
per = "\n".join(["| Checker | SQL | ProvSQL | NeuroLang | Gap | 95% interval |\n|---|---|---|---|---|---|"]
                + [row(names[m], c) for m, c in r["checkers"].items()])
kinds = sum(all(v[l] == 1 for l in LANGS) for v in r["errors"].values())
low = min(min(v.values()) for v in wrong.values())
high = max(max(v.values()) for v in null.values())
sql_wrong = sum("|sql|" in k for k in wrong)
haiku = flags["claude-haiku-5-5"]
others = sum(flags[m][l][0] for m in names for l in LANGS) - haiku["sql"][0]
assert r["decision"]["ceiling"] and not r["decision"]["supported"] and others == 0 and kinds == len(r["errors"])

(H / "RESULTS_H2.md").write_text(f"""# Results: the hypothesis is not supported, and the test was too easy to decide it

To compare languages, a test needs errors that some checkers miss. Here the checkers missed almost none: the primary statistic is {pct(r['primary']['sql'])}% for SQL and {pct(r['primary']['neurolang'])}% for ProvSQL and NeuroLang. The protocol calls a test uninformative when SQL reaches 90%. Hence the hypothesis is not supported, and the experiment does not show that the languages are equal either.

## Pre-specified analysis

All values are percentages. The gap is the mean of ProvSQL and NeuroLang minus SQL, in points. The table averages Sonnet and Haiku, the two primary checkers.

{table(r)}

The primary statistic for each checker:

{per}

All {kinds} kinds of planted error were flagged in every language. One of the readings gave no valid answer, a refusal by Opus. The readings cost ${spent():.2f} in all, with the discarded first round.

## Post hoc: {len(wrong)} labels were wrong

To score a checker, the labels must be right. All three checkers flagged {len(wrong)} programs that we had labelled right, with mean probabilities of error of at least {low:.0f}: {sql_wrong} in SQL and {len(wrong) - sql_wrong} in ProvSQL, all on one question template about the MeSH hierarchy. We built 20 new databases, in which a heading can lie under two others and the hierarchy is deeper, and ran every program on them. Of the programs labelled right, exactly these {len(wrong)} gave wrong values; {len(p["no value on the new databases"])} NeuroLang programs gave no value there within the time limit. Hence the checkers were right on these {len(wrong)}, and our 81 databases had missed the errors.

The fixed analysis without these {len(wrong)} programs:

{table(fixed)}

The conclusion is unchanged. The higher share of right SQL programs flagged came mostly from our labels, and what remains is {haiku['sql'][0]} of {haiku['sql'][1]} programs flagged by Haiku alone. Sonnet and Opus flagged no right program in any language.

## Post hoc: where the checkers failed

Real errors are the only place where checkers missed programs, and mostly in ProvSQL. {len(null)} of these programs fail for one reason: ProvSQL evaluates `NULL | b` to 1 when a part of the event has no rows. The guide did not tell this, and no checker gave any of them more than {high:.0f}. Without them the catch rate of real errors in ProvSQL rises from {pct(fixed['real errors']['provsql'])}% to {pct(real['real errors']['provsql'])}%, against {pct(real['real errors']['sql'])}% for SQL and {pct(real['real errors']['neurolang'])}% for NeuroLang. The misses therefore point to knowledge of the engine that the text does not give, and the real errors were not matched across languages.

## What this supports

With the question, the tables and a short guide, these agents find nearly all the errors that we planted, in any of the three languages. No advantage of a probabilistic language for checking was found. A harder test, with errors that the checkers miss in SQL, is needed to decide the question.
""")
mac = {"hTwoSql": pct(r["primary"]["sql"]), "hTwoProvsql": pct(r["primary"]["provsql"]),
       "hTwoNeurolang": pct(r["primary"]["neurolang"]), "hTwoGap": f"{100 * r['primary']['gap']:.1f}",
       "hTwoLow": f"{100 * r['primary']['low']:.1f}", "hTwoHigh": f"{100 * r['primary']['high']:.1f}",
       "hTwoWrongLabels": len(wrong), "hTwoRealSql": pct(r["real errors"]["sql"]),
       "hTwoRealProvsql": pct(r["real errors"]["provsql"]), "hTwoRealNeurolang": pct(r["real errors"]["neurolang"])}
luck = json.load(open(H / "right_by_luck_posthoc.json"))["counts"]
for l, name in zip(LANGS, ("Sql", "Provsql", "Neurolang")):
    mac |= {f"luckWrong{name}": luck[f"qwen {l}"]["wrong programs, 101 databases"], f"luckRight{name}": luck[f"qwen {l}"]["right answers"]}
(H / "h2_macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
