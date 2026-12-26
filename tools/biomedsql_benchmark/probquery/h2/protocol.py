"""PROTOCOL_H2.md, with every number read from the files that the scripts wrote (items, build, power, cost, config).

    python h2/protocol.py
"""
import collections
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda f: json.load(open(H / f))

TEXT = """\
# Can a checking agent tell right programs from wrong ones? A comparison of three languages

## Question

Agents answer probabilistic questions by writing programs, and a second agent can check such a program before its \
answer is used. A checker helps only if it accepts the right programs and rejects the wrong ones, and the language of \
the program may decide how well it does so. We compare the same questions and the same errors in SQL, where the \
program derives the probability by arithmetic, and in ProvSQL and NeuroLang, where it states the event and the engine \
derives the probability.

**Hypothesis.** At equal false rejections, a checking agent catches more wrong programs in the probabilistic \
languages than in SQL.

Everything below was fixed before any reading that enters the analysis. The files named here are frozen by their hashes in \
`FROZEN.json`.

## Programs

| | SQL | ProvSQL | NeuroLang |
|---|---|---|---|
{table}

**Right programs.** They cover {templates} question templates and {questions} questions. The questions were taken by \
a rule without judgement, written in `select_right.py`. For each question and language the program is the one that \
the author agent, Qwen 3.8 27B, wrote for it, if that program is right; otherwise it is the agent's right program for \
another question of the template with the constants replaced, and otherwise a program written for this experiment. \
The table gives the three counts. SQL needs the last two more often, since fewer of the agent's SQL programs are right.

**Planted errors.** Two questions of each template also carry one or two wrong programs per language. A planted \
error changes one clause of what is asked: for example, "in a reliable dataset" is lost, or "A given B" becomes \
"A and B". The error is the same event in the three languages. {errors} kinds of error are used. The edits were \
written by a Claude model, and code that an edit leaves unused is removed.

**Real errors.** These are wrong programs that the author agent wrote by itself in earlier runs. Up to 30 per \
language were wrong on the stored tables, and up to 30 were right on the stored tables but are wrong on others. They \
are drawn at random with a fixed seed, at most one per question in each group. They are not matched across languages.

**Labels.** Every label comes from running the program. We built {dbs} databases from the stored tables by changing \
rows, probabilities and the MeSH hierarchy. Some of them keep only few of the uncertain rows, since a program can be \
right on full tables and fail where nothing matches. We computed the value of each question and of each planted error by \
enumeration of the possible worlds. A right program equals the value of its question on every database. A planted \
error equals the value of its changed question on every altered database, and that value differs from the right one \
on at least one. Databases that contradict the text of a question are left out for it, as are runs that the engine \
refused or that passed the time limit, and at least 10 databases must remain. {dropped}

**Versions.** NeuroLang is at commit {commit}: upstream master, the change after which `//` always means "given" \
(pull request 1839), and five other changes that were open at that time (pull requests 1810, 1811, 1812, 1836 and 1837). Programs from earlier runs were written \
in older forms, so we rewrite them mechanically: `|` becomes `//` in a condition, and the event of a count goes inside \
it, as in `PROB[COUNT(d; evidence(d)) >= 2]`. Nothing else is changed, and every label comes from a run of the \
rewritten program. The checker sees text only, so \
engine speed plays no part.

## Reading

The checker sees the question, the tables, a guide to the language and one program. It does not see the value of the \
program, its label or its origin, and it cannot run anything. The three guides have the same sections and nearly the \
same length, {guides} words for SQL, ProvSQL and NeuroLang. Comments are removed from the programs. The checker \
returns the error it found, the probability from 0 to 100 that the program is wrong, and a verdict.

The two primary checkers are Claude Sonnet 5.6 and Claude Haiku 5.5, with {reads_s} readings of each program. Claude \
Opus 5.6 gives {reads_o} readings as a third checker. None of them wrote the agent's programs. The score of a program \
is the mean of its probabilities. A reading without a valid answer is left out and counted, and a program with none \
scores 50.

## Primary analysis

The statistic is the catch rate, the share of planted errors flagged, averaged over false-rejection rates from 1% to \
20%. It is the partial area under the ROC curve, rescaled to lie between 0 and 1. The comparison is

gap = mean(NeuroLang, ProvSQL) − SQL,

computed for each primary checker and averaged over the two. Its 95% interval comes from {draws} bootstrap samples of \
the question templates, which keeps the programs of a template together.

**The hypothesis is supported if the lower end of the interval is above 0.** This is the only confirmatory test.

## What counts as failure

- **F1.** The interval includes 0. The hypothesis is not supported, and the paper says so. A gap whose interval is \
wholly below 0 is reported as evidence for the opposite.
- **F2.** The area under the curve is {auc} or less in either probabilistic language. The checkers then do not check, \
and no claim is made from a gap.
- **F3.** The gap is negative for two of the three checkers. No general claim is made.
- **F4.** With the fixed rule "flag at 50 or more", the probabilistic languages lose at least {cost} points more right \
programs than SQL. The loss is reported next to any gain.
- **No room.** The SQL statistic is {ceiling}% or more. The test is then uninformative, and it is reported as such.

## Other analyses

These are fixed in advance and exploratory: the catch rate at 10% false rejections; the area under the curve; the \
share of wrong and of right programs flagged at 50; each probabilistic language against SQL; each checker by itself; \
each kind of error; the real errors, together and in their two groups; and the questions whose three right programs \
all come from the agent. The analysis code, `analyse.py`, was written and tested on invented scores.

## Power

We simulated the design with these programs, two checkers and five readings. The simulation assumes the size of the \
variation between templates, languages and programs, since no reading was available to estimate it.

| SQL | Probabilistic languages | Power |
|---|---|---|
{power}

{powertext}

## What was known before

One round of Haiku readings was made on a first version of this protocol, and it is discarded. It covered the same \
programs, with {rewritten} of the {nl} right and planted NeuroLang programs in the older syntax. We used it only to check \
that the answers were valid, which all {first} were, and we computed no comparison of languages from it. NeuroLang then \
changed its syntax, and we rewrote the programs and the guide. The new syntax removes an ambiguity, so it can help the \
checkers, but it was adopted before any result was computed.

Three earlier results informed the design. First, the hypothesis \
was written in an earlier plan with other counts, which was not run. Second, while building \
the labels we found that many of the agent's right answers come from programs that are right on the stored tables \
only: {luck}. This is a post hoc finding, and it gave the second group of real errors. Third, we had seen {region} \
wrong NeuroLang programs on brain-region questions in another experiment. They are not used here, because those \
questions read other tables and have no ProvSQL counterpart.

After a first power simulation, and before any reading, we changed the primary statistic from the catch rate at 10% \
false rejections to its average up to 20%, and added {extra} questions with right programs only.

## Limits

The planted errors come from a Claude model, and so do the checkers. The third checker may even be the same model, \
which is one reason why it is not a primary checker. The real errors, written by Qwen, are the check on this, but they \
are not matched. The templates are few, and the results hold for these tables and these checkers. \
The SQL programs are longer than the others, {words} words at the median for SQL, ProvSQL and NeuroLang. We treat \
length as part of what a language does and do not correct for it. The experiment measures checking by agents, and says \
nothing about readers who are scientists.

## Cost and stopping

| Checker | Readings | Expected | If every answer is long |
|---|---|---|---|
{costs}

The discarded round cost ${first_cost:.2f}, which counts toward the limit below. Input tokens were counted on the real prompts. The expected cost assumes {out_e} output tokens for a reading, and the \
last column {out_h}. Prices are those of the Batch API, read on 25 December 2026. Haiku and Sonnet run \
first, so that the primary analysis is complete before Opus reads anything. The run stops before a round of readings \
that could take the total above **${cap}**. No other paid call is made.

## Dates

| Step | Date |
|---|---|
| Protocol, programs and code frozen | on approval |
| All readings | within 2 days |
| Results, whatever they are | the day after |
"""


def main():
    items, build, power, cost, config, luck = map(read, (
        "items.json", "build.json", "power.json", "cost.json", "config.json", "right_by_luck.json"))
    langs = ("sql", "provsql", "neurolang")
    n = lambda **k: [sum(all(i[a] == b for a, b in k.items()) and i["lang"] == l for i in items) for l in langs]
    row = lambda name, v: f"| {name} | " + " | ".join(map(str, v)) + " |"
    main_items = [i for i in items if i["kind"] != "real"]
    planted = {i["question"] for i in items if i["kind"] == "planted"}
    right = {i["question"] for i in items if i["kind"] == "right"}
    table = "\n".join([
        row("Right programs", n(kind="right")),
        row("of which the agent's own", n(kind="right", origin="own")),
        row("of which the agent's, constants replaced", n(kind="right", origin="transplanted")),
        row("of which written for this experiment", n(kind="right", origin="repaired")),
        row("Planted errors", n(kind="planted")),
        row("Real errors, wrong answer", n(kind="real", error="real: wrong answer")),
        row("Real errors, right on the stored tables", n(kind="real", error="real: right by luck"))])
    lost = build["not confirmed"]
    dropped = (f"Of the {build['candidates']} programs written, {len(lost)} failed this test, and they were dropped with "
               "their counterparts in the other languages.") if lost else (
        f"All {build['candidates']} right and planted programs passed. Programs that failed while the set was being built "
        "were replaced by the rule above, and their planted errors were written again.")
    from checkers import dollars
    from edits import PLANTED, apply
    from prompts import GUIDE

    first = [json.loads(l) for f in sorted((H / "readings_first_syntax").glob("*.jsonl")) for l in open(f)]
    nl = [i for i in main_items if i["lang"] == "neurolang"]
    base = {b["question"]: b["text"] for b in read("bases.json") if b["lang"] == "neurolang"}
    before = {i["item"]: apply(base[i["question"]], PLANTED[i["question"], "neurolang"][i["error"]]) if i["error"]
              else base[i["question"]] for i in nl}

    share = []
    for l, name in zip(langs, ("SQL", "ProvSQL", "NeuroLang")):
        c = collections.Counter()
        for k, v in luck.items():
            if k.startswith("qwen") and k.endswith(f" {l} right"):
                c.update(v)
        share.append(f"{c['unfaithful']} of {c['unfaithful'] + c['faithful']} for {name}")
    med = lambda l: sorted(len(i["text"].split()) for i in main_items if i["lang"] == l)[
        sum(i["lang"] == l for i in main_items) // 2]
    three = lambda f: "{}, {} and {}".format(*map(f, langs))
    names = {"claude-sonnet-5-6": "Claude Sonnet 5.6", "claude-haiku-5-5": "Claude Haiku 5.5", "claude-opus-5-6": "Claude Opus 5.6"}
    money = lambda m: f"${m['expected $']:.2f} | ${m['at the output limit $']:.2f} |"
    costs = "\n".join([f"| {names[k]} | {m['readings']} | {money(m)}" for k, m in cost["models"].items()]
                      + [f"| Total | {sum(m['readings'] for m in cost['models'].values())} | {money(cost)}"])
    pct = lambda x: f"{100 * x:.0f}%"
    s = power["scenarios"]
    detect = [x for x in s if x["power"] >= .8]
    powertext = (f"A gap of {round(100 * (detect[0]['probabilistic'] - detect[0]['sql']))} points is detected in "
                 f"{pct(detect[0]['power'])} of the simulated experiments. " if detect else "") + (
        "Smaller gaps can be missed. Hence an interval that includes 0 does not show that the languages are equal, and "
        "its ends are reported.")
    text = TEXT.format(
        table=table, templates=len({i["template"] for i in main_items}), questions=len(right),
        errors=len({i["error"] for i in items if i["kind"] == "planted"}), dbs=build["databases"], dropped=dropped,
        guides=three(lambda l: len(GUIDE[l].split())), reads_s=config["readings"]["claude-sonnet-5-6"],
        reads_o=config["readings"]["claude-opus-5-6"], draws=f"{config['draws']:,}", auc=config["fail"]["auc"],
        cost=round(100 * config["fail"]["cost"]), ceiling=round(100 * config["fail"]["ceiling"]),
        power="\n".join(f"| {pct(x['sql'])} | {pct(x['probabilistic'])} | {pct(x['power'])} |" for x in s),
        powertext=powertext, luck=", ".join(share[:2]) + " and " + share[2], region=99, extra=len(right - planted),
        words=three(med), costs=costs, out_e=config["output_tokens"]["expected"], out_h=config["output_tokens"]["high"],
        cap=config["cap_dollars"], commit=config["neurolang"], first=len(first),
        first_cost=sum(dollars(r["model"], r["usage"]["input_tokens"], r["usage"]["output_tokens"]) for r in first),
        rewritten=sum(i["text"] != before[i["item"]] for i in nl), nl=len(nl))
    (H / "PROTOCOL_H2.md").write_text(text)
    frozen = ("PROTOCOL_H2.md items.json prompts.py config.json stats.py analyse.py checkers.py edits.py mutants.py "
              "build.py given.py select_right.py bases.json").split()
    json.dump({"time": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip(),
               "neurolang": config["neurolang"],
               "sha256": {f: hashlib.sha256((H / f).read_bytes()).hexdigest() for f in frozen}},
              open(H / "FROZEN.json", "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
