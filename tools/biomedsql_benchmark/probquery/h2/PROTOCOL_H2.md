# Can a checking agent tell right programs from wrong ones? A comparison of three languages

## Question

Agents answer probabilistic questions by writing programs, and a second agent can check such a program before its answer is used. A checker helps only if it accepts the right programs and rejects the wrong ones, and the language of the program may decide how well it does so. We compare the same questions and the same errors in SQL, where the program derives the probability by arithmetic, and in ProvSQL and NeuroLang, where it states the event and the engine derives the probability.

**Hypothesis.** At equal false rejections, a checking agent catches more wrong programs in the probabilistic languages than in SQL.

Everything below was fixed before any reading that enters the analysis. The files named here are frozen by their hashes in `FROZEN.json`.

## Programs

| | SQL | ProvSQL | NeuroLang |
|---|---|---|---|
| Right programs | 113 | 113 | 113 |
| of which the agent's own | 67 | 99 | 105 |
| of which the agent's, constants replaced | 30 | 10 | 4 |
| of which written for this experiment | 16 | 4 | 4 |
| Planted errors | 100 | 100 | 100 |
| Real errors, wrong answer | 30 | 19 | 20 |
| Real errors, right on the stored tables | 30 | 25 | 26 |

**Right programs.** They cover 29 question templates and 113 questions. The questions were taken by a rule without judgement, written in `select_right.py`. For each question and language the program is the one that the author agent, Qwen 3.8 27B, wrote for it, if that program is right; otherwise it is the agent's right program for another question of the template with the constants replaced, and otherwise a program written for this experiment. The table gives the three counts. SQL needs the last two more often, since fewer of the agent's SQL programs are right.

**Planted errors.** Two questions of each template also carry one or two wrong programs per language. A planted error changes one clause of what is asked: for example, "in a reliable dataset" is lost, or "A given B" becomes "A and B". The error is the same event in the three languages. 18 kinds of error are used. The edits were written by a Claude model, and code that an edit leaves unused is removed.

**Real errors.** These are wrong programs that the author agent wrote by itself in earlier runs. Up to 30 per language were wrong on the stored tables, and up to 30 were right on the stored tables but are wrong on others. They are drawn at random with a fixed seed, at most one per question in each group. They are not matched across languages.

**Labels.** Every label comes from running the program. We built 81 databases from the stored tables by changing rows, probabilities and the MeSH hierarchy. Some of them keep only few of the uncertain rows, since a program can be right on full tables and fail where nothing matches. We computed the value of each question and of each planted error by enumeration of the possible worlds. A right program equals the value of its question on every database. A planted error equals the value of its changed question on every altered database, and that value differs from the right one on at least one. Databases that contradict the text of a question are left out for it, as are runs that the engine refused or that passed the time limit, and at least 10 databases must remain. All 639 right and planted programs passed. Programs that failed while the set was being built were replaced by the rule above, and their planted errors were written again.

**Versions.** NeuroLang is at commit 7d391a862: upstream master, the change after which `//` always means "given" (pull request 1839), and five other changes that were open at that time (pull requests 1810, 1811, 1812, 1836 and 1837). Programs from earlier runs were written in older forms, so we rewrite them mechanically: `|` becomes `//` in a condition, and the event of a count goes inside it, as in `PROB[COUNT(d; evidence(d)) >= 2]`. Nothing else is changed, and every label comes from a run of the rewritten program. The checker sees text only, so engine speed plays no part.

## Reading

The checker sees the question, the tables, a guide to the language and one program. It does not see the value of the program, its label or its origin, and it cannot run anything. The three guides have the same sections and nearly the same length, 246, 263 and 264 words for SQL, ProvSQL and NeuroLang. Comments are removed from the programs. The checker returns the error it found, the probability from 0 to 100 that the program is wrong, and a verdict.

The two primary checkers are Claude Sonnet 5.6 and Claude Haiku 5.5, with 5 readings of each program. Claude Opus 5.6 gives 3 readings as a third checker. None of them wrote the agent's programs. The score of a program is the mean of its probabilities. A reading without a valid answer is left out and counted, and a program with none scores 50.

## Primary analysis

The statistic is the catch rate, the share of planted errors flagged, averaged over false-rejection rates from 1% to 20%. It is the partial area under the ROC curve, rescaled to lie between 0 and 1. The comparison is

gap = mean(NeuroLang, ProvSQL) − SQL,

computed for each primary checker and averaged over the two. Its 95% interval comes from 10,000 bootstrap samples of the question templates, which keeps the programs of a template together.

**The hypothesis is supported if the lower end of the interval is above 0.** This is the only confirmatory test.

## What counts as failure

- **F1.** The interval includes 0. The hypothesis is not supported, and the paper says so. A gap whose interval is wholly below 0 is reported as evidence for the opposite.
- **F2.** The area under the curve is 0.6 or less in either probabilistic language. The checkers then do not check, and no claim is made from a gap.
- **F3.** The gap is negative for two of the three checkers. No general claim is made.
- **F4.** With the fixed rule "flag at 50 or more", the probabilistic languages lose at least 10 points more right programs than SQL. The loss is reported next to any gain.
- **No room.** The SQL statistic is 90% or more. The test is then uninformative, and it is reported as such.

## Other analyses

These are fixed in advance and exploratory: the catch rate at 10% false rejections; the area under the curve; the share of wrong and of right programs flagged at 50; each probabilistic language against SQL; each checker by itself; each kind of error; the real errors, together and in their two groups; and the questions whose three right programs all come from the agent. The analysis code, `analyse.py`, was written and tested on invented scores.

## Power

We simulated the design with these programs, two checkers and five readings. The simulation assumes the size of the variation between templates, languages and programs, since no reading was available to estimate it.

| SQL | Probabilistic languages | Power |
|---|---|---|
| 60% | 60% | 3% |
| 60% | 70% | 30% |
| 60% | 75% | 61% |
| 60% | 80% | 86% |
| 80% | 90% | 56% |

A gap of 20 points is detected in 86% of the simulated experiments. Smaller gaps can be missed. Hence an interval that includes 0 does not show that the languages are equal, and its ends are reported.

## What was known before

One round of Haiku readings was made on a first version of this protocol, and it is discarded. It covered the same programs, with 51 of the 213 right and planted NeuroLang programs in the older syntax. We used it only to check that the answers were valid, which all 789 were, and we computed no comparison of languages from it. NeuroLang then changed its syntax, and we rewrote the programs and the guide. The new syntax removes an ambiguity, so it can help the checkers, but it was adopted before any result was computed.

Three earlier results informed the design. First, the hypothesis was written in an earlier plan with other counts, which was not run. Second, while building the labels we found that many of the agent's right answers come from programs that are right on the stored tables only: 313 of 441 for SQL, 47 of 264 for ProvSQL and 41 of 505 for NeuroLang. This is a post hoc finding, and it gave the second group of real errors. Third, we had seen 99 wrong NeuroLang programs on brain-region questions in another experiment. They are not used here, because those questions read other tables and have no ProvSQL counterpart.

After a first power simulation, and before any reading, we changed the primary statistic from the catch rate at 10% false rejections to its average up to 20%, and added 55 questions with right programs only.

## Limits

The planted errors come from a Claude model, and so do the checkers. The third checker may even be the same model, which is one reason why it is not a primary checker. The real errors, written by Qwen, are the check on this, but they are not matched. The templates are few, and the results hold for these tables and these checkers. The SQL programs are longer than the others, 65, 51 and 17 words at the median for SQL, ProvSQL and NeuroLang. We treat length as part of what a language does and do not correct for it. The experiment measures checking by agents, and says nothing about readers who are scientists.

## Cost and stopping

| Checker | Readings | Expected | If every answer is long |
|---|---|---|---|
| Claude Sonnet 5.6 | 3945 | $27.58 | $67.03 |
| Claude Haiku 5.5 | 3945 | $1.37 | $3.35 |
| Claude Opus 5.6 | 2367 | $33.09 | $80.43 |
| Total | 10257 | $62.04 | $150.81 |

The discarded round cost $0.20, which counts toward the limit below. Input tokens were counted on the real prompts. The expected cost assumes 1000 output tokens for a reading, and the last column 3000. Prices are those of the Batch API, read on 25 December 2026. Haiku and Sonnet run first, so that the primary analysis is complete before Opus reads anything. The run stops before a round of readings that could take the total above **$120**. No other paid call is made.

## Dates

| Step | Date |
|---|---|
| Protocol, programs and code frozen | on approval |
| All readings | within 2 days |
| Results, whatever they are | the day after |
