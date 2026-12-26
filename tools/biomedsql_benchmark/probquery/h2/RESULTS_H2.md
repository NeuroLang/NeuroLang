# Results: the hypothesis is not supported, and the test was too easy to decide it

To compare languages, a test needs errors that some checkers miss. Here the checkers missed almost none: the primary statistic is 99.8% for SQL and 100.0% for ProvSQL and NeuroLang. The protocol calls a test uninformative when SQL reaches 90%. Hence the hypothesis is not supported, and the experiment does not show that the languages are equal either.

## Pre-specified analysis

All values are percentages. The gap is the mean of ProvSQL and NeuroLang minus SQL, in points. The table averages Sonnet and Haiku, the two primary checkers.

| | SQL | ProvSQL | NeuroLang | Gap | 95% interval |
|---|---|---|---|---|---|
| Catch rate at 1% to 20% false rejections (primary) | 99.8 | 100.0 | 100.0 | +0.2 | +0.0 to +0.7 |
| Planted errors flagged at 50 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 to +0.0 |
| Right programs flagged at 50 | 6.2 | 0.9 | 0.0 | -5.8 | -13.5 to -0.4 |
| Real errors, catch rate | 98.5 | 87.2 | 99.6 | -5.1 | -11.8 to +1.6 |
| of which wrong answer | 99.1 | 92.0 | 99.7 | -3.3 | -12.1 to +1.8 |
| of which right on the stored tables | 98.0 | 83.6 | 99.6 | -6.4 | -15.0 to +3.9 |

The primary statistic for each checker:

| Checker | SQL | ProvSQL | NeuroLang | Gap | 95% interval |
|---|---|---|---|---|---|
| Sonnet | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 to +0.0 |
| Haiku | 99.6 | 100.0 | 100.0 | +0.4 | +0.0 to +1.4 |
| Opus | 99.8 | 100.0 | 100.0 | +0.2 | +0.0 to +1.2 |

All 18 kinds of planted error were flagged in every language. One of the readings gave no valid answer, a refusal by Opus. The readings cost $27.48 in all, with the discarded first round.

## Post hoc: 5 labels were wrong

To score a checker, the labels must be right. All three checkers flagged 5 programs that we had labelled right, with mean probabilities of error of at least 85: 4 in SQL and 1 in ProvSQL, all on one question template about the MeSH hierarchy. We built 20 new databases, in which a heading can lie under two others and the hierarchy is deeper, and ran every program on them. Of the programs labelled right, exactly these 5 gave wrong values; 3 NeuroLang programs gave no value there within the time limit. Hence the checkers were right on these 5, and our 81 databases had missed the errors.

The fixed analysis without these 5 programs:

| | SQL | ProvSQL | NeuroLang | Gap | 95% interval |
|---|---|---|---|---|---|
| Catch rate at 1% to 20% false rejections (primary) | 99.9 | 100.0 | 100.0 | +0.1 | +0.0 to +0.4 |
| Planted errors flagged at 50 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 to +0.0 |
| Right programs flagged at 50 | 2.8 | 0.0 | 0.0 | -2.8 | -7.0 to +0.0 |
| Real errors, catch rate | 99.7 | 87.5 | 99.6 | -6.1 | -12.2 to +0.3 |
| of which wrong answer | 100.0 | 92.1 | 99.7 | -4.1 | -12.8 to +0.3 |
| of which right on the stored tables | 99.4 | 84.0 | 99.6 | -7.6 | -15.6 to +2.0 |

The conclusion is unchanged. The higher share of right SQL programs flagged came mostly from our labels, and what remains is 6 of 109 programs flagged by Haiku alone. Sonnet and Opus flagged no right program in any language.

## Post hoc: where the checkers failed

Real errors are the only place where checkers missed programs, and mostly in ProvSQL. 8 of these programs fail for one reason: ProvSQL evaluates `NULL | b` to 1 when a part of the event has no rows. The guide did not tell this, and no checker gave any of them more than 13. Without them the catch rate of real errors in ProvSQL rises from 87.5% to 95.8%, against 99.7% for SQL and 99.6% for NeuroLang. The misses therefore point to knowledge of the engine that the text does not give, and the real errors were not matched across languages.

## What this supports

With the question, the tables and a short guide, these agents find nearly all the errors that we planted, in any of the three languages. No advantage of a probabilistic language for checking was found. A harder test, with errors that the checkers miss in SQL, is needed to decide the question.
