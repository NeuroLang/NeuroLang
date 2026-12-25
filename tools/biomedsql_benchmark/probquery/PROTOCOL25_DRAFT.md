# DRAFT, not approved and not timestamped. Amendment 25: does guidance on the chosen element let the agent state the event?

No model has seen these questions. No run starts before the user approves this text and it is committed with its time.

## Question

To give the probability of an event in a study, a program must say which study is meant and what is known of it.
However, with qwen-3.8-27b, NeuroLang was right on 0.411 of the questions of Amendment 23 and SQL with hand-written rules on
0.750. In 56 of the 113 failures no study was chosen, and in 43 the program gave the probability of both facts instead of the
conditional one. The language accepted these programs without a message, and its reference named neither point. Hence
this amendment asks whether two general rules and two warnings correct this on new questions, and whether NeuroLang then
answers as often as SQL. The figures are in `results/amend23_analysis.txt` and `results/amend23_posthoc.txt`.

## What changes in NeuroLang

- **Guidance**, NeuroLang pull request 1811, in the assistant's own syntax reference. First, a variable without the
  probabilistic choice means "some s", over all of them at once, so a question on a random s needs the choice. Second, what the
  question takes as given goes after `//` together with the choice; a count or an expected number repeats the choice after
  the last `//` under another variable.
- **Warnings**, NeuroLang pull request 1812. The engine warns of a condition with no probabilistic atom, which
  changes no probability, and of a variable that `EXPECT` sums and that its condition has too. The agent reads them with the
  result of its query. No answer changes.

The new engine is commit 05f4a6d09 with these two changes only, so it differs from the old arm by nothing else. The effects
of the guidance and of the warnings are not separated.

## What keeps the test fair

The rules were written after we read the 64 questions of Amendment 23 and their wrong programs. Four measures follow.

1. The rules hold for any probabilistic choice. They contain no relation, no term of neuroscience and no question type of the
   benchmark.
2. All questions are new: concepts that Amendment 23 never used, new wordings, and networks as well as areas.
3. Four question types are new, and no rule gives their program: one area or the other, three areas together, an area
   given two others, and studies on two concepts at once. They are also read apart.
4. SQL receives the same advice, in arm S1E+. No arm changes after the development questions, unless this text is amended
   first.

The tables and eight of the types remain those of Amendment 23. This limit is stated with the result.

## Questions

`questions_n4.json` has 12 types, each with 8 scored and 2 development questions, that is, 96 and 24. They were drawn with seed
25 by `n4/make_n4.py`, on 46 concepts with at least 60 training studies each. Every reference answer is a closed
form that equals the answer of a reference NeuroLang program on the full tables, in `results/amend25_gold_checks.txt`. Both equal
the enumeration of the possible worlds on small tables, in `n4/check_engine_n4.py`. Tables, tolerance, limit of 25 replies and
time limits are those of Amendment 23.

## Arms

| Arm | What the agent writes | Guidance |
|---|---|---|
| S1E | SQL, with the probability rules written in the query | as in Amendment 23 |
| S1E+ | the same | and the paragraph below |
| QG | NeuroLang, commit 05f4a6d09 | as in Amendment 24 |
| QG+ | NeuroLang, the same commit with the two changes | the two rules and the two warnings |

All arms already read that a question about "a study" is about the one chosen study. S1E+ adds:

> A question about "an s" or "a random s" is about the one s that the random choice picks, not about some s among all of them.
> What the question takes as given of that s ("an s with c", "among the s with c") restricts the choice: the answer is
> the probability that the chosen s has what is given and satisfies the event, divided by the probability that it has what is
> given. The probability of both is not divided. An expected number is divided in the same way.

ProvSQL is left out. To enter, its query had to keep the random choice and the condition, and return the reference
answer. On the 80 questions of Amendment 23 its current master did not, as `results/amend25_provsql.txt` shows. Dividing two
expected counts by hand gives all 80, but the agent would then write the very rule under test. No claim about ProvSQL follows.

## Runs

1. The 24 development questions, each arm once, qwen-3.8-27b.
2. The 96 scored questions, each arm three times, qwen-3.8-27b.
3. Sonnet 5.5, one run of QG+ and then one of S1E+, only if step 2 does not place QG+ below S1E+.

If step 2 places QG+ below S1E+, nothing else runs, and each failure is examined for a fault of the engine, of the language or
of the agent, as in Amendment 24.

## Readings

An answer a is right if |a - g| <= min(max(0.05 g, 0.0001), 0.01), where g is the reference answer; a missing answer is wrong.
Intervals are at 95 %, from 10,000 draws of questions within types, with the three runs of a question kept together.

- **Primary 1**, share right, QG+ minus QG. An interval wholly above 0 shows that the changes help.
- **Primary 2**, share right, QG+ minus S1E+. An interval wholly above 0 reads higher, wholly below 0 lower, and with its
  lower end above -0.05 as accurate. Anything else is not settled.
- **Secondary**: the same two differences on the eight known and on the four new types; the share of questions answered with a
  wrong number; S1E+ minus S1E; final programs with a hand-written probability rule; warnings shown, and programs
  corrected after one; causes of the wrong answers.

Both primary readings are reported whatever they are. From the spread of Amendment 23, the half-width of an interval
between NeuroLang and SQL would be about 0.074, given in `results/amend25_plan.txt`. Hence "as accurate" needs QG+ to be
somewhat above S1E+, and a small deficit will remain unsettled.

## Limits

One set of tables, templated questions and independence between the regions of a study are assumed. The rules, the questions
and the scoring come from the same group. Eight questions per type do not settle a single type. Questions written by
others, on other tables, would be needed to confirm the result.

## Cost

Qwen is billed 0 USD. Sonnet costs about 27.32 USD, capped at 35 USD, for one run of two arms. The estimates are in `results/amend25_plan.txt`,
written by `amend25_plan.py`.
