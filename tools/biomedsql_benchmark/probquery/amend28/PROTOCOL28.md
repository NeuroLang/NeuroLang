# Amendment 28, 2026-12-26: are the agent's probabilities better calibrated than those of the LLM alone?

Approved by the user on 2026-12-26 and frozen before any model call. The files named here are in `results/`.

## Question

To use an agent's probability, a scientist needs it to agree with what later studies find. The LLM alone states a probability; the agent writes a program, and NeuroLang computes it from earlier studies. Is the second better calibrated on later studies?

## What exists already

Amendment 23 scored the reference on the same held-out studies, without a language model. We then scored stored answers of qwen-3.8-27b on held-out studies, post hoc, in `pilot.txt`. In Amendment 23 the LLM alone had a root mean squared error of 0.122, worse than the 0.046 of a single number. It answered 0 in 90 of 162 cases, as its prompt described a database it could not query. Hence the new prompt. Rare large errors decide this score: in Amendment 26, 11 of 264 NeuroLang answers and 13 of 264 SQL answers were more than 0.2 from the reference. Of the 11, 10 reuse a name of `exists`, a form that the corrected engine refuses.

## Data and outcomes

The agents see the tables of Amendment 23, 14,281 studies published before 2022. The outcomes come from 1,510 studies published from 2022 on, which no arm receives. A parcel is active in a study with a probability, the share of its volume within 5 mm of a reported focus; an area is active when at least one parcel is. Hence the outcome in a study is itself a probability, and we score in expectation over it, which removes the noise of drawing 0 or 1. For a stated probability *p*, the expected Brier score is (*p* − *m*)² + *m*(1 − *m*), where *m* is the mean outcome over the held-out studies that meet the condition of the question, each weighted by the probability that it does. The second term is the same for all arms, so a difference in Brier score is one in calibration error. **Feasibility.** The claim needs a reference that beats a constant. On 800 questions of this design, drawn with another seed, it does, in `feasibility.txt`. All constants come from the training studies.

| Baseline without a model | Brier × 1000, baseline minus reference | Squared error removed |
|---|---|---|
| One number | +6.67 [+4.31, +8.81] | 71 % |
| One number per question type | +3.24 [+1.72, +4.68] | 54 % |
| The same event, concept left out | +1.05 [+0.13, +1.99] | 27 % |

The last margin is small, and not established in any single question type. The reference is also too high on recent studies, by a factor of 1.126 [1.012, 1.276].

## Questions

192 scored questions, 24 for each of 8 types, drawn with seed 28 after approval. Five types are on areas: one area, either of two, one without another, one given another, and the concept given an area. Three are on networks: one, two together, one given another. The 38 concepts have at least 100 training and 10 held-out studies. The reference lies between 0.02 and 0.98. A question given a region needs 3 held-out studies expected to meet the condition, from the training share. No held-out activation enters the choice, and no question repeats the event, concept and first region of an earlier one. The wordings are new. The 16 development questions use other concepts.

## Arms

**Alone** has no tool and gives its best estimate. **Alone + base rate** also reads the training mean for that question type. **NeuroLang** is the arm of Amendment 27, on its engine or a later corrected one, fixed before the runs. **SQL** is the arm of Amendment 27, with the advice.

The agents read the prompts of Amendment 27, word for word. The LLM alone reads the definition above and that the score is against studies from 2022 on. The agents are not told this, which can only favour it. Only the agents have the tables. Hence Alone against NeuroLang tests data, program and engine together, and does not show that the language calibrates. SQL has the same data, so NeuroLang against SQL tests the language.

## Runs

The primary analysis is on Sonnet 5.5, with one run of Alone and of NeuroLang. Qwen-3.8-27b runs the four arms three times, and is secondary. Each model first answers the development questions once per arm, to check the files. The questions, prompts, runner and analysis script are written and checked without a model, and will be hashed with this text before any call. The outcomes stay closed until the runs end.

## Readings

Intervals are at 95 %, from 10,000 draws of concepts and of held-out studies, crossed because a study can be on several concepts. The runs of a question stay together. A missing answer takes the constant of its question type, in every arm, and is counted.

- **Primary**: Brier score, NeuroLang minus Alone, with Sonnet 5.5. *Success*: the whole interval is below 0. *Failure*: it is wholly above 0. *Not settled*: anything else. The same reading with qwen-3.8-27b is secondary. After a failure or an unsettled reading, the result is reported in full, and a new approach is a new protocol with new questions.
- **Bound on the claim**: NeuroLang minus one number per question type, the training mean over 200 other questions of the type. Unless the whole interval is below 0, the paper says that the agent is not shown to beat a base rate, even after a success.
- **Secondary**: NeuroLang minus SQL, and minus Alone + base rate; log score, with probabilities cut to [0.001, 0.999]; calibration slope and intercept; reliability and resolution in five equal-count bins; answers more than 0.2 from the reference.

## Stop rule

As in Amendment 27b, each NeuroLang record with an internal error, a number other than the reference, or no answer is examined. The language is at fault when the engine ends in an internal error, gives a valid program a number other than its possible-worlds value, or refuses a program that its documentation says it answers. A documented refusal, a program that asks another question, a time limit or a failure of the model's service is not its fault. If the language is at fault, all cells stop, an issue that describes only the bug is opened on the public NeuroLang repository, and the user is told. The records are reported and never pooled with later ones. A continuation needs a new dated approval, new questions, and all arms from zero.

## Power

To settle the question, NeuroLang's answers must be free of rare large errors. We simulated the test from the answers of Amendment 27, in `power_a27.txt`, `power_sonnet1.txt` and `power_sonnet.txt`. Qwen was right more often than in Amendment 26, yet a few of its programs state near certainty where the reference is near 0. Hence the test has little power with Qwen, and the first draft, which used Amendment 26, was too optimistic.

| Root mean squared error of the LLM alone | Qwen, three runs | Sonnet 5.5, one run | Sonnet 5.5, three runs |
|---|---|---|---|
| 0.185, Qwen's answers of Amendment 23 carried over, three runs | 0.46 | 1.00 | 1.00 |
| 0.133 | 0.02 | 0.89 | 1.00 |
| 0.104 | 0.00 | 0.49 | 0.99 |
| 0.078, that of one number per question type | 0.00 | 0.12 | 0.42 |

Each cell is the share of simulated tests, with 192 questions, that end in success. In the last row, 0.79 of the tests with Qwen end in the opposite reading. The error of Sonnet 5.5 alone is unknown, and the test settles the question only if it is clearly worse than a base rate. The last row is also the power of the bound on the claim, so that bound will probably not be met.

These figures rest on few errors: 12 wrong answers of Qwen and 3 of Sonnet 5.5, out of 288 each.

## Limits

The outcome is modelled from foci with the definition of the tables, so the test asks whether support transfers to later studies, not whether a region was truly active. The held-out studies were used before. The LLM may have read some of them in training, which would favour Alone. The language's authors wrote the questions. Some of the questions also came up in the feasibility and power draws, which no model answered. The programs are checkable by agents.

## Cost

One run of Alone and NeuroLang with Sonnet 5.5, development included, will cost about 15.31 USD at the cost per question of Amendment 27, with a cap of 24 USD. Three runs would cost 43.58 USD. Qwen on ILAAS is billed 0 USD and takes about 4.6 hours with four clients. The figures are in `cost.txt`.
