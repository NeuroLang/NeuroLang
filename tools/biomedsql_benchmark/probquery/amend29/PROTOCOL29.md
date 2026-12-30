# Amendment 29: does the agent's advantage survive when the LLM knows the base rate?

Approved by the user on 2026-12-30 and frozen before any model answer, with the time in `PROTOCOL29.at`. One incident came before the freeze: a fault in the test of the runner sent 20 requests on development questions to the service, which refused them all for an invalid key. No answer came back and nothing was billed. The test is corrected and now runs without any key. Figures on power and cost are in `results/power29.txt`, written by `power29.py`. Those on Amendment 28 are in its two analysis files.

## Question

To credit an agent's calibration to computation, the comparison must be fair to the LLM alone. In Amendment 28, Sonnet 5.5 with NeuroLang was far better calibrated on later studies than Sonnet 5.5 alone. However, the LLM alone was never told how often such events happen, and no other language was run with it. Does the advantage remain when the LLM is told the base rate, and does SQL on the same data give it too?

## What exists already

Two results of Amendment 28 motivate this test. With Sonnet 5.5, the Brier score × 1000 of NeuroLang was 57.82 [46.14, 71.06] below that of the LLM alone and 3.23 [0.59, 6.00] below that of one number per question type. With qwen-3.8-27b, telling the LLM the base rate removed most of its error, and the rest of the difference with NeuroLang was not settled, −19.01 [−38.59, +2.61]. Hence the base rate is the control that Sonnet 5.5 lacks.

## Data, outcomes and questions

The tables, the definition of an active region, the later studies and the score are those of Amendment 28. The questions are new: 192 scored, 24 for each of the same 8 types, and 16 for development, drawn with seed 29 after approval. They cover 38 concepts, and none repeats the event, concept and first region of an earlier one. The wordings are those of Amendment 28, with other concepts and regions. By chance, 24 of the scored questions were also in the trial draw used for the power simulation, which read no later study.

The 1,510 later studies are the same as in Amendment 28, and their results on its questions are known. The new questions' results on these studies were written to a closed folder, which is opened once every answer is in. Hence this test is a check on new questions, and no independent replication on new studies.

## Arms

All arms use Sonnet 5.5, with one run each. The prompts are those of Amendment 28, word for word; the base rates are computed again, on other questions of the same type from the earlier studies.

- **Alone** has no tool and gives its best estimate.
- **Alone + base rate** also reads the training mean for that question type.
- **NeuroLang** writes a program on the tables, on the engine of Amendment 28.
- **SQL** queries the same tables, with the advice of Amendment 27.

## Readings

Intervals are at 95 %, from 10,000 crossed draws of concepts and of later studies, as in Amendment 28. A missing answer takes the constant of its question type, in every arm, and is counted.

- **Primary**: Brier score, NeuroLang minus Alone + base rate. *Success*: the whole interval is below 0. *Failure*: it is wholly above 0. *Not settled*: anything else.
- **Attribution**: SQL minus Alone + base rate, with the same three readings. If both this and the primary succeed, the paper credits the gain to computing on the data, in either language.
- **Secondary**: NeuroLang minus SQL; each arm minus one number per question type, and minus the same event with the concept left out; Alone + base rate minus Alone; log score; calibration slope and intercept; answers more than 0.2 from the reference.

NeuroLang minus SQL will probably not be settled, as the next section shows. An interval that contains 0 will be reported as unsettled, and never as equal calibration.

## Power

To separate two arms, their errors must differ by more than the noise of 192 questions. We simulated the test from the stored answers of Sonnet 5.5, where NeuroLang was wrong in 2 of 408 answers and SQL in 4 of 216. The error of the LLM told the base rate is unknown, so three behaviours were simulated.

| Behaviour of the LLM told the base rate | Success, 192 questions | Success, 320 questions |
|---|---|---|
| It repeats the base rate | 0.71 | 0.77 |
| It moves half-way to its own estimate | 0.29 | 0.33 |
| It keeps all its own differences between questions | 0.84 | 0.94 |

The simulation assumes that the base rate corrects in full the excess of its answers, which favours the LLM. If it still states numbers that are too high, as qwen-3.8-27b did, power is higher. The middle row is the risk: an LLM that combines the base rate with sound knowledge is close to the reference, and the test will not settle.

For NeuroLang against SQL, power is 0.10 with one run and 0.33 with three. Both languages are nearly always right with Sonnet 5.5, so a difference in calibration would rest on a few answers. Questions that are harder to write as a program are needed to separate them, and this protocol does not attempt it.

## Stop rule

The rule of Amendment 28 applies. Every NeuroLang record without the reference answer is read before the outcomes are opened. If the language is at fault, all arms stop, an issue is opened on the NeuroLang repository, and the user is told.

## Limits

The outcome is modelled from reported foci, so the test asks whether support transfers to later studies. The LLM may have read some of these studies in training, which would favour the two arms without tables. The language's authors wrote the questions. In Amendment 28, NeuroLang was not shown to beat the same event with the concept left out, −0.77 [−2.38, +0.51], and this test has no more power on that point. The programs are checkable by agents.

## Cost

Four arms on 192 questions, development included, will cost about 19.33 USD at the cost per question of Amendments 27 and 28. Each arm has its own cap, and together they stop at 28 USD. An arm stopped by its cap is incomplete: no reading is then given, and the user decides. Three runs would cost 55.01 USD, and 320 questions with one run 31.22 USD. Neither changes the middle row of the table much, hence one run on 192 questions.
