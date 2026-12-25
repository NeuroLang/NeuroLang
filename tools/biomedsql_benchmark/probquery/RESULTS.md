# Carrying probabilities through queries: results (protocol: `PROTOCOL.md`, amendments 1 to 8 written before the runs)

## Sonnet 5.5 (through OpenRouter)
- 143 scored questions, three arms, one run each, on the Margaret cluster: job 987206, 4 h 05 min.
- Cost: S0 $1.03, S1 $1.63, S2 $2.01, as billed.
- Answers: `results/S0.jsonl`, `S1.jsonl`, `S2.jsonl`. Scoring: `results/score_sonnet.txt`.
- **Correct** = within 1e-3 of gold (P7: within 1%). Intervals resample templates.

| Level | S0 Sonnet alone | S1 Sonnet + SQL | S2 Sonnet + probabilistic Datalog |
|---|---|---|---|
| P1 one uncertain row | 0.17 | 1.00 | 1.00 |
| P2 ∃ over rows | 0.00 | 0.83 | 1.00 |
| P3 ∃ through a join | 0.00 | 1.00 | 1.00 |
| P4 shared variable | 0.00 | 0.96 | 1.00 |
| P5 events sharing rows | 0.00 | 0.96 | 0.96 |
| P6 conditioning, negation | 0.14 | 0.95 | 1.00 |
| P7 expected counts | 0.00 | 1.00 | 1.00 |
| **All (143)** | **0.04** [0.00, 0.11] | **0.958** [0.909, 0.993] | **0.993** [0.978, 1.000] |
| Without the 4 restored templates (126) | 0.05 | 0.968 [0.913, 1.000] | 1.000 [1.000, 1.000] |

Readings, by the rules fixed beforehand:
1. **H7, not shown.** (S2 - S1 on P4 to P7) - (S2 - S1 on P1 and P2) is -0.061 [-0.250, +0.045]; without the restored templates, -0.069 [-0.250,
   +0.036]. Both agents are near the ceiling at every level, so the advantage cannot grow with the level.
2. **S2 against S1:** +0.022 [0.000, +0.054] on P4 to P7, and +0.035 [0.000, +0.084] on all levels. The Datalog arm is better by a few points;
   the intervals touch 0.
3. **S0, the floor:** 4%. The questions need the data.

**Effort, S2 against S1** (means per question, all levels; intervals over templates):

| | S1 SQL | S2 Datalog |
|---|---|---|
| Cost | $0.030 | $0.053 |
| Cost per correct answer | $0.031 | $0.053 (ratio 1.72 [1.49, 1.97]) |
| Model calls | 2.1 | 2.8 |
| Failed tool calls | 0.02 | 0.09 |
| Agent time (model + tool) | 7.7 s | 12.7 s |
| Wall time | 7.7 s | 77.6 s (the NeuroLang harness adds about 65 s per question) |
| Final query | 149 characters, 1.2 lines | 162 characters, 2.6 lines |

**Where the arms erred** (exploratory, from the answers):
- **S1, 6 errors.**
  - In 5 of them (P2a three times, P5d-5, P6b-2) the final SQL only retrieved the rows, and Sonnet composed the probabilities in its own reasoning,
    getting the arithmetic wrong.
  - In the sixth (P4d-0) it wrote SQL enumerating possible worlds and got the sum wrong.
  - So S1's short queries partly reflect arithmetic moved out of SQL, which the query-length measure does not see.
- **S2, 1 error.**
  - On the three shapes the lifted solvers refuse as written (P4d, P5d, P6d), the Datalog agent found formulations the engine accepts, or wrote
    the probability formula by hand as Datalog arithmetic.
  - Its one error (P5d-1) is such a hand-derived formula.

What this shows for Sonnet 5.5:
- Composing probabilities through queries of this size is not hard enough for Sonnet to separate the arms by much. With SQL it is right 96% of the
  time, with probabilistic Datalog 99%.
- The Datalog arm's few-point edge comes from not doing arithmetic by hand. It costs about 1.7 times more per correct answer and takes longer.
- The claim that SQL "becomes hard to follow" is not borne out at these sizes: Sonnet keeps its SQL short by doing the probability in its head,
  which is where its errors are.

## Qwen3.6-27B (vLLM on Margaret, amendment 4)
- 143 scored questions, three arms, one run each: jobs 988204–988206 (S2 took about 14 h on one A40). Answers in `results/qwen36-27b/`.

| Level | S0 alone | S1 + SQL | S2 + probabilistic Datalog |
|---|---|---|---|
| P1 | 0.11 | 1.00 | 1.00 |
| P2 | 0.00 | 0.72 | 0.94 |
| P3 | 0.00 | 1.00 | 0.89 |
| P4 | 0.00 | 0.89 | 0.88 |
| P5 | 0.00 | 0.83 | 0.83 |
| P6 | 0.14 | 0.81 | 0.62 |
| P7 | 0.00 | 0.83 | 0.94 |
| **All (143)** | **0.035** [0.000, 0.089] | **0.867** [0.771, 0.953] | **0.867** [0.776, 0.938] |

Readings, by the rules fixed beforehand:
1. **H7, not shown.** (S2 - S1 on P4 to P7) - (S2 - S1 on P1 and P2): -0.134 [-0.341, +0.028].
2. **S2 against S1:** +0.000 [-0.073, +0.075] on all levels, -0.022 [-0.120, +0.068] on P4 to P7. The arms tie.
3. **S0:** 3.5%.

Exploratory:
- **Query length:** SQL grows with the level and Datalog does not. P5: SQL 13.3 lines (433 characters), Datalog 2.0 lines (184). P6: 9.3 against
  2.1 lines.
- **Datalog misses are translation, not refusals:** zero lifting refusals. P6 (0.62) is the weak level: Qwen drops the "given" of the P6a
  questions (5 of 6 wrong), and writes quantifiers in the wrong scope.
- **Form of the final program** (`classify_queries.py`): declarative 90 (63%), hybrid 38 (27%), hand-grounded 8 (6%), hand-coded 1, no answer 6.
  Unlike Sonnet, Qwen composes probabilities by hand at every level from P2 on, often as noisy-or written with `log` and `exp` over an
  `AGGREGATE` sum.

## Amendment 5, run A: Sonnet 5.5 S2 on master with the lifting fixes
- NeuroLang master b89d83164 (#1414–#1418 merged), prompts and guidance unchanged, job 989049. $1.46 (the original S2 run: $2.01). Answers in
  `results/sonnet-master/S2.jsonl`.

| | Original S2 | Run A |
|---|---|---|
| Correct | 142 / 143 | **143 / 143** |
| Declarative (primary) | 112 (78%) | **126 (88%)**, paired difference +0.098 [+0.007, +0.225] |
| Declarative, on the 14 questions that hit a refusal | 1 / 14 | **14 / 14** |
| Hand-grounded | 8 | 0 |
| Hybrid | 22 | 17 |
| Hand-coded | 1 | 0 |

- **Primary, as registered:** the declarative share rises by 9.8 points; the interval resamples templates and excludes 0. Every question that hit
  a lifting refusal is now answered by one `PROB[...]` query; the hand-grounded genes, the hand-derived formula of P5d-1 (the only error of the
  original run) and the arithmetic over several `PROB` results are gone.
- **Transitions:** 14 answers became declarative (8 hand-grounded, 5 hybrid, 1 hand-coded); none moved the other way.
- **The 17 remaining hybrid answers are all P7** (expected counts): a sum of `PROB` results by `AGGREGATE`, the only way to write an expectation
  before `EXPECT`. Run B tests that.
- **Secondary:** accuracy 143/143 against 142/143.
- **The classifier against a hand reading** of 20 answers (10 of run A, 10 of Qwen S2, drawn with seed 0): 20 of 20 agree.

## Amendment 5, run B: guidance rules (`PQ_GUIDANCE=v2`)
- NeuroLang master 07793ce14 (`EXPECT`, #1419, merged; the `COUNT` threshold, #1424, not merged, so the guidance gives the `EXPECT` syntax only).
- Sonnet 5.5: job 990965, $1.47. A first submission (990964) failed on authentication before any model call and was cancelled.
- Qwen3.6-27B: job 990963. Five questions (P6a-2..5, P6b-0) failed because the vLLM server dropped its connections ("connection refused"); the
  model never saw them. They were rerun on a fresh server (job 991956, `results/qwen36-27b-guidance-rerun/`) and their answers replace the
  failed records. This rerun was not in the protocol; without it the five count as no answer (Qwen: 127/143 correct, 136 declarative).

| | Sonnet run A | Sonnet run B | Qwen original S2 | Qwen run B |
|---|---|---|---|---|
| Correct | 143 / 143 | **143 / 143** | 124 / 143 | **132 / 143** |
| Declarative | 126 (88%) | **142 (99%)** | 90 (63%) | **141 (99%)** |
| Paired difference, declarative | | +0.112 [-0.007, +0.256] | | **+0.357 [+0.227, +0.500]** |
| Paired difference, correct | | 0 | | +0.056 [-0.067, +0.177] |
| P7 written with `EXPECT` | 0 / 18 | 18 / 18 | 0 / 18 | 18 / 18 |

Readings, by the rules fixed beforehand:
1. **Declarative share:** up for both. For Qwen the interval excludes 0. For Sonnet, already at 88% after run A, it touches 0. The remaining
   non-declarative answers: Sonnet P5d-0 (hand-grounded, correct); Qwen P6b-3 (hand-grounded, correct) and P5d-0 (no answer after 25 steps).
2. **Accuracy:** unchanged for Sonnet (143/143). For Qwen +5.6 points, interval across 0.
3. **Specific prediction, confirmed:** the P6a "given" questions, 5 of 6 wrong for Qwen S2 (none used `//`), are 6 of 6 right in run B, all with
   `//`.

Exploratory:
- **Qwen P7 fell from 17/18 to 9/18.** Qwen wrote every P7 question with `EXPECT` but left the variables the question does not count (a dataset,
  the other columns of `drug_indication`) free in the event, so `EXPECT[1 | ...]` counted combinations (P7b-2: gene-dataset pairs; P7a-0: 1387
  against 0.88). The guidance sentence on `EXPECT` did not say that such variables go under `exists(...)`, as `tutorial_datalog.rst` does; Sonnet
  wrote them that way unprompted. The drop is in part due to the guidance as written.
- **Without P7, Qwen goes from 107 to 123 correct of 125.**
- **Effort:** Qwen needs fewer model calls (7.5 to 4.7 per question); Sonnet 2.8 to 3.1.

## Amendment 6, run C: the scope of EXPECT (Qwen3.6-27B, P7 only)
- `PQ_GUIDANCE=v3`, master 07793ce14, job 994190, 18 P7 questions. Answers in `results/qwen36-27b-guidance-v3/S2.jsonl`.

| Template | Run B | Run C |
|---|---|---|
| P7a (drugs with an indication, then targets with evidence) | 1 / 6 | 0 / 6 |
| P7b (target genes with evidence in a reliable dataset) | 2 / 6 | **6 / 6** |
| P7c (reliable datasets where a target has evidence) | 6 / 6 | 6 / 6 |
| **All P7** | **9 / 18** | **12 / 18** (+3: 4 fixed, 1 lost) |

- **Primary:** 12/18 against 9/18. With 3 templates the paired interval is not informative; the effect is by template.
- **Specific prediction, partly confirmed:** of the 9 run B errors, the 4 of P7b became correct and the 5 of P7a stayed wrong; P7a-1, right in
  B, is wrong in C. All 18 answers are declarative and all 18 use `exists` inside `EXPECT`.
- **Why P7a still fails (exploratory):** the remaining errors are anonymous variables. Qwen moved the named variables under `exists(...)` but
  left the `_` of `drug_indication(_, _, drug, _, ...)` (22 columns) and `test_evidence(_, g, ...)` outside it. `EXPECT` sums over every event
  variable that occurs nowhere else in the rule, and an anonymous variable occurs nowhere else by construction, so it is summed: P7a-0 counts
  indication rows (1037 against 0.88). Sonnet avoided this by projecting the columns away in helper rules (`hcc(drug) :- drug_indication(...)`).
  `EXPECT[COUNT(x) | ...]` (#1444) projects every variable but `x`, the anonymous ones included, so it would not have this failure.

## Amendment 7, run D: saying up front how to look at a probabilistic relation
- `PQ_GUIDANCE=v2 PQ_INSPECT=1`, master 07793ce14, the 15 questions where run B hit the refusal. Sonnet job 994239, Qwen job 994238. Answers
  in `results/sonnet-inspect/` and `results/qwen36-27b-inspect/`. Run B on the same 15 questions is the baseline (Qwen: with the rerun of
  amendment 5).

| On the same 15 questions | Sonnet run B | Sonnet run D | Qwen run B | Qwen run D |
|---|---|---|---|---|
| Refusals of a plain query on a probabilistic relation | 2 in 2 questions | 1 in 1 | 15 in 14 | **5 in 4** |
| Model calls per question | 3.6 | 3.5 | 8.9 | **5.9** |
| Correct | 15 | 15 | 12 | 14 |
| Declarative | 14 | 14 | 14 | 14 |

- **Primary:** the refusals fall for both models: Qwen from 14 questions to 4, Sonnet from 2 to 1.
- **Prediction (near 0), partly met:** 4 Qwen questions still hit it (P5d-0, P5d-5, P6c-2, P7a-3), and 1 Sonnet question (P5d-5).
- **Also:** Qwen needs 3 fewer model calls per question, and gets 2 more right; no other measure moves. The questions were selected on run B's
  refusals, so part of the fall is regression to the mean.

## Where the model calls go (exploratory, from the logs; `calls_taxonomy.py`, `results/calls_taxonomy.txt`)

| Per question | Sonnet original | Sonnet run A | Sonnet run B | Qwen original | Qwen run B |
|---|---|---|---|---|---|
| Calls (mean / median) | 3.7 / 3 | 2.9 / 3 | 3.2 / 3 | 7.8 / 7 | 4.9 / 4 |
| Questions above 10 calls | 7 | 0 | 1 | 34 | 5 |
| Data searches (`search_values`) | 0.87 | 0.64 | 0.85 | 2.49 | 1.55 |
| Failed query calls | 0.37 | 0.10 | 0.10 | 1.82 | 0.93 |
| Query calls after the first that holds the answer | 0.10 | 0.06 | 0.17 | 0.80 | 0.19 |

Failed query calls of Qwen run B, by kind: internal error 51 (0.36 per question), parse error 33 (0.23), plain query on a probabilistic
relation 15 (0.10), predicate not defined 11, unbound variable 9, other 15.

- **The internal error is an engine bug, fixed since.** All 51 are `AttributeError: 'bool' object has no attribute 'expression'` on
  `PROB[exists(d; a(d), b(d))] = p`, a `PROB` over an `exists` with a deterministic atom. It fails at 07793ce14 (runs B, C, D) and gives the
  right value on master 2658dd89d (checked on a two-tuple table: 0.3 and 0.65); the fix is #1440 (PROB over an existential, merged after run B).
- **The parse errors are mostly nullary predicates without parentheses:** `event :- ...`, `PROB[event]`, `~has_ad`. The grammar needs
  `event()`. Top-level disjunctions in a body parse on master (`event() :- a() | b()` gives 0.65 on the same table); they failed in the logs
  only where their atoms were nullary without parentheses.
- **Confirmation costs little** (0.19 query calls per question after the answer is first seen, for Qwen run B), so a stop rule would save
  little. The calls go to failures and to data searches.

## Amendment 8: Qwen3.6-27B on NeuroLang `e3ff28833`, a no-guidance control (Q0) and fresh questions
- **NeuroLang:** `e3ff28833` = #1485 on top of `7aa992ccf` (#1466); **#1485 was not merged** at run time; it lacks #1487 (viewer fix, irrelevant here).
  The agent's system prompt carries the repository's Datalog syntax reference, so the #1451 sentence, `EXPECT[COUNT]`, `REL_RISK` and #1485's
  equivalences reach **both** arms (`language_notes()` itself reads `guidance.yaml`, not `prompts.py`).
- **Arms** (text in `results/prompts/`, tokens by the tokenizer of Qwen3.6-27B): **Q0** = base guidance, 317 tokens (whole system prompt 5,486);
  **QG** = `PQ_GUIDANCE=v3 PQ_INSPECT=1`, 565 tokens (5,731).
- **Sets:** fresh = `questions_fresh.json`, seed 20261130, **136 scored questions in 23 templates** (P4e and P6d have no unseen valid instance, P4c has 4),
  0 literal tuples in common with the original; original = the 143 of runs A to D. 44 fresh dev questions.
- **Server:** the ampere variant, job 1000204 (the hopper job never started and was cancelled by the selector), `--max-num-seqs 32`; vLLM
  generated about 20 tokens/s per stream. No infrastructure failure: no rerun. Answers in `results/qwen36-27b-g-{q0,qg}-{fresh,orig}{,-r,-r2,-r3}/S2.jsonl`
  and the dev ones in `.../dev/S2.jsonl`; analysis `results/amend8_analysis.txt`, `amend8_dev.txt`, `calls_taxonomy_g.txt` (from `amend8.py`,
  `classify_queries.py`, `calls_taxonomy.py`).

| | Q0 fresh | QG fresh | Q0 original | QG original | Qwen original S2 | Qwen run B |
|---|---|---|---|---|---|---|
| Questions | 136 | 136 | 143 | 143 | 143 | 143 |
| Correct | **130** (0.956 [0.87, 1.00]) | **130** (0.956 [0.88, 1.00]) | **136** (0.951 [0.86, 1.00]) | **139** (0.972 [0.93, 1.00]) | 124 (0.867) | 132 (0.923) |
| Declarative | 127 (0.934 [0.88, 0.98]) | 132 (0.971 [0.93, 1.00]) | 135 (0.944 [0.89, 0.99]) | 140 (0.979 [0.95, 1.00]) | 90 (0.629) | 141 (0.986) |
| Hybrid / hand-grounded / none | 7 / 2 / 0 | 0 / 2 / 2 | 6 / 2 / 0 | 0 / 1 / 2 | 38 / 8 / 6 | 0 / 1 / 1 |
| Model calls per question (mean) | 4.4 | 4.6 | 5.0 | 4.3 | 7.5 | 4.9 |
| Without P5d | 4.3 | 3.5 | 4.8 | 3.6 | | |

Per level (correct / n), fresh Q0 and QG: P1 to P4 and P7 are 100% in both cells (P4 22/22, P7 18/18); P5 24/24 and 22/24; **P6 12/18 and 14/18**.
Original Q0 and QG: P5 23/24 and 22/24, P6 15/21 and 19/21. The wrong answers, all of them (`amend8_analysis.txt`):
- **Q0 drops the "given" of P6a in all 12 questions** (0/6 in both sets; `PROB[...]` of the event alone, no `//`, answers 0.944 or 0.0699 against 0.97
  to 0.80): the repository's syntax reference shows the conditional form but QG's rule "for 'given', use `PROB[event // condition]`" is what makes
  P6a right (6/6 fresh, 4/6 original; the two original misses still drop the condition).
- **QG fresh P6c, 4 questions** write `PROB[e(D), r(D) // e(D), brain(D)]` with the same variable `D` on both sides, conditioning on one dataset
  being brain (0.900 against 0.907 or 0.98); QG on the original P6c is 6/6 and Q0 is 6/6 on both sets.
- **P5d** ("brain, or at least two datasets"): QG left 2 of 6 unanswered in each set (out of 25 steps: 27 model calls per P5d question in fresh,
  against 8 for Q0), Q0 is 6/6 (fresh) and 5/6 (original) but with 2 hybrid answers (fresh), 2 hybrid and 1 hand-grounded (original). QG insists on one `PROB[...]`: it writes
  `PROB[A | COUNT(D) >= 2 | B]`, which nests the bar, or a disjunction of open formulas with different free variables, which the translation
  refuses as not safe range, or `(D1 != D2)` inside `PROB`, refused by the lifting ("Builtins not allowed").
- **Q0 original P5d-1**, one wrong value (0.0904 against 0.1457).

### Pre-registered readings (fresh set primary; paired by question; intervals resample templates)
1. **QG − Q0, accuracy (fresh): 0.000 [−0.101, +0.118]** (6 questions better, 6 worse).
2. **QG − Q0, declarative share (fresh): +0.037 [+0.007, +0.074]** (7 better, 2 worse); without the restored templates +0.040 [+0.008, +0.081].
3. Secondary, original set: QG − Q0 accuracy +0.021 [−0.021, +0.084], declarative +0.035 [+0.000, +0.077]. Without the restored templates, fresh accuracy
   +0.016 [−0.095, +0.145], original +0.032 [+0.000, +0.095].
4. **Q0 − Qwen original S2 (original set): accuracy +0.084 [+0.034, +0.139]** (13 better, 1 worse: 136 against 124 right); **declarative +0.315
   [+0.194, +0.452]** (47 better, 2 worse). This is the engine plus the repository's syntax reference, not the engine alone.
5. QG (original) − Qwen run B: accuracy +0.049 [−0.033, +0.147] (11 better, 4 worse), declarative −0.007 [−0.030, +0.014].
6. Model calls per question, QG − Q0: fresh +0.1 [−1.0, +2.1], original −0.8 [−1.8, +0.5]. QG saves calls everywhere but P5d: without P5d 3.5 against
   4.3 (fresh), 3.6 against 4.8 (original); P5d costs 27.2 and 20.5 calls for QG against 8.2 and 10.2 for Q0 (the 25-step limit).
7. Per level (QG − Q0, fresh): 0 for P1 to P4 and P7; P5 −0.083 (2 questions); P6 +0.111 (6 better, 4 worse; the templates make the interval
   uninformative).

### Predictions
1. **QG ≥ Q0 on the declarative share by a clear margin: not shown.** +0.037 is below the registered +0.10, although its interval excludes 0: a real but small
   gain from a baseline of 93%. Stated risk realised: Q0 already carries the repository's reference.
2. **QG ≥ Q0 on accuracy: met, with no effect.** The difference is exactly 0 (130 and 130 of 136); the interval is wide. QG wins P6a (+6) and
   loses P6c (−4) and P5d (−2): the guidance moves errors between templates.
3. **Q0 beats Qwen's original S2 (engine, original set): confirmed**, +12 questions, interval above 0 (confounded with the syntax reference).
4. **P7 improves over run B: confirmed.** QG is 18/18 on the original P7 (run B 9/18, run C 12/18) and Q0 is also 18/18, so it is not due to
   the benchmark sentences: `EXPECT[COUNT]` was written in 15/18 (QG) and 17/18 (Q0) answers, the rest with `EXPECT[1 | exists(...)]`; no wrong P7 answer
   in any cell, none leaves an anonymous `_` counted.

### Exploratory
- **Plain query on a probabilistic relation** (the #1451 sentence is in both arms): Q0 29 failed calls in 136 fresh questions (29 in 143 original), QG 5
  (5): placing the sentence in the guidance section matters more than having it in the syntax reference. On the 15 questions of amendment 7: Q0 6
  refusals in 4 questions, 6.6 calls; QG 2 in 2, 6.0 (Qwen run B: 15 in 14, 8.9; run D: 5 in 4, 5.9).
- **No "internal error"** in any cell (run B: 51 of Qwen's failed calls; #1440). Failed calls per question: Q0 0.32 (fresh), 0.46 (original); QG 0.49 and 0.37,
  the extra being parse and translation errors on P5d (`calls_taxonomy_g.txt`).
- **No engine bug found.** Every failed query is a malformed query or a documented limit: a disjunction of open formulas (the translation could push the
  existentials into the disjuncts, an improvement, not a bug), `!=` inside a lifted `PROB`, a union through a helper that is not liftable.
  `check_lifted.py` agreed with gold on 164 fresh and all original questions (reference programs) before the run.
- **Effort:** QG generated 1.30 M output tokens in the fresh cell and 1.14 M in the original, Q0 0.64 M and 0.80 M, almost all of the difference on P5d.
- **Dev set** (44 fresh questions, `amend8_dev.txt`): Q0 42/44 correct, 38 declarative; QG 42/44, 43 declarative.

### Deviations from the registered plan
1. **Concurrency.** Up to 10 clients ran at once (6 at the start with the 2 dev clients), not 4: the cells were split over extra clients to shorten the run
   (`-r`: the last 45 questions, `-r2`, `-r3` for the slow P5d tail of QG); the first client of a cell was cancelled when it reached the questions of the
   other (`margaret/g_stop.sh`). Each question was answered exactly once (checked: every scored id appears once per cell). One question in flight at each
   cancellation was lost and rerun by the other client (not a rerun of an answered question).
2. **The scored runs started while the dev runs were still going** (8 of 44 done each, no failure seen; the dev runs finished afterwards, 44 answers each), not after them; nothing was changed afterwards.
3. The first selector job passed only one server to its list (`sbatch --export` splits on commas); it was resubmitted before any client had called a
   model. The hopper server never started.
4. The fresh set has 136, not 143, questions (declared before the run).
5. `calls_taxonomy.py` counts the calls of the log (including the final answer), `amend8.py` the model calls recorded by the client (`steps`; QG fresh
   P5d reaches 29 to 37 because of repair calls), so the two tables differ slightly.

## Amendment 11: code-interpreter arm
S4 = S1's loop, tools and prompt plus `run_python` and `submit` in a sandbox (wall-clock and memory caps, the memory cap by an RSS watchdog, no
network by `sandbox-exec`, read-only DuckDB); the answer is the last number printed by the submitted program, re-run by the harness. Sonnet 5.5
through OpenRouter; qwen-3.8-27b on ILAAS (not Qwen3.6-27B, which ILAAS does not serve), with new same-model comparators on qwen-3.8-27b: S1
(original and fresh), S2 Q0 (original) and S2 QG (original and fresh) on NeuroLang `e3ff28833` (assembled by `amend11_engine.sh`). Protocol
commit `263bf2532` (`PROTOCOL11.at`), pushed before the first scored call. Runs on 2 December, in one turn of the heavy-job lock, four lanes.
The run-A Datalog comparator differs by model (Sonnet: the original S2; Qwen: Q0 on `e3ff28833`), and Sonnet has no comparator on the fresh set.

Every number below is generated from the result files by `amend11.py` (full output `results/amend11_analysis.txt`, `amend11_numbers.json`) and
`paper_s4.py` (`results/paper_s4/results_section.md`, pasted here; LaTeX fragments in `results/paper_s4/`). Cells: model, run (A no guidance, B
the three rules), set, arm; S2m is Sonnet's amendment-5 run A on master (secondary). Bold comparisons are the primary ones.

Run facts (this amendment's 11 cells, 1545 records): LLM errors 0, HTTP retries 0, no answer 0, reruns 0; questions with a reply cut at max_tokens: qwen-3.8-27b A orig S1 4 (3 of them right); qwen-3.8-27b B fresh S4 1 (1 of them right); qwen-3.8-27b B fresh S1 2 (1 of them right); Sonnet S4 cost 1.48 + 1.54 + 1.47 USD; client time 20.2 hours summed over the cells.

- Sonnet 5.5 run A: S4 - S1: S4 only right 1, other only right 13
- Sonnet 5.5 run A: S4 - S2: S4 only right 0, other only right 17
- qwen-3.8-27b run A: S4 - S1: S4 only right 9, other only right 8
- qwen-3.8-27b run A: S4 - S2: S4 only right 3, other only right 10
- qwen-3.8-27b run B fresh: S4 - S2 (QG): S4 only right 3, other only right 10
- qwen-3.8-27b run B fresh: S4 - S1: S4 only right 12, other only right 4
- M5=0&IS=0 gap of S4 to the Datalog arm, over the 6 comparisons: -99 to -79 points; highest 90% upper bound of S4 - Datalog: +0.000
- Sonnet 5.5 A orig S4: 0 of 18 wrong answers printed the gold in their stdout
- Sonnet 5.5 B orig S4: 0 of 14 wrong answers printed the gold in their stdout
- Sonnet 5.5 B fresh S4: 0 of 9 wrong answers printed the gold in their stdout
- qwen-3.8-27b A orig S4: 0 of 14 wrong answers printed the gold in their stdout
- qwen-3.8-27b B orig S4: 0 of 14 wrong answers printed the gold in their stdout
- qwen-3.8-27b B fresh S4: 0 of 10 wrong answers printed the gold in their stdout

| cell | n | correct | P1 | P2 | P3 | P4 | P5 | P6 | P7 | no answer | LLM errors | rejected submits | calls | s / question | output tokens (reasoning) | USD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sonnet 5.5 A orig S4 (sonnet-s4a-original) | 143 | 125 (0.874 [0.77, 0.96]) | 18/18 | 13/18 | 17/18 | 17/26 | 22/24 | 21/21 | 17/18 | 0 | 0 | 1 | 2.5 | 9 | 685 (310) | 1.48 |
| Sonnet 5.5 A orig S1 (.) | 143 | 137 (0.958 [0.91, 0.99]) | 18/18 | 15/18 | 18/18 | 25/26 | 23/24 | 20/21 | 18/18 | 0 | 0 | 0 | 2.1 | 8 | 866 (364) | 1.63 |
| Sonnet 5.5 A orig S2 (.) | 143 | 142 (0.993 [0.98, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 23/24 | 21/21 | 18/18 | 0 | 0 | 0 | 3.4 | 88 | 876 (327) | 2.01 |
| Sonnet 5.5 A orig S2m (sonnet-master) | 143 | 143 (1.000 [1.00, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 21/21 | 18/18 | 0 | 0 | 0 | 2.8 | 71 | 643 (212) | 1.46 |
| Sonnet 5.5 B orig S4 (sonnet-s4b-original) | 143 | 129 (0.902 [0.82, 0.97]) | 17/18 | 14/18 | 17/18 | 23/26 | 23/24 | 20/21 | 15/18 | 0 | 0 | 3 | 2.2 | 9 | 749 (280) | 1.54 |
| Sonnet 5.5 B fresh S4 (sonnet-s4b-fresh) | 136 | 127 (0.934 [0.87, 0.98]) | 18/18 | 14/18 | 17/18 | 21/22 | 24/24 | 16/18 | 17/18 | 0 | 0 | 6 | 2.2 | 9 | 767 (300) | 1.47 |
| Sonnet 5.5 B orig S2 (sonnet-guidance) | 143 | 143 (1.000 [1.00, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 21/21 | 18/18 | 0 | 0 | 0 | 3.1 | 69 | 592 (143) | 1.47 |
| qwen-3.8-27b A orig S4 (qwen38-27b-ilaas-s4a-original) | 143 | 129 (0.902 [0.83, 0.96]) | 18/18 | 18/18 | 18/18 | 25/26 | 19/24 | 14/21 | 17/18 | 0 | 0 | 2 | 3.3 | 14 | 1370 (933) | 0.00 |
| qwen-3.8-27b A orig S1 (qwen38-27b-ilaas-s1-original) | 143 | 128 (0.895 [0.80, 0.97]) | 18/18 | 18/18 | 17/18 | 23/26 | 23/24 | 13/21 | 16/18 | 0 | 0 | 0 | 3.4 | 37 | 1962 (1538) | 0.00 |
| qwen-3.8-27b A orig S2 (qwen38-27b-ilaas-q0-original) | 143 | 136 (0.951 [0.86, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 23/24 | 15/21 | 18/18 | 0 | 0 | 0 | 4.8 | 132 | 1756 (1331) | 0.00 |
| qwen-3.8-27b B orig S4 (qwen38-27b-ilaas-s4b-original) | 143 | 129 (0.902 [0.84, 0.96]) | 18/18 | 18/18 | 18/18 | 25/26 | 18/24 | 17/21 | 15/18 | 0 | 0 | 16 | 3.3 | 17 | 1591 (1026) | 0.00 |
| qwen-3.8-27b B fresh S4 (qwen38-27b-ilaas-s4b-fresh) | 136 | 126 (0.926 [0.88, 0.97]) | 18/18 | 17/18 | 18/18 | 21/22 | 21/24 | 14/18 | 17/18 | 0 | 0 | 15 | 3.4 | 18 | 1722 (1093) | 0.00 |
| qwen-3.8-27b B fresh S1 (qwen38-27b-ilaas-s1-fresh) | 136 | 118 (0.868 [0.76, 0.96]) | 18/18 | 18/18 | 18/18 | 22/22 | 17/24 | 8/18 | 17/18 | 0 | 0 | 0 | 3.4 | 20 | 1751 (1358) | 0.00 |
| qwen-3.8-27b B orig S2 (qwen38-27b-ilaas-qg-original) | 143 | 141 (0.986 [0.96, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 19/21 | 18/18 | 0 | 0 | 0 | 4.5 | 125 | 1344 (957) | 0.00 |
| qwen-3.8-27b B fresh S2 (qwen38-27b-ilaas-qg-fresh) | 136 | 133 (0.978 [0.94, 1.00]) | 18/18 | 17/18 | 18/18 | 22/22 | 24/24 | 16/18 | 18/18 | 0 | 0 | 0 | 4.3 | 128 | 1240 (871) | 0.00 |
| qwen-3.8-27b B orig S1 (qwen38-27b-ilaas-s1-original) | 143 | 128 (0.895 [0.80, 0.97]) | 18/18 | 18/18 | 17/18 | 23/26 | 23/24 | 13/21 | 16/18 | 0 | 0 | 0 | 3.4 | 37 | 1962 (1538) | 0.00 |
| Sonnet 5.5 B orig S1 (.) | 143 | 137 (0.958 [0.91, 0.99]) | 18/18 | 15/18 | 18/18 | 25/26 | 23/24 | 20/21 | 18/18 | 0 | 0 | 0 | 2.1 | 8 | 866 (364) | 1.63 |

| comparison | n | accuracy | difference [95%] | 90% (TOST +-0.05) | McNemar (S4 only / other only, p) | M5>0 diff | IS>0 diff | M5=0&IS=0 diff |
|---|---|---|---|---|---|---|---|---|
| **Sonnet 5.5 run A: S4 - S1** | 143 | 0.874 vs 0.958 | -0.084 [-0.159, -0.021] | [-0.147, -0.028] not equivalent | 1 / 13, p = 0.00183 | +0.559 [+0.44, +0.68] | +0.629 [+0.50, +0.75] | -0.685 [-0.81, -0.55] |
| **Sonnet 5.5 run A: S4 - S2** | 143 | 0.874 vs 0.993 | -0.119 [-0.223, -0.035] | [-0.204, -0.047] not equivalent | 0 / 17, p = 1.53e-05 | +0.476 [+0.30, +0.64] | +0.839 [+0.71, +0.94] | -0.790 [-0.94, -0.62] |
| **qwen-3.8-27b run A: S4 - S1** | 143 | 0.902 vs 0.895 | +0.007 [-0.041, +0.057] | [-0.034, +0.049] equivalent | 9 / 8, p = 1 | +0.524 [+0.41, +0.63] | +0.245 [+0.14, +0.35] | -0.350 [-0.47, -0.24] |
| **qwen-3.8-27b run A: S4 - S2** | 143 | 0.902 vs 0.951 | -0.049 [-0.110, +0.007] | [-0.100, +0.000] not equivalent | 3 / 10, p = 0.0923 | +0.755 [+0.62, +0.88] | +0.748 [+0.62, +0.86] | -0.881 [-0.97, -0.78] |
| Sonnet 5.5 run A: S4 - S2 on master (amendment 5 run A) | 143 | 0.874 vs 1.000 | -0.126 [-0.230, -0.041] | [-0.211, -0.051] not equivalent | 0 / 18, p = 7.63e-06 | +0.503 [+0.33, +0.67] | +0.916 [+0.85, +0.97] | -0.874 [-1.00, -0.72] |
| **qwen-3.8-27b run B fresh: S4 - S2 (QG)** | 136 | 0.926 vs 0.978 | -0.051 [-0.110, +0.000] | [-0.101, -0.007] not equivalent | 3 / 10, p = 0.0923 | +0.875 [+0.73, +1.00] | +0.029 [-0.01, +0.07] | -0.868 [-0.99, -0.72] |
| **qwen-3.8-27b run B fresh: S4 - S1** | 136 | 0.926 vs 0.868 | +0.059 [-0.008, +0.140] | [+0.000, +0.125] not equivalent | 12 / 4, p = 0.0768 | +0.596 [+0.46, +0.72] | -0.471 [-0.62, -0.32] | -0.331 [-0.47, -0.20] |
| qwen-3.8-27b run B original: S4 - S2 (QG) | 143 | 0.902 vs 0.986 | -0.084 [-0.143, -0.034] | [-0.132, -0.041] not equivalent | 1 / 13, p = 0.00183 | +0.874 [+0.74, +0.98] | +0.021 [-0.01, +0.06] | -0.867 [-0.97, -0.74] |
| qwen-3.8-27b run B original: S4 - S1 | 143 | 0.902 vs 0.895 | +0.007 [-0.060, +0.089] | [-0.050, +0.075] not equivalent | 11 / 10, p = 1 | +0.629 [+0.52, +0.73] | -0.490 [-0.62, -0.35] | -0.322 [-0.45, -0.21] |
| Sonnet 5.5 run B original: S4 - S2 (run B of amendment 5) | 143 | 0.902 vs 1.000 | -0.098 [-0.181, -0.029] | [-0.167, -0.041] not equivalent | 0 / 14, p = 0.000122 | +1.000 [+1.00, +1.00] | +0.098 [+0.03, +0.19] | -0.993 [-1.00, -0.98] |
| Sonnet 5.5 run B original: S4 - S1 | 143 | 0.902 vs 0.958 | -0.056 [-0.116, -0.007] | [-0.106, -0.014] not equivalent | 2 / 10, p = 0.0386 | +0.930 [+0.87, +0.97] | -0.182 [-0.34, -0.03] | -0.685 [-0.81, -0.55] |

| cell | answered | M5>0 | IS>0 | M5=0 and IS=0 | IS_num>0 | one expression | Halstead volume | McCabe |
|---|---|---|---|---|---|---|---|---|
| Sonnet 5.5 A orig S4 | 143 | 0.629 [0.49, 0.76] | 0.916 [0.85, 0.97] | 0.000 [0.00, 0.00] | 0.909 [0.84, 0.97] | 0.000 [0.00, 0.00] | 44.9 | 1.67 |
| Sonnet 5.5 A orig S1 | 143 | 0.070 [0.03, 0.13] | 0.287 [0.17, 0.41] | 0.685 [0.55, 0.81] | 0.035 [0.01, 0.07] |  |  | |
| Sonnet 5.5 A orig S2 | 143 | 0.154 [0.04, 0.31] | 0.077 [0.00, 0.19] | 0.790 [0.62, 0.94] | 0.014 [0.00, 0.04] |  |  | |
| Sonnet 5.5 A orig S2m | 143 | 0.126 [0.00, 0.28] | 0.000 [0.00, 0.00] | 0.874 [0.72, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| Sonnet 5.5 B orig S4 | 143 | 1.000 [1.00, 1.00] | 0.105 [0.04, 0.19] | 0.000 [0.00, 0.00] | 0.098 [0.03, 0.18] | 0.000 [0.00, 0.00] | 75.5 | 4.23 |
| Sonnet 5.5 B fresh S4 | 136 | 0.985 [0.96, 1.00] | 0.066 [0.01, 0.13] | 0.015 [0.00, 0.04] | 0.059 [0.01, 0.12] | 0.015 [0.00, 0.04] | 73.3 | 3.79 |
| Sonnet 5.5 B orig S2 | 143 | 0.000 [0.00, 0.00] | 0.007 [0.00, 0.02] | 0.993 [0.98, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b A orig S4 | 143 | 0.769 [0.63, 0.89] | 0.769 [0.64, 0.88] | 0.091 [0.00, 0.20] | 0.720 [0.59, 0.84] | 0.098 [0.00, 0.21] | 53.5 | 2.21 |
| qwen-3.8-27b A orig S1 | 143 | 0.245 [0.17, 0.32] | 0.524 [0.38, 0.66] | 0.441 [0.30, 0.58] | 0.245 [0.17, 0.33] |  |  | |
| qwen-3.8-27b A orig S2 | 143 | 0.014 [0.00, 0.04] | 0.021 [0.00, 0.04] | 0.972 [0.94, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B orig S4 | 143 | 0.874 [0.74, 0.98] | 0.035 [0.01, 0.07] | 0.119 [0.01, 0.25] | 0.021 [0.00, 0.05] | 0.112 [0.00, 0.24] | 81.6 | 5.54 |
| qwen-3.8-27b B fresh S4 | 136 | 0.875 [0.73, 1.00] | 0.037 [0.01, 0.07] | 0.125 [0.00, 0.27] | 0.022 [0.00, 0.04] | 0.125 [0.00, 0.27] | 83.7 | 5.40 |
| qwen-3.8-27b B fresh S1 | 136 | 0.279 [0.18, 0.38] | 0.507 [0.35, 0.66] | 0.456 [0.31, 0.61] | 0.235 [0.14, 0.34] |  |  | |
| qwen-3.8-27b B orig S2 | 143 | 0.000 [0.00, 0.00] | 0.014 [0.00, 0.03] | 0.986 [0.97, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B fresh S2 | 136 | 0.000 [0.00, 0.00] | 0.007 [0.00, 0.02] | 0.993 [0.98, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B orig S1 | 143 | 0.245 [0.17, 0.32] | 0.524 [0.38, 0.66] | 0.441 [0.30, 0.58] | 0.245 [0.17, 0.33] |  |  | |
| Sonnet 5.5 B orig S1 | 143 | 0.070 [0.03, 0.13] | 0.287 [0.17, 0.41] | 0.685 [0.55, 0.81] | 0.035 [0.01, 0.07] |  |  | |

S1, classes of the final SQL (`classify_sql`): Sonnet 5.5 A orig S1: {'not self-contained': 124, 'self-contained': 13, 'typed constants': 6}; qwen-3.8-27b A orig S1: {'self-contained': 22, 'not self-contained': 87, 'typed constants': 34}; qwen-3.8-27b B fresh S1: {'not self-contained': 86, 'self-contained': 21, 'typed constants': 29}; qwen-3.8-27b B orig S1: {'self-contained': 22, 'not self-contained': 87, 'typed constants': 34}; Sonnet 5.5 B orig S1: {'not self-contained': 124, 'self-contained': 13, 'typed constants': 6}

S4, answers whose ANSWER line differs from the scored answer: Sonnet 5.5 A orig S4: 0 of 143 (ANSWER line in 0); Sonnet 5.5 B orig S4: 0 of 143 (ANSWER line in 0); Sonnet 5.5 B fresh S4: 0 of 136 (ANSWER line in 0); qwen-3.8-27b A orig S4: 0 of 143 (ANSWER line in 0); qwen-3.8-27b B orig S4: 0 of 143 (ANSWER line in 0); qwen-3.8-27b B fresh S4: 0 of 136 (ANSWER line in 0)

Predictions (run A, original set):
- Sonnet 5.5, 1 accuracy S4 >= S1 (holds, shown): False, False
- Sonnet 5.5, 2 M5>0 share S4 >= S1 (holds, S4, S1): True, 0.629, 0.070
- Sonnet 5.5, 3 IS>0 share S4 > S2 (holds, S4, S2): True, 0.916, 0.077
- qwen-3.8-27b, 1 accuracy S4 >= S1 (holds, shown): True, False
- qwen-3.8-27b, 2 M5>0 share S4 >= S1 (holds, S4, S1): True, 0.769, 0.245
- qwen-3.8-27b, 3 IS>0 share S4 > S2 (holds, S4, S2): True, 0.769, 0.021

Falsification criterion (S4 TOST-equivalent to the Datalog arm and M5=0&IS=0 share within 10 points):
- Sonnet 5.5 run A: S4 - S2: equivalent False (90% [-0.204, -0.047]), M5=0&IS=0 gap -0.790; claim not supported: False
- qwen-3.8-27b run A: S4 - S2: equivalent False (90% [-0.100, +0.000]), M5=0&IS=0 gap -0.881; claim not supported: False
- Sonnet 5.5 run A: S4 - S2 on master (amendment 5 run A): equivalent False (90% [-0.211, -0.051]), M5=0&IS=0 gap -0.874; claim not supported: False
- qwen-3.8-27b run B fresh: S4 - S2 (QG): equivalent False (90% [-0.101, -0.007]), M5=0&IS=0 gap -0.868; claim not supported: False
- qwen-3.8-27b run B original: S4 - S2 (QG): equivalent False (90% [-0.132, -0.041]), M5=0&IS=0 gap -0.867; claim not supported: False
- Sonnet 5.5 run B original: S4 - S2 (run B of amendment 5): equivalent False (90% [-0.167, -0.041]), M5=0&IS=0 gap -0.993; claim not supported: False

H1 (S1's final query as the answer, no model call):
- Sonnet 5.5, orig: S1 137/143, H1 9/143 (one-column H1 5), H1 - S1 -0.895 [-0.960, -0.818], H1 no answer 127
- qwen-3.8-27b, orig: S1 128/143, H1 40/143 (one-column H1 22), H1 - S1 -0.615 [-0.734, -0.483], H1 no answer 94
- qwen-3.8-27b, fresh: S1 118/136, H1 42/136 (one-column H1 27), H1 - S1 -0.559 [-0.699, -0.418], H1 no answer 85

### Verdicts (numbers in the tables and lists above)
- **Prediction 1 (S4 >= S1 in accuracy, both models): failed.** Sonnet's S4 is below its S1 (difference and McNemar above); Qwen's S4 ties its
  S1 (TOST-equivalent, difference not shown above 0).
- **Prediction 2 (M5 > 0 at least as often as S1): confirmed** for both models, on the final-SQL measure. It is the easy side: S1's final SQL is
  mostly not where S1 computes (`classify_sql` classes above).
- **Prediction 3 (IS > 0 more often than S2): confirmed** for both models in run A. In run B the three rules bring S4's IS share close to the
  Datalog arm's (Qwen's paired intervals cover 0), while M5 > 0 rises to nearly every program: the rules move the constants into queries, and the
  probability logic stays hand-written.
- **Falsification criterion: not met in any comparison**, so the paper's claim is not contradicted by this arm: S4 is never TOST-equivalent to
  the Datalog arm, and its share of answers with M5 = 0 and IS = 0 is far outside the 10-point band (gap range above). Qwen's run A is the
  closest on accuracy (its 90% interval reaches 0 from below but also below -0.05); the measure part is not close for any comparison.
- **H1**: read strictly from the final query, S1 loses most of its accuracy (its answer is in the prose, not in the query's output): the hidden
  computation S4 and S2 remove by construction. No S4 reply wrote an ANSWER line, so S4's prose-versus-program comparison is empty.
- The last-number rule cost nothing: no wrong S4 answer printed the gold anywhere in its stdout (list above). The Qwen questions with a reply cut
  at `max_tokens` are few (run facts above).

### Exploratory (not registered; from reading the wrong programs)
- Sonnet's S4 errors in run A are modelling errors written into code, with typed constants: on P2a it multiplies the evidence by the dataset's
  reliability though the question asks for no reliable dataset, and on P4 it treats events that share rows as independent (a product of
  typed probabilities). Code removes arithmetic slips; it does not supply the semantics.
- Qwen's S4 errors in run A are of the same kind: P5 disjunctions whose two events share an evidence row, treated as independent; P6a with the
  condition ("given ...") dropped; its S1 and S4 trade places question by question (McNemar counts above).
- Halstead and McCabe of S4 programs grow from run A to run B (the rules make the programs read the tables); they are not comparable with SQL
  or Datalog.

### Deviations from the registered plan
- `amend11.py` and `paper_s4.py` changed after the protocol commit: the H1 reading (next item), the markdown and run-facts writers, the format of
  p values, and the exploratory last-number and cut-reply checks. No reading, test, margin or measure changed.
- H1: the amendment says "one row, one numeric column". The first implementation required a single column, which made every answer of a query
  returning text columns beside the number "no answer"; after seeing that on partial S1 results it was read as "one row holding exactly one
  numeric cell". The single-column reading is reported beside it (`h1_strict` in `amend11_numbers.json`).
- The check that no API key appears in the committed records could not be run (a search for the key itself was refused by the session's
  permission rules, and passing it on a command line is against the key rule); the sandbox's environment holds no key (tested), and the records
  hold model text, tool output and usage only.

## Amendment 12: amendment 9's SQL arms and amendment 8's Datalog arms on qwen-3.8-27b (ILAAS)
Protocol `PROTOCOL.md` amendment 12 (`PROTOCOL12.at`, commit 83d590469; pre-run note 136817226), analysis `amend12.py` -> `results/amend12_analysis.txt`,
dev `results/amend12_dev.txt`, calls `results/calls_taxonomy_a12.txt`. All four arms on `qwen-3.8-27b` (ILAAS), temperature 0, 25 steps, same prompts as
amendments 8 and 9 (tokens by the server: S1 3,375, S1E 3,465, Q0 5,485, QG 5,730), NeuroLang `e3ff28833` (the head of the open PR #1485, so its
equivalences are in the syntax reference; not in master). Four concurrent clients; **0 LLM errors, 0 retries, no rerun**. Cells
`results/qwen38-27b-ilaas-a12-{s1,s1e,q0,qg}-fresh` and `-a12-{s1,s1e}-original`; Q0 and QG on the original set are amendment 11's cells (reused, marked).

### Per cell (accuracy and verifiable share, mean [95% CI over templates]; verifiable = self-contained SQL or declarative Datalog)
| cell | n | correct | verifiable | model calls | final-query lines | no answer |
|---|---|---|---|---|---|---|
| S1 fresh | 136 | 0.875 [0.80, 0.94] | 0.169 [0.07, 0.29] | 3.6 | 2.4 | 0 |
| S1E fresh | 136 | 0.890 [0.83, 0.94] | 0.721 [0.62, 0.81] | 5.2 | 10.1 | 2 |
| Q0 fresh | 136 | 0.941 [0.85, 1.00] | 0.963 [0.93, 0.99] | 4.7 | 1.7 | 1 |
| QG fresh | 136 | 0.971 [0.93, 1.00] | 0.993 [0.98, 1.00] | 4.2 | 1.6 | 0 |
| S1 original | 143 | 0.881 [0.78, 0.96] | 0.140 [0.04, 0.27] | 3.2 | 2.1 | 0 |
| S1E original | 143 | 0.902 [0.83, 0.96] | 0.790 [0.71, 0.87] | 4.9 | 10.2 | 0 |
| Q0 original (amend. 11) | 143 | 0.951 [0.86, 1.00] | 0.972 [0.94, 1.00] | 4.8 | 1.6 | 0 |
| QG original (amend. 11) | 143 | 0.986 [0.96, 1.00] | 0.986 [0.97, 1.00] | 4.5 | 1.5 | 0 |

Classes of the final program, fresh: S1 self-contained 23, typed constants 29, not self-contained 84; S1E 98, 22, 14, none 2; Q0 declarative 131,
hand-grounded 3, hybrid 1, none 1; QG declarative 135, hand-grounded 1. Accuracy and verifiable share per level and mean lines and calls per level are
in `results/amend12_analysis.txt`. S1E's mean lines by level (fresh): P1 1.0, P2 1.8, P3 6.2, P4 13.2, P5 14.6, P6 19.9, P7 12.1.

### Predictions of amendment 9, carried over (fresh, S1E - S1, paired by question)
1. Self-contained share **+0.551 [+0.435, +0.659]** (>= +0.30, interval above 0): **confirmed**. (Original: +0.650 [+0.514, +0.773].)
2. On P4-P7 accuracy changes by **+0.037 [-0.054, +0.128]**, the self-contained share by +0.683: accuracy rises less than the share (**confirmed**), and does not fall.
   All levels: accuracy +0.015 [-0.045, +0.076] (12 better, 10 worse); original +0.021 [-0.038, +0.080].
3. S1E lines on P4-P7 over P1-P2 = 10.5, Spearman with the level 0.79: **confirmed**. Effort: +1.6 model calls [+1.25, +2.06], +7.7 lines [+5.1, +10.6].
4. S1E below Q0 and QG on P5-P7 (point estimates, fresh): **confirmed** (below both; S1E - QG -0.117 [-0.200, -0.033]; S1E - Q0 -0.033 [-0.167, +0.117]).

### Amendment 8's primary readings (fresh), QG - Q0
Accuracy **+0.029 [-0.022, +0.101]** (6 better, 2 worse); declarative share **+0.029 [+0.000, +0.066]**. Original (Q0 and QG both amendment 11's): +0.035 [+0.000, +0.098]
and +0.014 [-0.014, +0.050]. The guidance gains little on this model because Q0 is already at 0.94 and 96% declarative.

### Cross-arm readings (fresh; the two checks differ)
Pairs, accuracy all levels / P5-P7, and verifiable share all levels (self-contained SQL vs declarative Datalog):
| pair | accuracy | accuracy P5-P7 | verifiable share |
|---|---|---|---|
| S1E - S1 | +0.015 [-0.044, +0.074] | +0.033 [-0.083, +0.150] | +0.551 [+0.442, +0.659] |
| QG - Q0 | +0.029 [-0.022, +0.103] | +0.083 [-0.017, +0.233] | +0.029 [+0.000, +0.066] |
| S1E - QG | **-0.081 [-0.130, -0.031]** | **-0.117 [-0.200, -0.033]** | **-0.272 [-0.371, -0.176]** |
| S1E - Q0 | -0.051 [-0.116, +0.022] | -0.033 [-0.167, +0.117] | **-0.243 [-0.353, -0.138]** |
| S1 - QG | **-0.096 [-0.152, -0.037]** | **-0.150 [-0.233, -0.067]** | **-0.824 [-0.918, -0.706]** |
| S1 - Q0 | -0.066 [-0.147, +0.015] | -0.067 [-0.233, +0.100] | **-0.794 [-0.891, -0.676]** |
On the original set (Datalog cells from amendment 11, not same-run) the signs and sizes agree (S1E - QG -0.084 [-0.136, -0.040]; S1E - Q0 -0.049 [-0.104, +0.007];
S1E - QG verifiable -0.196). "Self-contained" says the SQL alone reproduces the answer without typed probabilities, its probability logic being whatever SQL
was written; "declarative" says one PROB/EXPECT construct computes it. The rule made 72% of S1E's answers self-contained but 16% still carry typed constants
and 10% are not self-contained; the arms are not equal on the verifiability that matters for reading the program against the question.

### Where the calls go
Q0 fresh 5.7 tool calls per question (search_values 2.28, run_query 1.57, check_query 0.49, describe_predicate 0.32), 0.25 failed queries per question, 8
questions above 10 calls, 1 out of steps; QG 4.8 calls (search_values 1.90, run_query 1.23, check_query 0.57), 0.17 failed per question, 1 above 10. Almost all
query calls come before the first one that holds the answer (1.8 per question; 0.03 to 0.07 after). S1's tool calls: 497 on the fresh set (22 failed), S1E 766 (67 failed).
Reasoning tokens per question: S1 2,033 and S1E 2,172 (fresh); 6 and 4 replies cut at max_tokens (S1E and S1, fresh).

### Examples (fresh)
- **P1a-0** ("probability that the SMR test of RNF40 in multiancestry is evidence that RNF40 mediates AD"). S1: `SELECT * FROM test_evidence WHERE gene='RNF40' AND disease='AD'`,
  answer 0.0874 read off in its reasoning: correct, not self-contained. S1E: `SELECT te.prob * dr.prob ... JOIN dataset_reliable`: self-contained, **wrong** (0.0787), the rule made
  it multiply in a reliability factor the question does not ask for. QG: `ans(p) :- PROB[test_evidence('multiancestry','RNF40','AD')] = p`: correct.
- **P4a-5** (some target gene of Esketamine Hydrochloride has both QTL evidence and a causal SNP). S1: one query with nine typed numbers (0.0874, 0.8172, 0.5, 0.1, ...): correct,
  typed constants. S1E: still types 0.0874, 0.8172, 0.5, 0.1 inside `POWER(...)` and counts the genes by hand: **wrong** (0.7842 vs 0.7817). QG: one `PROB[exists(g; drug_target(...), test_evidence(_, g, 'AD'), snp_causal(_, g, 'AD'))]`: correct.
- **P5a-1** (LIPC has evidence in a brain dataset or in a reliable dataset). S1: its last query is `SELECT * FROM dataset_organ`, the answer composed in prose (not self-contained). S1E: a 5-line query
  `1 - EXP(SUM(LN(1 - CASE ...)))` with joins and a COALESCE: correct and self-contained, but the union is encoded as a CASE on the organ, not stated as a union. QG: `PROB[(exists(d; ...brain) | exists(d2; ...reliable))]`, one line,
  the union stated as in the question.
- **P5b-3** (EGFR or EPHA1 has evidence in a reliable dataset). S1: nine typed factors. S1E: a three-CTE query grouping by dataset, correct and self-contained (12 lines). QG: one line of `PROB[(...) | (...)]`.
  Same accuracy; the difference is the length and what a reader must check.

### Exploratory: qwen-3.8-27b against Qwen3.6-27B (no prediction; paired by question)
| cell | accuracy 3.8 - 3.6 | declarative / self-contained share | model calls |
|---|---|---|---|
| Q0 fresh | -0.015 [-0.037, +0.000] | +0.029 [-0.029, +0.087] | +0.29 |
| QG fresh | +0.015 [-0.043, +0.080] | +0.022 [-0.015, +0.066] | -0.39 |
| Q0 original | +0.000 [0, 0] (same answers on all 143) | +0.028 [-0.007, +0.068] | -0.25 |
| QG original | +0.014 [+0.000, +0.043] | +0.007 [-0.027, +0.047] | +0.20 |
| S1 original (old run) | +0.014 [-0.098, +0.137] | self-contained -0.224 [-0.322, -0.126] | |
The Datalog arms behave alike on the two models. The old S1 run (months older harness) was more often self-contained than the new run on this model (S1 original: 20 of 143 vs 52 of 143 for Qwen3.6).
S1E and fresh S1 have no Qwen3.6 run. **Replicates:** this amendment's S1 (fresh +0.007 [-0.052, +0.072]; original -0.014 [-0.048, +0.020]) and QG fresh (-0.007 [-0.022, +0.000]) against amendment 11's
runs agree within sampling, although ILAAS returns different tokens for identical temperature-0 requests.

### Deviations from the registered plan
- Numbered 12 (the request said 10; 10 and 11 were taken meanwhile). Amendment 9 never ran, so S1E on Qwen3.6 does not exist.
- **Datalog dev stopped by hand at 21 (Q0) and 20 (QG) of 44** (pre-run note, committed before any scored call); the SQL dev ran in full.
- Q0 and QG on the original set are amendment 11's cells, reused, not rerun (registered); every reading using them is marked secondary.
- Token counts come from the server (no Qwen3.8 tokenizer), as registered.
- No infrastructure failure: no `-rerun` folder. The heavy-job lock was held for all scored cells (about 6 h; the Datalog lanes ran at about 4.8 minutes a question under four clients).
- Engine errors seen (Q0: 2 internal errors and 7 "translation to Datalog" failures over 136 questions; QG: none of the first, 4 of the second) were **not triaged for root causes here**; none changed a final answer
  (each question went on to a program that ran). They are listed in `results/calls_taxonomy_a12.txt` for a separate engine session.

## Amendment 10: the ProvSQL arm S3 (Qwen3.6-27B), run unattended on Margaret
Protocol `PROTOCOL.md` Amendment 10 (`PROTOCOL10.at`, 2026-12-02); harness `provsql_agent.py`, classifier `classify_provsql.py`, analysis `amend10.py` -> `results/amend10_analysis.txt`, dev gate
`s10_devcheck.py`, prompt `results/prompts/s3_system_prompt.txt`; post hoc readings `amend10_alias.py` -> `results/amend10_alias_analysis.txt`. Cells
`results/qwen36-27b-s10-s3-{fresh,original}` (+ `fresh/dev`). No prediction is registered (Amendment 10: "the arm is descriptive"), so none is confirmed or refuted; every reading is reported.

### Run facts (Slurm logs `/scratch/dwasserm/nl_provsql/logs/s10_*`, `sacct`)
- Server: vLLM Qwen3.6-27B-FP8 on ampere, job 1003963 (`margpu010`), started 2026-12-03 23:02:50, cancelled by the cleanup job 1004234 at 2026-12-04 09:09:25 (10 h 06 min 35 s); the hopper job was cancelled by the select job 1004102 (done 23:07:27).
- Dev: job 1004231, 23:07:27 to 00:49:27 (1 h 42 min), one client; 44 of 44 records, 38 answered (gate OK, the scored cells then started), 34 correct. Scored: fresh 1004232 (00:49:27 to 08:24:10, 7 h 35 min) and original 1004233
  (00:49:27 to 09:09:24, 8 h 20 min), **one client each, two at once**, on `marg002`, code commit `cc7ce584f` (the amendment's harness; `arms.py` and `provsql_agent.py` changed later, for other amendments). The original cell ended one second before the cleanup cancelled the server: all 143 records are there.
- Records: 136 fresh, 143 original, 44 dev, as the question sets. **No `-rerun` folder, no retry (`usage.retries` empty everywhere), no `LLMError`, no harness exception, no query timeout (300 s), probabilities unchanged after every question (323 of 323).**
- **Truncated replies (`max_tokens` 8,000, as registered): 12 fresh, 14 original, 3 dev records hold at least one reply cut at 8,000 tokens**, the model still reasoning (mean output 7.8 k tokens per question, maximum 45 k). 19 of the 26 scored ones end at step 1 with no query run ("no query ran without error": 9 fresh, 10 original); 5 more end with several rows, and 2 original ones recovered and answered.
- Steps: 6.4 model calls per answer fresh, 6.6 original (Datalog Q0/QG 4.3 to 5.0). 4 fresh and 3 original questions reached the 25-step cap. Failed queries: 41 fresh, 47 original (syntax or name errors included).

### Accuracy by level (correct / n) and per cell (mean [95% CI over templates])
| cell | P1 | P2 | P3 | P4 | P5 | P6 | P7 | all |
|---|---|---|---|---|---|---|---|---|
| **S3 fresh** | 18/18 | 16/18 | 15/18 | 14/22 | 22/24 | 11/18 | 11/18 | **107/136 = 0.787 [0.69, 0.87]** |
| **S3 original** | 18/18 | 18/18 | 17/18 | 19/26 | 19/24 | 15/21 | 14/18 | **120/143 = 0.839 [0.78, 0.90]** |
| Q0 / QG fresh | | | | 22/22, 22/22 | 24, 22 /24 | 12, 14 /18 | 18, 18 /18 | 0.956 [0.87, 1.00] / 0.956 [0.88, 1.00] |
| Q0 / QG original | | | | 26/26, 26/26 | 23, 22 /24 | 15, 19 /21 | 18, 18 /18 | 0.951 [0.86, 1.00] / 0.972 [0.93, 1.00] |
| S1 original run | 18/18 | 13/18 | 18/18 | 23/26 | 20/24 | 17/21 | 15/18 | 124/143 |
| S2 original run | 18/18 | 17/18 | 16/18 | 23/26 | 20/24 | 13/21 | 17/18 | 124/143 (0.867 [0.78, 0.94]) |
Of S3's 29 wrong answers fresh, **24 are no answer** (12 with a truncated reply, 3 at the 25-step cap, 9 with several rows or no number) and 5 are wrong numbers; original: 23 wrong, **18 no answer** (12 with a truncated reply, 1 at the cap, 5 with several or no rows), 5 wrong numbers. S3 accuracy on answered questions: 107/112 = 0.955 fresh, 120/125 = 0.960 original.

### Paired accuracy, S3 - X (questions both have; 95% interval over templates, 10,000 draws, seed 5)
| X | fresh, all | fresh, P4-P7 | original, all | original, P4-P7 |
|---|---|---|---|---|
| QG (Amendment 8) | **-0.169 [-0.284, -0.051]** | **-0.220 [-0.397, -0.036]** | **-0.133 [-0.206, -0.063]** | **-0.202 [-0.301, -0.101]** |
| Q0 (Amendment 8) | **-0.169 [-0.284, -0.051]** | **-0.220 [-0.395, -0.024]** | **-0.112 [-0.206, -0.007]** | -0.169 [-0.302, +0.000] |
| original S2 (Datalog) | | | -0.028 [-0.112, +0.065] | -0.067 [-0.188, +0.081] |
| original S1 (SQL) | | | -0.028 [-0.127, +0.077] | -0.090 [-0.214, +0.043] |
Per level (QG, fresh): P4 -0.364 [-0.611, -0.125], P7 -0.389 [-0.667, -0.167], P1 0, P2 -0.111, P3 -0.167, P5 0.000, P6 -0.167 [-0.667, +0.500]; (QG, original): P4 -0.269 [-0.364, -0.192], P5 -0.125, P6 -0.190, P7 -0.222 [-0.500, 0.000]. Against S2 and S1, only
P4 (S2 -0.154 [-0.278, -0.067]) and P2 vs S1 (+0.278 [0.000, +0.667]) leave 0.
Reading: on Qwen3.6 with this harness the probabilistic SQL is **below the Datalog arms of Amendment 8** (significantly, both sets, QG; Q0 too except original P4-P7), and **not distinguishable from the original S1 and S2 runs**. The gap is the no-answers (truncated replies, several-row finals),
not wrong numbers; against the same model's S3 answers where one was produced (95.5% correct) it is small. The same arm on qwen-3.8-27b (Amendment 14) scored 0.941 and 0.895 (a different model and server, unpaired, with `max_tokens` 8,000 as here: there the model did not run out of tokens).

### Declarative share (registered classifier `classify_provsql.py`, primary)
S3 fresh: declarative 102 (75%), hand-grounded 5, hand-coded 4, **hybrid 1**, none 24. Original: declarative 113 (79%), hand-grounded 4, hand-coded 5, **hybrid 3**, none 18. Paired, fresh: S3 - QG -0.221 [-0.331, -0.116], S3 - Q0 -0.184 [-0.288, -0.080]; original: S3 - QG -0.189 [-0.281, -0.105],
S3 - Q0 -0.154 [-0.243, -0.070], **S3 - original S2 +0.161 [+0.029, +0.298]** (38 better, 15 worse). The shortfall against Datalog is again largely the no-answers (18% and 13%): among answered S3 queries, 102/112 (91%) and 113/125 (90%) are declarative.
Computed / plugged-in / hidden: S3 computed 112 (82%) fresh and 125 (87%) original, none 24 and 18, **hidden 0 by construction**; S1 (original run) computed 52 (36%), plugged-in 25 (17%), hidden 65 (45%), none 1.

### M1-M6 of the final query (ours, Amendment 10), mean over answers with a final query
| cell | M1 chars | M2 lines | M3 joins | M4 sub-SELECTs | M5 aggregates | M6 arithmetic |
|---|---|---|---|---|---|---|
| S3 fresh | 261.0 | 6.3 | 1.3 | 1.2 | 0.1 | 0.1 |
| S3 original | 265.2 | 6.6 | 1.3 | 1.2 | 0.1 | 0.1 |
| S1 original run | 262.2 | 7.1 | 0.4 | 1.3 | 0.5 | 3.6 |
Datalog (M1, M2 only): QG 143 and 145 characters, 1.1 lines; Q0 152 characters, 1.4 lines. S3 holds the probability logic in ProvSQL (arithmetic operators 0.1 against S1's 3.6; the 0.6 to 0.7 in P7 are the `expected(...)` queries), but its queries are longer than the Datalog ones and carry the joins.

### Time and GPU cost
Per answer: S3 model 199.2 s (fresh) and 208.6 s (original), tool 0.3 s and 0.2 s, wall 200.5 s and 209.7 s; QG model 560 s and 476 s, tool 49 to 54 s, wall 664 s and 587 s; Q0 model 293 s and 343 s, wall 421 s and 459 s. Client-side GPU (model) seconds per correct
answer: S3 253 and 249; QG 586 and 490; Q0 307 and 361. Server job: 10 h 06 min 35 s = 36,395 GPU-seconds (one GPU) over 261 correct answers (dev 34, fresh 107, original 120) = **139 s per correct answer**, 160 s counting the scored cells only (227); includes the vLLM start and idle time. The 25-step dev and scored questions are slow here
(about 200 s per answer against 14 s for Qwen3.8 on ILAAS) because of the long reasoning on one shared GPU server with two clients.

### Refusals and timeouts
ProvSQL refused a query on 3 fresh and 3 original questions (mechanical list in `amend10_analysis.txt`, section 6): `AND`/`OR`/`NOT` on `uuid` instead of `&`, `|`, `cond` (5 of the 6 questions) and "subquery over a provenance-tracked relation not supported here" (1, original P5a-3). Final answers: correct on 5 of the 6; fresh P4a-1 (refused twice, no final reply after 25 steps): no answer. **No query ran out of time.**

### Hand check of 20 answers (seed 20261202, the amendment's)
Drawn with `np.random.default_rng(20261202).choice` over the 237 answered records of both cells, sorted by (cell, id) (the recorded draw is in `amend10_alias.py`); each final SQL read against the question and classified by hand before the script's classes for them were printed.
Hand: all 20 declarative. **Agreement with `classify_provsql.py`: 19 of 20.** The one disagreement, **fresh P3a-3**, is the script's *hybrid* for `SELECT probability_evaluate(provenance()) AS prob FROM (SELECT DISTINCT 1 ...)`: the alias `AS prob` (below). One remark on an agreement: original P5d-3 ("brain QTL dataset, or at least two QTL datasets")
runs only the brain disjunct and still matches the gold (0.23995), so the question's second disjunct was dropped and the answer is right on this gene's data; the classifier's label (declarative) concerns the form, not this.

### Alias-aware variant (POST HOC, flagged; the registered classifier above is primary)
Defect found by claude-72 in Amendment 14: `classify_provsql.py` reads the word `prob` as a read of the column `prob`, so `AS prob` makes a declarative query hybrid. `amend10_alias.py` (the approach of `amend14.py`: `AS prob` renamed `AS p` before the registered classifier is called; nothing else changes) counts the alias in
**1 of 136 fresh and 3 of 143 original** Qwen3.6 S3 records (all four classed hybrid by the registered rule, all four correct; there are no other hybrids). Variant declarative: **103 (76%) fresh, 116 (81%) original** against 102 (75%) and 113 (79%) registered. Paired declarative share with the variant: S3 - QG -0.213 [-0.319, -0.109] fresh,
-0.168 [-0.246, -0.093] original; S3 - Q0 -0.176 [-0.279, -0.072], -0.133 [-0.207, -0.062]; S3 - original S2 +0.182 [+0.062, +0.313] (P4-P7 +0.202 [+0.023, +0.396]). The alias is almost absent in Qwen3.6's S3 (against 25 and 30 on qwen-3.8-27b), so the variant changes no reading's sign or significance.

### Deviations and disclosures
- **The runs finished unattended, and the dated pre-run note about the alias that was promised before any run was not added before the runs.** The alias-aware variant is therefore post hoc; the registered classifier is the primary reading, and the variant changes four records.
- The registered readings and the classifier were not edited; `amend10.py` was run as it stood.
- The accuracy shortfall is a property of the registered setting (`max_tokens` 8,000 with a reasoning model, 25 steps): 26 scored records have a truncated reply, 19 of them end without a query. The amendment did not predict this and did not register a rerun for truncation (only for infrastructure failures); none was done. A larger token cap or a non-thinking mode would be a new amendment.
- Two clients at once, as registered; dev with one. No rerun, no retry, no `LLMError`, no timeout; no key involved (Qwen needs none; records checked for key patterns: none).
- Hand-check draw: the amendment states seed 20261202 but not the population; the one of `amend14.py` is used (answered records of both cells, sorted by (cell, id)); the population differs from Amendment 14's, so the 20 answers do too.
- Margaret: `/scratch/dwasserm/nl_provsql/` (22 GB: `agentdb` template 6.8 GB, `agentdb_mesh_C` and `_E` 6.8 GB each, `venv` 579 MB, `code` 36 MB, `a14`, `a16`, `logs`, `results`, ...) is kept: Amendment 16 needs its `agentdb` and Amendment 17 may use the venv.

## Amendment 14: the ProvSQL arm S3 on qwen-3.8-27b (ILAAS), run from Margaret CPU nodes
Protocol `PROTOCOL.md` amendment 14 (`PROTOCOL14.at`, commit f536ff228; dev commit 5b050f75c), analysis `amend14.py` -> `results/amend14_analysis.txt`, dev
`results/amend14_dev.txt`, cells `results/qwen38-27b-ilaas-s3-{fresh,original}` (+ `fresh/dev`). The harness, prompt (`s3_system_prompt.txt`), classifier and dev gate are
Amendment 10's, byte for byte (`git diff fcef41c96 HEAD` empty for them); only the environment changes (`qwen-3.8-27b`, ILAAS, `max_tokens` 8,000). The clients ran on
Margaret `normal` nodes (job 1008489 dev, 1008490 fresh, 1008491 original; two clients at once), each with its own PostgreSQL 18.7 + ProvSQL 1.14.0 server on a copy of the read-only
template. **No LLM error, no rerun, no retry; probabilities unchanged after every question (279 of 279).** The model is not Qwen3.6-27B: Amendment 10's readings are carried over to a
new model (Amendment 10 registered no prediction, so none is judged here). The dev run answered 44 of 44 (gate OK; 43 correct, 3 questions with a ProvSQL refusal, all three final answers correct).

### Per cell (accuracy and verifiable share, mean [95% CI over templates]; verifiable = S3 declarative (registered classifier), self-contained SQL, declarative Datalog: different checks)
| cell | n | correct | verifiable | model calls | no answer |
|---|---|---|---|---|---|
| **S3 fresh** | 136 | 0.941 [0.88, 0.99] | 0.765 [0.69, 0.84] | 4.1 | 4 |
| S1 fresh | 136 | 0.875 [0.81, 0.94] | 0.169 [0.07, 0.29] | 3.6 | 0 |
| S1E fresh | 136 | 0.890 [0.83, 0.94] | 0.721 [0.62, 0.81] | 5.2 | 2 |
| Q0 fresh | 136 | 0.941 [0.85, 1.00] | 0.963 [0.93, 0.99] | 4.7 | 1 |
| QG fresh | 136 | 0.971 [0.93, 1.00] | 0.993 [0.98, 1.00] | 4.2 | 0 |
| S4 run B fresh | 136 | 0.926 [0.88, 0.97] | - | 3.4 | 0 |
| **S3 original** | 143 | 0.895 [0.84, 0.95] | 0.713 [0.64, 0.79] | 4.0 | 8 |
| S1 / S1E original | 143 | 0.881 / 0.902 | 0.140 / 0.790 | 3.2 / 4.9 | 0 / 0 |
| Q0 / QG original | 143 | 0.951 / 0.986 | 0.972 / 0.986 | 4.8 / 4.5 | 0 / 0 |
| S4 run A / run B original | 143 | 0.902 / 0.902 | - | 3.3 | 0 |
| S0 original | 143 | 0.056 | - | 1.0 | 2 |
| S2-orig original | 143 of 143 | 0.867 [0.75, 0.96] | 0.657 [0.51, 0.78] | 7.6 | 4 |
(S2-orig is amendment 13's. It was at 139 of 143 when first analysed; update 2026-12-03: rerun on all 143 once amendment 13 completed, `results/amend14_analysis.txt` regenerated, the S2-orig rows now read 143. The other rows are unchanged up to the third decimal of some bootstrap interval ends.)

S3 by level, fresh: P1 18/18, P2 18/18, P3 18/18, P4 22/22, P5 23/24, P6 14/18, P7 15/18. Original: 18/18, 17/18, 18/18, 24/26, 20/24, 14/21, 17/18.
Of S3's 8 wrong answers on the fresh set, 4 are no answer (3 on P7, 1 on P5: several rows returned or no number) and 4 are wrong numbers (all P6, conditional questions).

### Paired accuracy, S3 - X (same model, questions both have; 95% interval over templates)
| X | fresh, all levels | fresh, P4-P7 | original, all levels | original, P4-P7 |
|---|---|---|---|---|
| S1 | +0.066 [-0.007, +0.138] | +0.085 [-0.024, +0.183] | +0.014 [-0.068, +0.105] | +0.011 [-0.115, +0.151] |
| S1E | +0.051 [-0.029, +0.123] | +0.049 [-0.075, +0.159] | -0.007 [-0.067, +0.053] | +0.000 [-0.094, +0.094] |
| Q0 | +0.000 [-0.087, +0.101] | +0.000 [-0.143, +0.167] | -0.056 [-0.128, +0.027] | -0.079 [-0.190, +0.054] |
| QG | -0.029 [-0.090, +0.022] | -0.061 [-0.155, +0.013] | -0.091 [-0.150, -0.042] | -0.135 [-0.218, -0.065] |
| S4 (run B) | +0.015 [-0.058, +0.080] | +0.012 [-0.107, +0.113] | -0.007 [-0.073, +0.067] | +0.000 [-0.106, +0.110] |
| S4 (run A) | | | -0.007 [-0.059, +0.048] | +0.000 [-0.082, +0.083] |
| S2-orig | | | +0.028 [-0.043, +0.108] (143; 139 first) | +0.045 [-0.068, +0.167] |
| S0 | | | +0.839 [+0.725, +0.923] | +0.798 [+0.627, +0.913] |
Reading: a probabilistic SQL answers as accurately as the Datalog arm without guidance (fresh: identical, 128 of 136), and more accurately than plain SQL by 0.07 on the fresh
set (the interval touches 0), but the guided Datalog arm is above it, significantly on the original set (-0.091 [-0.150, -0.042]; P5-P7 -0.159 [-0.263, -0.076]). Against the code interpreter (S4)
and S1E, no difference. The gap to QG is concentrated in P6-P7 (conditionals and expected counts).

### Verifiable share (registered classifier, `classify_provsql.py`)
S3 fresh: declarative 104 (76%), hand-grounded 1, hybrid 27 (20%), none 4. Original: declarative 102 (71%), hand-coded 1, hand-grounded 1, hybrid 31 (22%), none 8. Hidden: 0 by construction;
computed 131 (96%) fresh, 135 (94%) original, plugged-in 1 (fresh). Paired verifiable share S3 - X, fresh: S1 +0.596 [+0.435, +0.725]; S1E +0.044 [-0.065, +0.149]; Q0 -0.199 [-0.287, -0.109];
QG -0.228 [-0.304, -0.152]; original: S1 +0.573, S1E -0.077 [-0.162, 0.000], Q0 -0.259, QG -0.273, S2-orig +0.056 [-0.111, +0.241] (the checks differ, as in Amendment 12).

**Classifier defect found after the run (reported, not fixed in `classify_provsql.py`).** The registered classifier tests `\bprob\b` in the final query to detect a read of the column `prob`, so
the alias `AS prob` (`SELECT probability_evaluate(provenance()) AS prob`) makes a declarative query hybrid. 25 fresh and 30 original records carry that alias. The hand check of 20 answers (seed
20261202, the classes recorded by hand before the script's output for them was read) agrees with the script on **17 of 20**; the 3 disagreements (original P4b-2, P4d-5, P5c-3) are this alias. A post hoc
variant that ignores `AS prob` (reading 8b of `amend14.py`, beside the registered numbers, never instead of them) gives declarative **129 (95%) fresh and 131 (92%) original**; then S3 - S1E is
+0.228 [+0.119, +0.341] (fresh) and +0.126 [+0.042, +0.218] (original), S3 - Q0 -0.015 [-0.075, +0.037] and -0.056 [-0.095, -0.020], S3 - QG -0.044 [-0.101, 0.000] and -0.070 [-0.129, -0.020].
All 27 fresh and all 31 original registered "hybrids" are correct answers. The two sessions should decide whether Amendment 10's classifier (its own file) is fixed before its Qwen3.6 run.

### Measures, time, refusals
M1-M6 of the final query, fresh: S3 288 characters, 7.7 lines, 1.4 joins, 1.7 sub-SELECTs, 0.1 aggregates, 0.1 arithmetic operators; S1 122 / 2.4 / 0.1 / 0.3 / 0.1 / 2.4; S1E 347 / 10.1 / 1.3 / 1.9 / 1.3 / 6.2
(Datalog: 144 and 146 characters, 1.7 and 1.6 lines). S3 holds the probability logic in ProvSQL, so it has no arithmetic left (like Datalog) but longer queries than S1 (joins, sub-SELECTs, as S1E). Model time per answer: S3
14.3 s (fresh), S1 36.4, S1E 42.1, Q0 55.6, QG 48.5; wall per answer S3 15.5 s against 143.9 s for QG (the engine's tool time is 46 to 57 s, ProvSQL's 0.2 s). No GPU cost applies on ILAAS.
ProvSQL refused a query on 6 fresh and 9 original questions (an uuid used with `AND`/`OR`/`NOT` instead of `&`, `|`, `cond`; "subquery over a provenance-tracked relation not supported"; "DISTINCT on aggregate
results not supported"; `provenance()` on a table without provenance): the model rewrote and the final answer was correct in all but one (fresh P6b-0). No timeout.
Replicates (amendment 11's S1 and QG fresh): S3 - S1 (a11) fresh +0.074 [-0.022, +0.179], S3 - QG (a11) -0.037 [-0.097, +0.015], S3 - S1 (a11) original +0.000.

### Examples (S3, original and fresh)
- Fresh P1a-0, "probability that the SMR test of gene RNF40 in dataset multiancestry is evidence that RNF40 mediates AD": `SELECT probability_evaluate(provenance()) FROM test_evidence WHERE gene = 'RNF40'
  AND dataset = 'multiancestry' AND disease = 'AD'` (3 steps, 5 s, 0.0874, correct; declarative).
- Original P6a-1, "given that PSMB9, a target of Bortezomib, has evidence in a blood dataset, ... Bortezomib targets a gene with evidence in a reliable QTL dataset": a single
  `SELECT probability_evaluate(a | b) AS p FROM (SELECT (SELECT provenance() FROM (SELECT DISTINCT 1 ...) x) AS a, (SELECT provenance() FROM (...) y) AS b) e`, the conditional of ProvSQL (6 steps, answer 0.878,
  gold 0.976: **wrong**; declarative in form, but the event `a` is restricted to blood datasets, which the question does not ask for).
- Original P7b-1, "expected number of target genes of Enalapril Maleate with evidence in a reliable dataset": `SELECT expected(COUNT(*)) FROM (SELECT DISTINCT g.gene FROM drug_target g JOIN test_evidence te ... JOIN dataset_reliable dr ...) x`
  (3 steps, 9.7 s, correct): the same shape as the Datalog `EXPECT`.

### Deviations
- The classifier defect above (found by the hand check after the run; the registered numbers are primary and unchanged). `amend14.py` gained the hand check and the variant after the run (readings 8a, 8b), both flagged.
- Amendment 13's S2-orig was not complete (139 of 143) when first analysed; the readings were rerun on all 143 once it completed (update of 2026-12-03 above).
- Margaret: a key-prefix check wrote the prefix for a second to a file in `/dev/shm` (memory, removed at once); no key was written anywhere else.
- Nothing else: no harness change, no rerun, no LLM error, 2 clients throughout.

## Amendment 13: the qwen-3.8-27b cells that replace the remaining Qwen3.6-27B runs (S0, S2 on the original engine)
- **Model and route:** qwen-3.8-27b on ILAAS, as amendments 11 and 12. NeuroLang `9848159f5` (pinned by content: the Margaret copy of the original
  Qwen3.6 S2 run has no `.git`; see `PROTOCOL.md`), `results/check_lifted_a13.txt`: 170 questions exact, 0 mismatches or refusals.
- **Run:** one driver (`amend13_runs.py scored`), one heavy-job lock turn, started 3 December about 17:20 once Amendment 12's lock was released (its three
  leftover wait-loops, which matched `pgrep -f amend12_runs.py` forever, had to be stopped by their session first), ended 21:45; three lanes (S2-orig
  first half, S2-orig second half, S0), never more than four ILAAS clients in total: Amendment 12 had ended before this driver started, and Amendment 14's S3 run (two clients, another session) overlapped it. Client-hours: S0 1.4, S2-orig 7.2.
- **Failures:** 0 `LLMError`, 0 retried requests, no infrastructure rerun (the `rerun` phase had nothing to rerun). S0: 2 replies cut at `max_tokens`
  (no `ANSWER:` line, counted wrong). S2-orig: 4 questions with no answer (3 after the 25 steps, 1 `No valid query after 25 steps`), 3 replies cut at
  `max_tokens`; they are counted wrong and declared "none" by the classifier. Prompt tokens by the server: S0 3,338, S2-orig 4,572
  (`results/prompts/tokens_s13.txt`).
- Cells: `results/qwen38-27b-ilaas-s0-original/S0.jsonl` (143), `-s2orig-original/S2.jsonl` (71) and `-s2orig-original-r/S2.jsonl` (72: the second half).
  Analysis: `amend13.py` -> `results/amend13_analysis.txt`, `results/amend13_numbers.json`. Reading 3 reads Amendment 12's cells
  `qwen38-27b-ilaas-a12-q0-fresh` and `-a12-qg-fresh` (136 each), which this amendment did not run.

**Reading 1, S0 (the model alone), original set.** Accuracy 0.056 [0.000, 0.126] (8 of 143): P1 4/18, P6 4/21, P2 P3 P4 P5 P7 0.

**Reading 2, original set** (correct = within 1e-3, P7 1%; intervals resample templates; paired by question):

| Cell | Accuracy | Declarative share | Classes (declarative / hybrid / hand-grounded / none) |
|---|---|---|---|
| S2-orig (NeuroLang `9848159f5`, no guidance) | 0.867 [0.753, 0.959] | 0.657 [0.514, 0.790] | 94 / 28 / 17 / 4 |
| Q0 (amendment 11, e3ff28833) | 0.951 [0.858, 1.000] | 0.972 [0.937, 1.000] | 139 / 2 / 2 / 0 |
| QG | 0.986 [0.957, 1.000] | 0.986 [0.965, 1.000] | 141 / 0 / 2 / 0 |

| Difference | Accuracy | Declarative share |
|---|---|---|
| S2-orig − Q0 | −0.084 [−0.160, −0.021] (0 better, 12 worse; McNemar p = 0.0005) | −0.315 [−0.443, −0.197] (0 better, 45 worse) |
| QG − S2-orig | +0.119 [+0.040, +0.216] (17 better, 0 worse; p < 0.0001) | +0.329 [+0.208, +0.457] (47 better, 0 worse) |

Per level, S2-orig − Q0 accuracy: P3 −0.056, P5 −0.125, P6 −0.190, P7 −0.222; P1, P2 and P4 0. QG − S2-orig: P3 +0.056, P5 +0.167, P6 +0.381, P7 +0.222.

**Reading 3, fresh set (amendment 12's cells), Q0 against QG.** Q0 fresh 0.941 [0.846, 1.000], declarative 0.963 (131 / 1 hybrid / 3 hand-grounded /
1 none); QG fresh 0.971 [0.934, 1.000], declarative 0.993. QG − Q0: accuracy +0.029 [−0.022, +0.103] (6 better, 2 worse; McNemar p = 0.289);
declarative +0.029 [+0.000, +0.066] (5 better, 1 worse); P6 +0.167 [−0.167, +0.667].

**Reading 4, hidden / plugged in / computed (`classify_sql.py`) and the "by hand" share, original set.**
- S1 (SQL arm; amendment 11): computed (self-contained) 22 (15%), hidden (not self-contained) 87 (61%), plugged in (typed constants) 34 (24%).
- By hand (hidden, or M5 > 0): S1 0.832 [0.706, 0.933] (143); **S2-orig 0.194 [0.087, 0.333] (139 answers with a program)**; Q0 0.014 [0.000, 0.043]; QG 0.000.

**Reading 5, `measures_code.py` shares, original set** (M5 > 0 / IS > 0 / neither; S0 has no program):

| Cell | M5 > 0 | IS > 0 | neither |
|---|---|---|---|
| S2-orig (139) | 0.194 | 0.187 | 0.676 |
| Q0 (143) | 0.014 | 0.021 | 0.972 |
| QG (143) | 0.000 | 0.014 | 0.986 |
| S1 (143) | 0.245 | 0.524 | 0.441 |

**Reading 6, P7 of S2-orig.** 17 of 18 answered, 14 right; 16 of 18 are expected counts written as one `PROB` per element and summed (`EXPECT` does not exist
on that engine), 13 of them right; 0 are classed `hand-coded` (they are `hybrid`: the classifier reads the sum as arithmetic on `PROB` values).

**Predictions** (`PROTOCOL.md`, Amendment 13), whichever way:
1. S0 below 10% accuracy: **held** (0.056).
2. S2-orig below Q0 in declarative share: **confirmed** (−0.315, the interval excludes 0).
3. S2-orig below Q0 in accuracy, QG above S2-orig in both: **confirmed** (−0.084; +0.119 and +0.329).
4. By-hand share of S2-orig above Q0's: **confirmed** (0.194 against 0.014).
5. At least 9 of 18 P7 answers of S2-orig are one `PROB` per element: **confirmed** (16 of 18).

**Falsification criterion** (S2-orig's declarative share within 5 points of Q0's would leave the claim unsupported on this model): the difference is 31.5
points, so the claim that the engine fixes and `EXPECT`, not the model, moved the answers to the declarative form is **supported on qwen-3.8-27b**, as on
Qwen3.6-27B (S2-orig 0.657 here against 0.63 there).

**Notes.** The by-hand and `measures_code` shares for S2-orig are over the 139 answers with a program; the 4 questions without an answer are excluded
there, not counted as by-hand. The S2-orig cell was run with the syntax reference of the old NeuroLang, which differs from Q0's (disclosed in the amendment).

## Amendment 15: Sonnet 5.5 on the SQL (S1), explicit SQL (S1E) and ProvSQL (S3) arms, through the Anthropic API
Protocol `PROTOCOL.md` amendment 15 (`PROTOCOL15.at`, commit 9b75436fb), analysis `amend15.py` -> `results/amend15_analysis.txt`, dev `results/amend15_dev.txt`,
cells `results/sonnet55-anthropic-{s1,s1e,s3}-{fresh,original}` (+ `fresh/dev`). Model `claude-sonnet-5-5` on the Anthropic API (Inria key), route switch
`PQ_PROVIDER=anthropic` in `arms.py` (OpenRouter and ILAAS routes unchanged); prompts, harness, classifiers and questions are those of Amendments 9 and 10 byte for byte.
Differences from the OpenRouter route (in the amendment): no temperature sent (Sonnet 5.5 rejects it), thinking at the model's default, thinking blocks sent back,
prompt caching on the same prefix, cost = tokens at list price.
**Run facts.** Preflight (one request) OK locally and from a Margaret compute node. Dev on the 44 fresh dev questions: S1 43/44, S1E 41/44, S3 43/44 (S3 gate OK,
44/44 answered); cached input 92–94%; estimated bill per question 0.74–0.87 of the registered estimate, under the 2x stop. Scored: S1 and S1E on this Mac (two lanes,
one heavy-lock turn), S3 on Margaret `normal` (jobs 1010084 fresh, 1010085 original, marg001); at most 4 clients. **No LLM error, no retry (429/529), no truncated reply,
no cap reached, no rerun**; S3's probabilities unchanged after every question (279/279). One S3 original record has no answer (P7b-1: the last successful query
explored `drug_target` after the answer; not an infrastructure failure, so not rerun). Another session edited `arms.py` (Amendment 16, `PQ_MESH`) in the shared
checkout during the runs, uncommitted; with `PQ_MESH` unset it adds nothing, the S1/S1E processes had imported `arms.py` before the edit, and the prompt prefix is
the same in every local cell (smallest input per call 4,885 tokens for S1 and 5,085 for S1E, fresh and original alike); S3 ran from the archived commit. The dry
checks of the route are `amend15_dry_route.py` and `amend15_dry_loop.py`; the readings are also in `results/amend15_numbers.json` (`results`).

**Spend** (tokens at list price, 2/10 USD per M; bill estimated with the cache prices, 0.10 per M cache reads, 2.50 per M writes; cached = share of input read from cache)
| cell | n | list USD | est. bill USD | list per question | cached | cap |
|---|---|---|---|---|---|---|
| S1 fresh / original | 136 / 143 | 4.24 / 4.33 | 1.53 / 1.60 | 0.031 / 0.030 | 93% | 10 |
| S1E fresh / original | 136 / 143 | 6.15 / 6.52 | 1.97 / 2.08 | 0.045 / 0.046 | 93% | 15 |
| S3 fresh / original | 136 / 143 | 4.80 / 5.16 | 1.26 / 1.40 | 0.035 / 0.036 | 95% | 12 |
| dev (S1, S1E, S3 fresh) | 3 x 44 | 1.36 + 1.97 + 1.61 | 0.50 + 0.63 + 0.43 | | 92–94% | 3.0 / 3.5 / 3.0 |
| **total** (with 2 preflights) | | **36.1** | **11.4** | | | |

### Per cell (accuracy and verifiable share, mean [95% CI over templates]; verifiable = S3 declarative (registered classifier), S1/S1E self-contained SQL, Datalog declarative: different checks)
| cell | n | correct | verifiable | model calls | no answer |
|---|---|---|---|---|---|
| **S3 fresh** | 136 | 0.971 [0.93, 1.00] | 0.912 [0.84, 0.97] | 2.4 | 0 |
| **S1 fresh** | 136 | 0.963 [0.90, 1.00] | 0.081 [0.02, 0.15] | 2.2 | 0 |
| **S1E fresh** | 136 | 0.963 [0.90, 1.00] | 0.904 [0.82, 0.97] | 3.2 | 0 |
| S4 run B fresh | 136 | 0.934 [0.87, 0.99] | - | 2.2 | 0 |
| **S3 original** | 143 | 0.972 [0.94, 0.99] | 0.930 [0.87, 0.98] | 2.5 | 1 |
| **S1 / S1E original** | 143 | 0.965 / 0.944 | 0.077 / 0.867 | 2.1 / 3.2 | 0 / 0 |
| S1 old (OpenRouter) original | 143 | 0.958 | 0.091 | 2.1 | 0 |
| S2 / run A / run B original | 143 | 0.993 / 1.000 / 1.000 | 0.783 / 0.881 / 0.993 | 3.4 / 2.8 / 3.1 | 0 |
| S4 run A / run B original | 143 | 0.874 / 0.902 | - | 2.5 / 2.2 | 0 |
| S0 original | 143 | 0.042 | - | 1.0 | 0 |
By level, fresh: S3 P1 18/18, P2 18/18, P3 15/18, P4 22/22, P5 23/24, P6 18/18, P7 18/18; S1 18, 14, 18, 21/22, 24, 18, 18; S1E 18, 14, 18, 22, 24, 18, 17/18.
The new S1 matches the old OpenRouter S1 on the original set (accuracy +0.007 [-0.033, +0.041], self-contained share -0.014 [-0.068, +0.027]): the route change
leaves the arm where it was.

### Amendment 9's readings on Sonnet (S1E − S1, paired)
- Self-contained share, fresh (primary): **+0.824 [+0.721, +0.913]** (113 better, 1 worse); original +0.790 [+0.685, +0.880]. On P4–P7: +0.768 fresh, +0.742 original.
- Accuracy, fresh: **+0.000 [-0.022, +0.022]** (2 better, 2 worse); original -0.021 [-0.047, +0.000]. P4–P7: +0.000 [-0.037, +0.036] fresh, -0.034 [-0.070, +0.000] original.
- Effort: +0.99 model calls per question (fresh), final queries +1.4 lines and +117 characters. Typed constants: S1E 8 fresh (4 non-integer) and 13 original
  (3 non-integer), S1 9 and 6.
- **Predictions:** 1 (self-contained share ≥ +0.30, interval above 0) **confirmed**; 2 (P4–P7 accuracy difference below the self-contained difference) **confirmed**,
  accuracy does not fall on the fresh set; 3 (S1E lines P4–P7 at least twice P1–P2, rank correlation ≥ 0.7) **confirmed** (ratio 3.60, ρ 0.79); 4 (S1E below
  Q0 and QG on P5–P7, fresh) **not testable**: Sonnet has no fresh Q0/QG cell. Substitute on the original set, not the prediction: S1E P5–P7 0.968 against
  S2 0.984, run A 1.000, run B 1.000 (below all three, point estimates; differences -0.016 to -0.032, intervals touching 0).

### Amendments 10 and 14's readings on Sonnet (S3)
- **Accuracy:** S3 0.971 fresh, 0.972 original. Paired, fresh: S3 − S1 +0.007 [-0.053, +0.085], S3 − S1E +0.007 [-0.052, +0.082], S3 − S4 run B +0.037 [-0.029, +0.116].
  Original: S3 − S1 +0.007 (P4–P7 -0.045 [-0.084, -0.011]), S3 − S1E +0.028, S3 − S2 -0.021 [-0.051, +0.007], S3 − run A -0.028 [-0.054, -0.007] and S3 − run B -0.028 [-0.055, -0.007],
  S3 − S4 run A +0.098 [+0.000, +0.213], run B +0.070 [-0.007, +0.163], S3 − S0 +0.930.
- **Verifiable share (registered classifier, primary):** S3 declarative 124/136 (91%) fresh (11 hybrid, 1 hand-coded), 133/143 (93%) original (9 hybrid, 1 none).
  Paired: S3 − S1 +0.831 [+0.724, +0.926] fresh; **S3 − S1E +0.007 [-0.103, +0.123] fresh, +0.134 [+0.024, +0.262] on P4–P7**; original S3 − S1E +0.063
  (P4–P7 +0.157 [+0.011, +0.333]), S3 − S2 +0.147 [-0.021, +0.331] (P4–P7 +0.303), S3 − run A +0.049 [-0.080, +0.200], **S3 − run B -0.063 [-0.128, -0.007]**.
  *Alias-aware variant (post hoc, Amendment 14's):* no Sonnet S3 query uses the alias `AS prob`, so the variant equals the registered classifier (124 and 133).
- **Shares and M1–M6:** S3 computed 100% fresh, 99% original (hidden 0 by construction); S1 computed 8%, hidden 85–88%; S1E computed 87–90%, hidden 4%,
  plugged-in 6–9%. Final queries: S3 249 characters, 1.5 lines, 1.5 joins, 1.5 sub-SELECTs, 0.2 arithmetic operators (fresh); S1E 276 characters, 2.6 lines,
  1.8 aggregates, 3.8 arithmetic operators; S1 159 characters, 1.2 lines.
- **Time:** S3 5.7 s of model time per answer (wall 6.8 s, 2.4 calls), S1 7.6 s, S1E 9.6 s (fresh; original alike). No GPU cost (API).
- **Refusals and timeouts:** one ProvSQL refusal per set (fresh P4a-4 `provenance()` on a table without provenance; original P6c-2 `uuid & uuid`), both final
  answers correct; no timeout.
- **Hand check** (20 S3 answers, seed 20261202, labelled before the script's classes were read): **18/20 agree**. The two others (fresh P3a-5, original P5a-0)
  were labelled hand-coded by hand and hybrid by the script; both agree that they are not declarative (see below).
- **Where S3 fails** (read after the analysis, descriptive): 4 fresh and 4 original wrong answers. **6 of the 8 computed the right probability** but returned it
  with a trailing column (`*` over `SELECT DISTINCT 1`, `1 AS k`, `count(*)`), and the strict harness reads the row's *last* numeric value (Amendment 10's rule):
  the answer became 1. The other two ended on an exploration query (`SELECT * FROM dataset_reliable ...`, `... drug_target ...`). The rule is the registered one
  and is not changed; reading the probability column instead would give 135/136 and 142/143 (post hoc, not a reading).

**Missing comparisons.** No Sonnet S0, S2, Q0 or QG cell on the fresh set: amendment 9's prediction 4 and every S3 − Datalog comparison on the fresh set are not
available; they are read on the original set only (against S2, run A and run B, all OpenRouter, 27 Nov engine or master).

## Amendment 17: Sonnet 5.5 on the NeuroLang arms Q0 and QG, through the Anthropic API (run on Margaret, sharded)
Protocol: `PROTOCOL.md`, Amendment 17 and its note of 2026-12-04 (the run moved to Margaret and was sharded; the arms, prompts, caps, readings, predictions, build `e3ff28833`, route and frozen harness
are unchanged). Numbers: `results/amend17_analysis.txt`, `results/amend17_numbers.json`, `results/amend17_extra.txt` (non-declarative programs, P7 sums, the refused shapes),
`results/amend17_dev.txt`; run logs in `results/amend17_margaret/`. Cells: `results/sonnet55-anthropic-a17-{q0,qg}-{fresh,original}` (shards 1 to 4 in the folder and `-r`, `-r2`, `-r3`; `-rerun`
for three infrastructure failures); dev in `.../dev/`. Every id appears once per cell (`amend17_margaret.py coverage`: 136, 143, 136, 143 of 136, 143, 136, 143; dev 44 and 44).

**How it ran.** NeuroLang `e3ff28833` built from a `git archive` on Margaret (uv environment from the Mac build's lock file, `pandas` 3.1.2; `duckdb` 2.0.1 and `psutil` 7.2.2 installed into it),
the harness from `d8fee1808`; the frozen files and the two system prompts equal this folder's byte for byte (`results/amend17_margaret/check_build.log`). Compute nodes reach the API (preflight:
895 input tokens, reply OK, no retry). **Rate limits** read from the `anthropic-ratelimit-*` headers of tiny requests (bursts of 1, 4 and 8 in parallel, all 200, no 429): **10,000 requests,
5,000,000 input tokens and 1,000,000 output tokens per minute** (6,000,000 in all). Used: 16 clients (4 shards per cell, the number of continuation folder names `amend8.load_cell` reads), about 20 to 30 calls
and 0.2 to 0.3 million input tokens per minute over the scored run (1,571 calls, 15.4 M input tokens, 0.31 M output tokens), i.e. at most about 0.3% of the request limit and 6% of the input limit: more than
15 times headroom. Retries recorded by the client: none; no 429 or 529. Dev: 8 clients (4 shards per cell), 55 minutes; scored: 16 clients, 37 to 84 minutes per shard (one shard of Q0 fresh took 84 minutes,
the rest 36 to 52); about 1.5 hours from the first scored submission to the last record. The engine, not the API, bounds the speed: agent time per question was 200 s in dev (8 clients on one node) and 70 to 90 s in the scored run, of which about 5 s is the model.

**Dev gate (44 fresh dev questions, run before the scored cells).** Q0 44/44 correct (43 declarative, 1 hand-grounded), QG 44/44 (44 declarative); no LLM error, no 400 (the empty-reply retry risk of the protocol did not
occur: 0 of 88 questions lost; in the scored run the only LLM errors were three `Network is unreachable` from the node, none a 400); cost 0.0611 and 0.0686 USD per question at list (1.06 times the estimate), estimated bill 0.84 and 0.93 of the estimate: under the 2x stop rule.

**Accuracy and form (scored).**
| cell | n | correct | declarative (verifiable) | hybrid | model calls | final lines |
|---|---|---|---|---|---|---|
| Q0 fresh | 136 | 1.000 [1.00, 1.00] | 135 (0.993) | 1 | 2.8 | 2.4 |
| QG fresh | 136 | 1.000 [1.00, 1.00] | 136 (1.000) | 0 | 2.7 | 2.5 |
| Q0 original | 143 | 1.000 [1.00, 1.00] | 141 (0.986) | 2 | 2.9 | 2.5 |
| QG original | 143 | 1.000 [1.00, 1.00] | 143 (1.000) | 0 | 2.9 | 2.5 |

All 558 questions answered correctly, none without an answer. **Ceiling:** every accuracy comparison within Sonnet's Datalog arms is a tie, as the protocol said it might be.

**Readings against the registered predictions.**
- **Amendment 8's prediction 1 (QG - Q0 declarative share >= +0.10, interval above 0), fresh primary: NOT SHOWN** (+0.007 [+0.000, +0.022], 1 question better, 0 worse; original +0.014 [+0.000, +0.043], 2 and 0). Q0 is already 99% declarative.
- **Prediction 2 (QG - Q0 accuracy), fresh: CONFIRMED as a tie** (+0.000 [+0.000, +0.000], 0 better, 0 worse; original the same). The interval includes 0, so no gain is shown.
- **Amendment 9's prediction 4 (S1E below Q0 and QG on P5-P7, fresh, point estimates): CONFIRMED** (S1E 0.983 against 1.000 and 1.000, 60 questions); original also below both (0.968 against 1.000, 63 questions).
  On the fresh set the difference rests on one P7 question (17/18 against 18/18).
- **Paired within Sonnet (no prediction), fresh:** S1E - Q0 and S1E - QG accuracy -0.037 [-0.103, +0.000] (0 better, 5 worse, McNemar p=0.0625), verifiable share -0.088 [-0.167, -0.022] (Q0) and -0.096 [-0.172, -0.030] (QG), P4-P7 -0.134 and -0.146;
  S1 - Q0 accuracy -0.037 (P2 -0.222), verifiable share -0.912 [-0.971, -0.838]; **S3 - Q0 -0.029 [-0.066, +0.000] (0 better, 4 worse, p=0.125) and S3 - QG -0.029, verifiable share -0.081 [-0.154, -0.015] and -0.088 [-0.159, -0.029]** (P4-P7: +0.000 and -0.012). Original: S1E - Q0 -0.056 [-0.137, -0.007]
  (8 worse, p=0.0078), S3 - Q0 and S3 - QG accuracy -0.028 [-0.055, -0.007] (4 worse, p=0.125; P4-P7 -0.045 [-0.086, -0.011]), verifiable share S3 - Q0 -0.056 [-0.129, +0.007], S3 - QG -0.070 [-0.136, -0.020].
  **How S3 compares:** S3 is slightly less accurate than both Datalog arms (0.971 and 0.972 against 1.000), which are at the ceiling, and its declarative share is 0.912 fresh (0.930 original) against 0.993 and 1.000 (0.986 and 1.000), but on P4-P7 its share equals Q0's on the fresh set (22/22, 23/24, 18/18, 18/18 against 22/22, 23/24, 18/18, 18/18).
  So the Datalog arms are above S3 on Sonnet in accuracy and in share overall; the share gap sits at P1 (S3 declarative 10/18 fresh, 12/18 original), not at P4-P7 on the fresh set; the accuracy gap is 4 questions per set (fresh P3 and P5, original P4, P5 and P7).
- **Replicates, original set (no prediction; engines, guidance and route differ):** Q0 - original S2 accuracy +0.007 [+0.000, +0.022], declarative share +0.203 [+0.060, +0.371] (29 better, 0 worse), model calls -0.48; Q0 - run A accuracy +0.000, declarative +0.105 [-0.014, +0.252], final lines -0.33;
  QG - run B accuracy +0.000, declarative +0.007 [+0.000, +0.022], model calls -0.18 [-0.381, -0.029]; QG - run D (15 questions) declarative +0.067 [+0.000, +0.176]; QG - run A declarative +0.119 [+0.000, +0.264].
- **Sonnet 5.5 against qwen-3.8-27b (exploratory), same arm and questions, fresh:** Q0 accuracy +0.059 [+0.000, +0.154] (8 better, 0 worse, p=0.0078), QG +0.029 [+0.000, +0.066] (4, 0, p=0.125), S1 +0.088 [+0.015, +0.167], S1E +0.074 [-0.007, +0.147], S3 +0.029 [-0.030, +0.097]; Sonnet needs
  1.4 to 2.0 fewer model calls per question on every arm. The gap to Qwen is smaller with QG than with Q0: Qwen's accuracy rises from Q0 to QG (Amendment 12), Sonnet's is already at the ceiling.

**P7, the sums and the workarounds** (`results/amend17_extra.txt`). **Sonnet's QG removes the P7 per-element sums: so does its Q0**: all 18 P7 questions in each of the four cells use `EXPECT[COUNT]`, 0 per-element `PROB` sums
(Sonnet's old cells: original S2 0/18 verifiable on P7, run A 1/18, run B 18/18 with guidance). **The P5d workaround (probability arithmetic over two `PROB` results) appears only in Q0**: fresh P5d-1, original P5d-1 and P5d-2 are `hybrid`
(correct, but `pa + pb - pa*pb`-style arithmetic written by the model); **QG has none** (0 non-declarative in 279 questions); the P4d questions are declarative and correct in all four cells (6/6 each).
Tool failures per question 0.11 (Q0 fresh), 0.08 (QG fresh), 0.21 (Q0 original), 0.12 (QG original), the failures concentrating on P5d in Q0 (5 on the 6 fresh questions, 12 on the original).
Truncations 0, retries 0, errors 0 after the reruns.

**Failures and reruns.** Three questions (Q0 original P4d-5, QG fresh P6b-0, QG original P6a-2) returned `LLMError: cannot reach the API (Errno 101 Network is unreachable)` from the compute node (about 190 s in each; no model call); each was rerun once into `-rerun`, answered and correct. One shard job
(qg original shard 3) was killed by the node's memory limit at start (no record) and resubmitted with 32 GB; no other shard was affected. No cell stopped on the 5-errors rule and no cap was reached.

**Spend** (tokens at list price, `arms.PRICE`; estimated bill with Amendment 15's cache prices; not read from the console). Scored: Q0 fresh 8.03 USD list (estimate 7.84), 1.43 billed (1.77); Q0 original 8.99 (8.24), 1.55 (1.86);
QG fresh 8.09 (9.19), 1.28 (1.89); QG original 8.93 (9.66), 1.42 (1.98): **34.04 USD at list against 34.93 estimated, about 5.68 USD billed against 7.51**; dev 5.71 list (5.51), 1.05 billed (1.18). Caps (12.0, 12.5, 14.0, 14.5 per cell;
split equally over the shards) were not approached: the highest cell used 0.72 of its cap. The three reruns cost 0.16 USD at list.

**Deviations from the registered run (all in the PROTOCOL note or here).** Host and sharding as the note says; 16 clients rather than 4; the dev set sharded in 4 and the scored cells submitted without an `afterok` dependency (the dev result was read first, by hand);
the dev cap split over the shards (1.0 and 1.125 USD each); `duckdb` and `psutil` installed into the environment rather than added by `uv run --with`; `amend17_runs.py` unused. The key was passed in the environment of the submitting shell only; for the final check a 12-character prefix of it was
written for a moment to a temporary file on each side to grep the logs and records (no hit), then deleted.

## Amendment 16: a MeSH hierarchy mixed with the probabilistic tables (S1E, S3, Q0, QG on qwen-3.8-27b, ILAAS)
Protocol: `PROTOCOL.md`, Amendment 16 (commit `c8631dd66`, `PROTOCOL16.at`). Questions: `questions_mesh.json` (48 scored, 8 dev), gold `gold_mesh.json`.
Cells: `results/qwen38-27b-ilaas-a16-{s1e,s3,q0,qg}-{E,C}`; all 384 scored calls ran, no LLM error, no rerun. The numbers below are the output of
`amend16.py` (`results/amend16_analysis.txt`; the paper's macros are in `results/amend16_macros.tex`).

**Verdicts.** HM1 (Datalog and ProvSQL tie in E): **failed**, QG is ahead of S3. HM2 (S1E loses 10 points to both): **partly**, it does against QG and
not against S3 (S3 and S1E are level). HM3 (every arm ties in C): **failed**, the Datalog arms are ahead of the SQL arms. Duplicate-derivation errors, the
mechanism HM2 predicted: **none** in any cell. **What the errors are instead (post hoc, below):** answers that read only part of the hierarchy (the
direct children, or a hand-typed list of headings), which are wrong; walks of the hierarchy with `WITH RECURSIVE` and `UNION` mostly deduplicate by
construction and are mostly right. So the registered reason for HM2 is not what happened; the cost of deriving the closure is real (reading 3) and falls
on the SQL arms most.

```
Amendment 16 readings; scored questions 48

1. Accuracy per arm and condition (95% intervals: question | template)
  S1E E: 0.729 [0.625, 0.833] | [0.500, 0.958] on 48
      M1: 1.000 (12)
      M2: 0.500 (12)
      M3: 0.917 (12)
      M4: 0.500 (12)
  S3 E: 0.729 [0.604, 0.854] | [0.604, 0.917] on 48
      M1: 1.000 (12)
      M2: 0.667 (12)
      M3: 0.583 (12)
      M4: 0.667 (12)
  Q0 E: 0.875 [0.771, 0.958] | [0.792, 0.958] on 48
      M1: 1.000 (12)
      M2: 0.917 (12)
      M3: 0.833 (12)
      M4: 0.750 (12)
  QG E: 0.917 [0.833, 0.979] | [0.854, 0.979] on 48
      M1: 1.000 (12)
      M2: 0.917 (12)
      M3: 0.917 (12)
      M4: 0.833 (12)
  S1E C: 0.896 [0.812, 0.979] | [0.792, 1.000] on 48
      M1: 1.000 (12)
      M2: 0.750 (12)
      M3: 1.000 (12)
      M4: 0.833 (12)
  S3 C: 0.875 [0.792, 0.958] | [0.729, 0.979] on 48
      M1: 0.917 (12)
      M2: 0.667 (12)
      M3: 1.000 (12)
      M4: 0.917 (12)
  Q0 C: 1.000 [1.000, 1.000] | [1.000, 1.000] on 48
      M1: 1.000 (12)
      M2: 1.000 (12)
      M3: 1.000 (12)
      M4: 1.000 (12)
  QG C: 0.979 [0.938, 1.000] | [0.938, 1.000] on 48
      M1: 1.000 (12)
      M2: 1.000 (12)
      M3: 1.000 (12)
      M4: 0.917 (12)

2. Hypotheses (verdicts on the question bootstrap; margin 0.05)
HM1  Datalog (QG) - ProvSQL (S3) in E; prediction: a tie
  QG - S3: +0.188 [95% question +0.062, +0.312] [95% template +0.062, +0.292] McNemar p=0.022 (11:2) n=48
  verdict: failed (equivalent: 90% interval +0.083, +0.292 inside +-0.05)
  secondary, Q0 - S3: +0.146 [95% question +0.000, +0.292] [95% template +0.042, +0.250] McNemar p=0.118 (11:4) n=48
HM2  S1E loses at least 10 points against both S3 and QG in E
  S3 - S1E: +0.000 [95% question -0.167, +0.167] [95% template -0.208, +0.167] McNemar p=1.000 (10:10) n=48
  QG - S1E: +0.188 [95% question +0.083, +0.292] [95% template +0.000, +0.375] McNemar p=0.012 (10:1) n=48
  verdict: partly (open for S3, yes for QG)
  secondary, Q0 - S1E: +0.146 [95% question +0.021, +0.271] [95% template -0.042, +0.333] McNemar p=0.092 (10:3) n=48
HM3  every arm equivalent in C (all six pairs)
  S1E - S3: +0.021 [95% question -0.104, +0.146] [95% template -0.042, +0.083] McNemar p=1.000 (6:5) n=48
  S1E - QG: -0.083 [95% question -0.167, +0.000] [95% template -0.188, +0.000] McNemar p=0.219 (1:5) n=48
  S1E - Q0: -0.104 [95% question -0.188, -0.021] [95% template -0.208, +0.000] McNemar p=0.062 (0:5) n=48
  S3 - QG: -0.104 [95% question -0.208, -0.021] [95% template -0.250, +0.000] McNemar p=0.125 (1:6) n=48
  S3 - Q0: -0.125 [95% question -0.208, -0.042] [95% template -0.271, -0.021] McNemar p=0.031 (0:6) n=48
  QG - Q0: -0.021 [95% question -0.062, +0.000] [95% template -0.062, +0.000] McNemar p=1.000 (0:1) n=48
  verdict: failed

3. Closure derived (E) against closure given (C), paired, per arm
  S1E E - C: -0.167 [95% question -0.312, -0.021] [95% template -0.292, -0.042] McNemar p=0.057 (3:11) n=48
  S3 E - C: -0.146 [95% question -0.292, +0.000] [95% template -0.333, +0.042] McNemar p=0.143 (5:12) n=48
  Q0 E - C: -0.125 [95% question -0.229, -0.042] [95% template -0.208, -0.042] McNemar p=0.031 (0:6) n=48
  QG E - C: -0.062 [95% question -0.146, +0.021] [95% template -0.083, -0.021] McNemar p=0.375 (1:4) n=48

4. Duplicate-derivation errors (classify_dup.py), wrong answers within tolerance of the double-counted value
  S1E E: 0 of 48 answers (13 wrong)
  S3 E: 0 of 48 answers (13 wrong)
  Q0 E: 0 of 48 answers (6 wrong)
  QG E: 0 of 48 answers (4 wrong)
  S1E C: 0 of 48 answers (5 wrong)
  S3 C: 0 of 48 answers (6 wrong)
  Q0 C: 0 of 48 answers (0 wrong)
  QG C: 0 of 48 answers (1 wrong)

5. Final programs: M5 (probability rules applied by hand) > 0 share, Halstead difficulty (median), seconds
  S1E E: M5>0 0.894, Halstead D 23.3, wall 39.0 s, final query nan s (n=47)
  S3 E: M5>0 0.000, Halstead D 17.0, wall 38.8 s, final query 0.01 s (n=46)
  Q0 E: M5>0 0.705, Halstead D 19.4, wall 196.8 s, final query 0.55 s (n=44)
  QG E: M5>0 0.523, Halstead D 18.9, wall 173.2 s, final query 0.50 s (n=44)
  S1E C: M5>0 0.917, Halstead D 16.9, wall 20.6 s, final query nan s (n=48)
  S3 C: M5>0 0.000, Halstead D 10.3, wall 15.4 s, final query 0.01 s (n=44)
  Q0 C: M5>0 0.021, Halstead D 10.2, wall 169.4 s, final query 0.20 s (n=48)
  QG C: M5>0 0.000, Halstead D 9.4, wall 152.7 s, final query 0.29 s (n=48)

6. Records with an error text or no answer
  S1E E: 1 without an answer of 48
  S3 E: 2 without an answer of 48
  Q0 E: 4 without an answer of 48
  QG E: 4 without an answer of 48
  S1E C: 0 without an answer of 48
  S3 C: 4 without an answer of 48
  Q0 C: 0 without an answer of 48
  QG C: 0 without an answer of 48
```

Post hoc (`amend16_posthoc.py`, written after the analysis was read; not a registered reading):
```
Installed 6 packages in 49ms
S1E E, recursive walk: 41 answers, 34 correct
S1E E, no recursion: 7 answers, 1 correct
S3 E, recursive walk: 33 answers, 30 correct
S3 E, no recursion: 15 answers, 5 correct
```

**Caveats.** One model, one run per question, 48 questions per cell: most intervals are wide and the template bootstrap, with 4 templates, is coarse
(both are printed; the verdicts use the question bootstrap, as registered). In E the Datalog arms carry the `rdfs:label` join and the SQL arms do not
(registered asymmetry). The Datalog arms are slow (minutes per question) against SQL (tens of seconds). This is not a NeuroLang-over-ProvSQL result: the
questions are within ProvSQL's reach (the check queries exist and equal gold). The final-query time of S1E is not recorded in its records (the `nan` above).

## Correction: the "rule by hand" classifier read MeSH IRIs as arithmetic (measures_fix.py, no model call)

The M5 measure (probability rules applied by hand, `measures_code.py`) read the `/` of an IRI such as `<http://probquery.example/mesh/Pathologic%20Processes>`
as a division and the `20` of `%20` as a number. A declarative Datalog program naming a MeSH class by IRI therefore counted as "by hand". The fix masks every
`<scheme:...>` before the Datalog measures. Reading: `results/measures_fix_analysis.txt` and `results/measures_fix_macros.tex`, written by `measures_fix.py`
from the result files; the earlier files are not rewritten.

* Hand check, 60 programs drawn with seed 2026121611 (20 Datalog with an IRI, 10 Datalog of the MeSH control, 15 S1E, 15 S3), labelled by reading each against the M5
  definition before any count of the sample was looked at: the old classifier is wrong on 19 of 60 (all 19 Datalog programs with an IRI that are declarative), the fixed one on 0 of 60 (one-sided 95% upper bound 5%).
* Amendment 16, M5 > 0: Q0 in E 70% to 0%, QG in E 52% to 0%; every other cell, SQL cells included, is unchanged.
* The same fault inflated the by-hand share in the harder sets of Amendments 18 and 19 (folder by folder in the analysis file); what remains there are real products of probabilities written outside the engine.
* Datalog answers without an IRI (3,261): measures identical before and after, so the original-question rows of the paper's Table 2 do not move.

Caveat: the labels are one reader's (an LLM's) and the sample is small; the 0 of 60 is a bound, not a proof.

## Amendment 23: regions active with a probability (NeuroStore studies, qwen-3.8-27b)

Protocol: PROTOCOL.md, Amendment 23, timestamp `PROTOCOL23.at`. Files: `results/amend23_analysis.txt`, `results/amend23_macros.tex`.

**Held-out studies.** Primary, Schaefer 400: with probabilistic activation the support is as well calibrated as the count for one region. For two areas the
reading is not settled: the upper end of the interval is just over the margin. Under every definition the support is too high on the later studies, and for
two areas the concept adds no measurable skill. The outcome is modelled from foci, so this tests transfer to new studies, not true activation.

**Agents.** Primary: NeuroLang is right less often than SQL. Both are far above the model alone. The development run already pointed this way, and nothing
was changed after it.

```
# Amendment 23, written by amend23.py
## Part A, schaefer400: 14281 training and 1510 held-out studies, 111 concepts
  one     half       base_rate 0.009 [0.008, 0.009]  gap 1.152 [1.079, 1.231]  rece 0.203 [0.141, 0.274]  ece5 0.001 [0.001, 0.002]  skill 0.001 [0.000, 0.002]
                     rece minus the count's -0.043 [-0.064, -0.022]: as well calibrated as the count
  one     integrated base_rate 0.015 [0.014, 0.016]  gap 1.171 [1.106, 1.242]  rece 0.202 [0.146, 0.268]  ece5 0.003 [0.002, 0.003]  skill 0.001 [0.001, 0.002]
                     rece minus the count's -0.044 [-0.061, -0.029]: as well calibrated as the count
  one     count      base_rate 0.036 [0.034, 0.039]  gap 1.172 [1.107, 1.243]  rece 0.246 [0.195, 0.307]  ece5 0.006 [0.004, 0.008]  skill 0.001 [-0.001, 0.003]
  any     half       base_rate 0.055 [0.052, 0.059]  gap 1.154 [1.089, 1.226]  rece 0.159 [0.098, 0.230]  ece5 0.009 [0.005, 0.012]  skill 0.004 [0.002, 0.006]
                     rece minus the count's +0.013 [-0.017, +0.043]: as well calibrated as the count
  any     integrated base_rate 0.087 [0.083, 0.092]  gap 1.167 [1.110, 1.228]  rece 0.169 [0.115, 0.229]  ece5 0.015 [0.010, 0.019]  skill 0.005 [0.002, 0.007]
                     rece minus the count's +0.023 [+0.002, +0.043]: as well calibrated as the count
  any     count      base_rate 0.180 [0.172, 0.188]  gap 1.140 [1.090, 1.195]  rece 0.146 [0.104, 0.197]  ece5 0.025 [0.019, 0.033]  skill 0.009 [0.005, 0.013]
  both    half       base_rate 0.006 [0.005, 0.007]  gap 1.209 [1.058, 1.387]  rece 0.222 [0.087, 0.397]  ece5 0.001 [0.000, 0.002]  skill 0.001 [-0.001, 0.002]
                     rece minus the count's -0.050 [-0.131, +0.050]: not settled
  both    integrated base_rate 0.014 [0.012, 0.015]  gap 1.266 [1.139, 1.419]  rece 0.273 [0.150, 0.423]  ece5 0.004 [0.002, 0.005]  skill 0.001 [-0.001, 0.002]
                     rece minus the count's +0.001 [-0.053, +0.056]: not settled
  both    count      base_rate 0.050 [0.046, 0.055]  gap 1.246 [1.138, 1.360]  rece 0.272 [0.177, 0.382]  ece5 0.012 [0.008, 0.017]  skill 0.001 [-0.003, 0.004]
  reverse half       base_rate 0.014 [0.014, 0.015]  gap 1.003 [0.966, 1.040]  rece 0.093 [0.053, 0.143]  ece5 0.000 [0.000, 0.001]  skill 0.002 [0.001, 0.003]
                     rece minus the count's -0.007 [-0.022, +0.011]: as well calibrated as the count
  reverse integrated base_rate 0.014 [0.014, 0.015]  gap 1.002 [0.967, 1.037]  rece 0.093 [0.055, 0.140]  ece5 0.000 [0.000, 0.001]  skill 0.001 [0.000, 0.002]
                     rece minus the count's -0.008 [-0.018, +0.004]: as well calibrated as the count
  reverse count      base_rate 0.014 [0.014, 0.015]  gap 1.000 [0.966, 1.034]  rece 0.101 [0.063, 0.144]  ece5 0.000 [0.000, 0.001]  skill 0.001 [0.001, 0.002]
  half minus count, both scored on the count's outcome: brier +0.0008 [+0.0006, +0.0011]; brier_skill -0.0234 [-0.0287, -0.0186]; auc -0.0251 [-0.0281, -0.0218]; ece_paper +0.0187 [+0.0147, +0.0239]

## Part A, destrieux: 14264 training and 1508 held-out studies, 111 concepts
  one     half       base_rate 0.008 [0.008, 0.009]  gap 1.170 [1.096, 1.251]  rece 0.204 [0.139, 0.277]  ece5 0.001 [0.001, 0.002]  skill 0.001 [0.000, 0.001]
                     rece minus the count's +0.015 [-0.016, +0.045]: as well calibrated as the count
  one     integrated base_rate 0.016 [0.015, 0.017]  gap 1.174 [1.107, 1.247]  rece 0.194 [0.134, 0.262]  ece5 0.003 [0.002, 0.004]  skill 0.001 [0.001, 0.002]
                     rece minus the count's +0.004 [-0.017, +0.027]: as well calibrated as the count
  one     count      base_rate 0.067 [0.063, 0.070]  gap 1.163 [1.102, 1.228]  rece 0.190 [0.139, 0.249]  ece5 0.011 [0.007, 0.014]  skill 0.004 [0.001, 0.006]
  both    half       base_rate 0.000 [0.000, 0.000]  gap 1.182 [0.985, 1.430]  rece 0.311 [0.174, 0.537]  ece5 0.000 [0.000, 0.000]  skill -0.000 [-0.000, -0.000]
                     rece minus the count's -0.110 [-0.211, +0.017]: as well calibrated as the count
  both    integrated base_rate 0.001 [0.000, 0.001]  gap 1.241 [1.076, 1.434]  rece 0.294 [0.155, 0.479]  ece5 0.000 [0.000, 0.000]  skill -0.000 [-0.000, 0.000]
                     rece minus the count's -0.126 [-0.195, -0.053]: as well calibrated as the count
  both    count      base_rate 0.008 [0.007, 0.010]  gap 1.239 [1.099, 1.408]  rece 0.420 [0.310, 0.574]  ece5 0.002 [0.001, 0.003]  skill -0.003 [-0.005, -0.002]
  reverse half       base_rate 0.014 [0.013, 0.015]  gap 1.009 [0.970, 1.049]  rece 0.097 [0.059, 0.149]  ece5 0.000 [0.000, 0.001]  skill 0.002 [0.001, 0.003]
                     rece minus the count's -0.001 [-0.015, +0.022]: as well calibrated as the count
  reverse integrated base_rate 0.014 [0.013, 0.014]  gap 1.008 [0.971, 1.046]  rece 0.101 [0.060, 0.145]  ece5 0.000 [0.000, 0.001]  skill 0.002 [0.001, 0.003]
                     rece minus the count's +0.003 [-0.012, +0.016]: as well calibrated as the count
  reverse count      base_rate 0.014 [0.013, 0.014]  gap 1.009 [0.975, 1.045]  rece 0.098 [0.064, 0.140]  ece5 0.000 [0.000, 0.001]  skill 0.001 [0.000, 0.002]
  half minus count, both scored on the count's outcome: brier +0.0054 [+0.0047, +0.0061]; brier_skill -0.0867 [-0.0942, -0.0783]; auc -0.1130 [-0.1191, -0.1076]; ece_paper +0.0453 [+0.0381, +0.0522]

## Part B: 64 questions, qwen-3.8-27b
  LLM alone: right 0.021 [0.000, 0.047]; by run 1, 1, 2 of 64; right in all three runs 0
    by type: one 0.00, any 0.00, both 0.08, onlyfirst 0.00, twoplus 0.00, expected 0.00, given 0.00, reverse 0.08
    by wording: W0 0.01, W1 0.03
    answers: a number x184; none: no 'ANSWER: <number>' in the reply x8
    per question: 31 s, 1.0 replies, 0.044 USD at list price, billed 0.00 USD in all
    distance of its answers to the held-out studies' value, probabilities only: median 0.0218, mean 0.0619 (161 answers)
  SQL, probability rules by hand: right 0.750 [0.688, 0.812]; by run 47, 52, 45 of 64; right in all three runs 31
    by type: one 0.83, any 0.75, both 0.71, onlyfirst 0.75, twoplus 0.58, expected 1.00, given 0.54, reverse 0.83
    by wording: W0 0.70, W1 0.80
    answers: a number x192
    per question: 15 s, 5.3 replies, 0.044 USD at list price, billed 0.00 USD in all
    distance of its answers to the held-out studies' value, probabilities only: median 0.0079, mean 0.0457 (168 answers)
    final programs that write a probability rule by hand: 174 of 192
  NeuroLang, guided: right 0.411 [0.344, 0.479]; by run 25, 28, 26 of 64; right in all three runs 12
    by type: one 0.17, any 0.67, both 0.42, onlyfirst 0.38, twoplus 0.17, expected 0.08, given 0.67, reverse 0.75
    by wording: W0 0.35, W1 0.47
    answers: a number x190; none: step limit x1; none: 532 rows, not one x1
    per question: 39 s, 6.5 replies, 0.103 USD at list price, billed 0.00 USD in all
    distance of its answers to the held-out studies' value, probabilities only: median 0.0227, mean 0.3002 (166 answers)
    final programs that write a probability rule by hand: 1 of 190
  the reference answers against the held-out studies' value, probabilities only: median 0.0059, mean 0.0114
  NeuroLang, guided minus SQL, probability rules by hand (primary): -0.339 [-0.422, -0.255]: lower; questions better 8, worse 40
  NeuroLang, guided minus LLM alone (secondary): +0.391 [+0.323, +0.458]: higher; questions better 41, worse 0
  SQL, probability rules by hand minus LLM alone (secondary): +0.729 [+0.661, +0.792]: higher; questions better 60, worse 0
```

**Post hoc** (`amend23_posthoc.py`, written after the NeuroLang records were read; not a registered reading). Most wrong NeuroLang answers state another
event: the program takes the support over all studies at once, or gives the probability that the study is about the concept and shows the event, instead
of the event given the concept. The engine computed the event that was written; the error can be read in the program.

```
# Amendment 23, post hoc: the wrong answers by cause (amend23_posthoc.py)
NeuroLang, guided: 192 answers
  right              79   reverse 18, any 16, given 16, both 10, onlyfirst 9, one 4, twoplus 4, expected 2
  no study chosen    56   one 20, both 9, any 7, given 6, expected 5, reverse 5, onlyfirst 3, twoplus 1
  joint              43   twoplus 18, expected 13, onlyfirst 7, both 4, any 1
  other              12   onlyfirst 5, expected 4, given 2, both 1
  no answer           2   reverse 1, twoplus 1
SQL, rules by hand: 192 answers
  right             144   expected 24, one 20, reverse 20, any 18, onlyfirst 18, both 17, twoplus 14, given 13
  other              41   given 11, twoplus 10, both 6, any 4, onlyfirst 4, reverse 4, one 2
  joint               7   one 2, onlyfirst 2, any 2, both 1
```

**Caveats.** One model, template questions, one atlas and one width. NeuroLang ran with the two lifted solvers only, which refuse the direct form of "one
area without another". ProvSQL was not run.
