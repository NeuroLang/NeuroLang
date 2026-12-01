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
