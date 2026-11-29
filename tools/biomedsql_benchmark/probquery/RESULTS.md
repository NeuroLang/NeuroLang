# Carrying probabilities through queries: results (protocol: `PROTOCOL.md`, amendments 1 to 5 written before the runs)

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
