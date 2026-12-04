# NeuroLang + an LLM agent as a neurosymbolic system: summary of the evaluation

State on 3 December 2026. One file gathering the results that are otherwise spread over `probquery/RESULTS.md`,
`scaling/RESULTS.md`, `replication/RESULTS.md`, `tools/hpo_benchmark/` and `ARTICLE.md`.

## 1. The question

Can an LLM ReAct agent that writes probabilistic Datalog (NeuroLang) answer probabilistic questions correctly and
verifiably? Verifiable means the final answer is one declarative query that can be read against the question, with
exact inference done by the engine. It is compared with the model alone and with the model writing SQL.

## 2. The probabilistic query benchmark (`probquery/`)

- **Questions:** 7 levels, 25 templates, 143 scored questions, on the BiomedSQL tables, where the uncertain tables are
  tuple-independent probabilistic facts. The levels:
  - P1 one uncertain row;
  - P2 ∃ over rows;
  - P3 ∃ through a join;
  - P4 a shared variable;
  - P5 events sharing rows;
  - P6 conditioning and negation;
  - P7 expected counts.
- **Gold answers:** computed by brute-force enumeration of the possible worlds. An answer is correct if it is within
  1e-3 of gold (1% for P7).
- **Arms:** S0 the model alone, S1 the model with an SQL tool, S2 the model with a probabilistic Datalog tool
  (NeuroLang, lifted solvers).
- **Models:** Sonnet 5.5 (through OpenRouter) and Qwen3.6-27B (vLLM on the Margaret cluster).
- **Practice:** every run is pre-registered as an amendment of `probquery/PROTOCOL.md` (eight so far) before any
  scored model call.

### 2.1 Accuracy (original runs, NeuroLang of 27 November)

| Level | Sonnet alone | Sonnet + SQL | Sonnet + Datalog | Qwen alone | Qwen + SQL | Qwen + Datalog |
|---|---|---|---|---|---|---|
| P1 | 0.17 | 1.00 | 1.00 | 0.11 | 1.00 | 1.00 |
| P2 | 0.00 | 0.83 | 1.00 | 0.00 | 0.72 | 0.94 |
| P3 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.89 |
| P4 | 0.00 | 0.96 | 1.00 | 0.00 | 0.89 | 0.88 |
| P5 | 0.00 | 0.96 | 0.96 | 0.00 | 0.83 | 0.83 |
| P6 | 0.14 | 0.95 | 1.00 | 0.14 | 0.81 | 0.62 |
| P7 | 0.00 | 1.00 | 1.00 | 0.00 | 0.83 | 0.94 |
| **All** | **0.04** | **0.958** [0.909, 0.993] | **0.993** [0.978, 1.000] | **0.035** | **0.867** [0.771, 0.953] | **0.867** [0.776, 0.938] |

- The intervals are 95% intervals resampling templates.
- **Without the data the models fail:** both are right about 4% of the time alone.
- **With Sonnet, the SQL arm's errors are the model's own arithmetic:** its SQL fetches the rows and it combines the
  probabilities in its reasoning.
- **H7 (the Datalog advantage grows with the level) is not shown:** Sonnet is near the ceiling with both tools.
- **Effort (Sonnet):**
  - Datalog costs about 1.7 times more per correct answer than SQL ($0.053 against $0.031).
  - Datalog uses 2.8 model calls per question, SQL 2.1.
- **Query length (Qwen):** SQL grows with the level and Datalog does not; at P5, 13.3 lines of SQL against 2.0 lines of
  Datalog.

### 2.2 Declarativeness: engine fixes and guidance (amendments 5–7)

A final answer is classified mechanically (`classify_queries.py`; 20 of 20 agree with a hand reading) as:
- **declarative:** one probability construct, with no arithmetic on probabilities;
- **hybrid:** probabilities combined by arithmetic or aggregation;
- **hand-grounded:** an entity found in the data written into the query;
- **hand-coded:** no probability construct at all.

| Run | What changed | Sonnet | Qwen |
|---|---|---|---|
| Original | – | 78% declarative, 142/143 correct | 63% declarative, 124/143 correct |
| **A** | lifting fixes #1414–#1418 | **88%, 143/143**; the 14 questions the engine refused all become one `PROB` query | – |
| **B** | + guidance rules (one `PROB` query, `//` for "given", no hand arithmetic) and the `EXPECT` syntax | **99%, 143/143** | **99%, 132/143** |
| **C** | + a sentence on the scope of `EXPECT` (`exists`); P7 only | – | P7 **12/18** (9/18 in run B) |
| **D** | + a sentence on how to inspect a probabilistic relation; the 15 questions that hit the refusal | refusals in 1 question (2 before) | refusals in **4** questions (14 before); calls 8.9 → 5.9; correct 12 → 14 |

- **Run A:** declarative share +9.8 points [+0.7, +22.5], all from the engine.
- **Run B:**
  - Qwen's P6a "given" questions go from 1/6 to **6/6**, all with `//`, as pre-registered.
  - Qwen needs 4.7 calls per question, against 7.5.
- **Run C:** the remaining P7a errors came from anonymous `_` variables being summed by `EXPECT`. #1456 has since made
  `EXPECT` project them.
- **Run D:** the sentence is now in master's syntax reference (#1451).

### 2.3 Amendment 8: Qwen on current NeuroLang, a control without the benchmark's guidance, held-out questions

- **Code:** NeuroLang e3ff28833 (master 7aa992ccf plus #1485, which was not merged at run time).
- **Question sets:**
  - **Fresh** (primary): 136 scored questions in 23 templates, built with the same builder and a new seed (20261130).
    0 parameter tuples in common with the original set; P4e and P6d had no unseen instances left.
  - **Original** (secondary): the 143 questions of runs A–D.
- **Arms:**
  - **Q0:** without the benchmark's guidance (317 tokens of guidance);
  - **QG:** the frozen guidance bundle (run B rules + `exists` sentence + inspection sentence; 565 tokens).
- **Q0 is not "no guidance".** The agent's system prompt always includes the assistant's syntax reference (1,918
  tokens), so the #1451 inspection sentence and #1485's equivalences reach both arms.

| | Q0 fresh | QG fresh | Q0 original | QG original | Qwen original S2 | Qwen run B |
|---|---|---|---|---|---|---|
| Correct | 130/136 | 130/136 | 136/143 | 139/143 | 124/143 | 132/143 |
| Declarative | 127 (93%) | 132 (97%) | 135 (94%) | 140 (98%) | 90 (63%) | 141 (99%) |
| Hybrid / hand-grounded / none | 7 / 2 / 0 | 0 / 2 / 2 | 6 / 2 / 0 | 0 / 1 / 2 | 38 / 8 / 6 | 0 / 1 / 1 |
| Model calls per question (without P5d) | 4.4 (4.3) | 4.6 (3.5) | 5.0 (4.8) | 4.3 (3.6) | 7.5 | 4.9 |

Paired by question; the intervals resample templates:

| Reading | Difference |
|---|---|
| **Primary**, fresh: QG − Q0, accuracy | 0.000 [−0.101, +0.118] (6 better, 6 worse) |
| **Primary**, fresh: QG − Q0, declarative | +0.037 [+0.007, +0.074] |
| Original: QG − Q0, accuracy | +0.021 [−0.021, +0.084] |
| Original: QG − Q0, declarative | +0.035 [+0.000, +0.077] |
| Q0 − Qwen original S2 (engine and syntax reference), accuracy | **+0.084 [+0.034, +0.139]** |
| Q0 − Qwen original S2, declarative | **+0.315 [+0.194, +0.452]** |
| QG − Qwen run B, accuracy | +0.049 [−0.033, +0.147] |
| QG − Qwen run B, declarative | −0.007 [−0.030, +0.014] |

**Predictions:**
1. QG beats Q0 on the declarative share by a clear margin: **not shown**. The gain is +0.037, small but excluding 0.
2. QG ≥ Q0 on accuracy: **met by the registered rule, with no effect** (exactly 0).
3. Q0 beats Qwen's original S2: **confirmed**.
4. P7 improves over run B: **confirmed**. P7 is 18/18 in both arms, mostly written with `EXPECT[COUNT]`.

**What this shows:**
- **The improvement since 27 November comes from the engine and the syntax reference, not the benchmark's guidance:**
  +8.4 points of accuracy and +31.5 points of declarative share for Q0 against Qwen's original run.
- **On held-out questions the guidance changes where the errors are, not how many there are:**
  - P6a "given": Q0 drops the condition in all 12 questions; QG gets 10 of 12 right.
  - P6c: QG shares a variable between the event and the condition in 4 questions.
  - P5d: QG leaves 2 questions per set unanswered after 25 steps, because it insists on one `PROB[...]` that the
    lifted solvers refuse. Q0 reaches the answer, sometimes by arithmetic.
- **The inspection sentence still matters in the guidance section:** Q0 makes 29 failed plain queries on probabilistic
  relations, QG 5.
- **No engine bug found.** Run B's "internal error" is gone (#1440). The remaining failures are malformed queries or
  documented limits: an open disjunction with different existentials, `!=` inside a lifted `PROB`, a non-liftable
  union through a helper.
- **Deviations:** listed in `probquery/RESULTS.md`. They are the client concurrency, the dev ordering, and the ampere
  server only. There were no infrastructure reruns.

### 2.4 NeuroLang alone on the benchmark

`check_lifted.py` runs a hand-written query per template on the engine, with the lifted solvers only:

- **On the fresh set:** 166 of 166 questions are exact against gold, with 0 mismatches and 0 refusals, in 0.1–0.4 s
  each (`probquery/results/check_lifted_g.txt`).
- **Every error of the agent arms is therefore a translation error,** not an engine error.
- **P4d, P5d and P6d are skipped** by an out-of-date list of refused templates. Run A showed they now lift.

### 2.5 Where the model calls go (`calls_taxonomy.py`)

| Per question | Sonnet original | Sonnet A | Sonnet B | Qwen original | Qwen B |
|---|---|---|---|---|---|
| Calls (mean / median) | 3.7 / 3 | 2.9 / 3 | 3.2 / 3 | 7.8 / 7 | 4.9 / 4 |
| Questions above 10 calls | 7 | 0 | 1 | 34 | 5 |
| Failed query calls | 0.37 | 0.10 | 0.10 | 1.82 | 0.93 |
| Calls after the answer was first seen | 0.10 | 0.06 | 0.17 | 0.80 | 0.19 |

Qwen run B's failed calls, by cause:
- **An engine bug:** 51 calls, 0.36 per question. `PROB[exists(d; a(d), b(d))]` raised an `AttributeError`; it is
  fixed in master by #1440.
- **Parse errors:** 33 calls, 0.23 per question, mostly nullary predicates without parentheses; now accepted by #1450.
- **Plain queries on a probabilistic relation:** 15 calls; addressed by #1451.

Re-checking after the answer is found is rare, so a stopping rule would save little.

### 2.5b Amendment 12: the SQL arms and the Datalog arms on one model, qwen-3.8-27b (ILAAS)

All four arms on `qwen-3.8-27b`, 136 fresh questions (original set for S1 and S1E; Q0 and QG original are amendment 11's runs). Verifiable = self-contained SQL or
declarative Datalog (two different checks).

| arm | fresh: correct | fresh: verifiable | fresh: lines | original: correct | original: verifiable |
|---|---|---|---|---|---|
| S1 (SQL) | 0.875 | 0.169 | 2.4 | 0.881 | 0.140 |
| S1E (SQL, rule: compute in the final query) | 0.890 | 0.721 | 10.1 | 0.902 | 0.790 |
| Q0 (Datalog, no guidance) | 0.941 | 0.963 | 1.7 | 0.951 | 0.972 |
| QG (Datalog, guidance) | 0.971 | 0.993 | 1.6 | 0.986 | 0.986 |

- **All four predictions of amendment 9 hold on this model:** S1E - S1 self-contained share +0.551 [+0.435, +0.659]; P4-P7 accuracy +0.037 [-0.054, +0.128] (no fall, below the +0.683 share);
  S1E's query lines grow 10.5 times from P1-P2 to P4-P7 (Spearman 0.79); S1E is below Q0 and QG on P5-P7.
- S1E - S1 accuracy: +0.015 [-0.044, +0.074]: the rule makes the SQL checkable, it does not make it more accurate. It costs +1.6 calls and +7.7 lines per question.
- S1E - QG: accuracy -0.081 [-0.130, -0.031], verifiable share -0.272 [-0.371, -0.176]; S1E - Q0: -0.051 [-0.116, +0.022] and -0.243 [-0.353, -0.138].
- QG - Q0 (amendment 8's reading): accuracy +0.029 [-0.022, +0.101], declarative +0.029 [0.000, +0.066]: on this model the no-guidance control is already at 94% and 96%.
- Against Qwen3.6-27B (exploratory): the Datalog arms differ by -0.015 to +0.015 in accuracy, all intervals include 0 (Q0 original: identical answers).
- 0 LLM errors in 830 scored questions of this amendment (no rerun). The Datalog dev run was stopped at 21 and 20 of 44 (pre-run note).
- Files: `probquery/results/amend12_analysis.txt`, `amend12_dev.txt`, `calls_taxonomy_a12.txt`, `RESULTS.md` (Amendment 12), cells `qwen38-27b-ilaas-a12-*`.

### 2.5c Amendment 14: ProvSQL (a probabilistic SQL) as an agent arm, qwen-3.8-27b (ILAAS)

Arm S3 = SQL on PostgreSQL + ProvSQL 1.14.0, read like the Datalog arm; run from Margaret CPU nodes with the model on ILAAS; amendment 10's harness, prompt and classifier unchanged; no prediction registered;
0 errors, no rerun (`probquery/results/amend14_analysis.txt`, `RESULTS.md` Amendment 14, cells `qwen38-27b-ilaas-s3-*`).

| arm | fresh: correct | fresh: verifiable | original: correct | original: verifiable |
|---|---|---|---|---|
| S3 (ProvSQL) | 0.941 | 0.765 (0.949 with the alias `AS prob` ignored) | 0.895 | 0.713 (0.916) |
| S1 / S1E | 0.875 / 0.890 | 0.169 / 0.721 | 0.881 / 0.902 | 0.140 / 0.790 |
| Q0 / QG | 0.941 / 0.971 | 0.963 / 0.993 | 0.951 / 0.986 | 0.972 / 0.986 |

- S3 - S1 fresh +0.066 [-0.007, +0.138]; S3 - S1E +0.051 [-0.029, +0.123]; S3 - Q0 0.000 [-0.087, +0.101]; S3 - QG -0.029 [-0.090, +0.022] (original: -0.091 [-0.150, -0.042]); S3 - S4 +0.015 [-0.058, +0.080] fresh.
- Errors are in P6-P7; P1-P5 are 99 of 100 correct (fresh). Model time per answer 14.3 s (S1 36, QG 49).
- Classifier defect (alias `AS prob` counted as a read of `prob`): the hand check agrees on 17/20; registered numbers kept, a post hoc variant beside them.

### 2.5d Amendment 10: the same ProvSQL arm on Qwen3.6-27B (vLLM on Margaret), run unattended

Arm S3 with Amendment 10's harness, prompt and classifier, on Qwen3.6-27B-FP8 served by vLLM on one Margaret GPU (job 1003963, 10 h); results in `probquery/results/amend10_analysis.txt`, `RESULTS.md` Amendment 10, cells `qwen36-27b-s10-s3-*`. No prediction registered. No LLM error, rerun or timeout;
probabilities unchanged after every question. **But 12 fresh and 14 original replies were truncated at `max_tokens` 8,000** (reasoning model), so most wrong answers are no answers.

| arm (Qwen3.6-27B) | fresh: correct | fresh: declarative | original: correct | original: declarative |
|---|---|---|---|---|
| S3 (ProvSQL) | 0.787 [0.69, 0.87] (107/136) | 0.750 (0.757 alias-aware, post hoc) | 0.839 [0.78, 0.90] (120/143) | 0.790 (0.811) |
| Q0 / QG (Amendment 8) | 0.956 / 0.956 | 0.934 / 0.971 | 0.951 / 0.972 | 0.944 / 0.979 |
| S1 / S2 original run | | | 0.867 / 0.867 | S2: 0.629 |

- S3 - QG: -0.169 [-0.284, -0.051] fresh, -0.133 [-0.206, -0.063] original; S3 - Q0: -0.169 [-0.284, -0.051], -0.112 [-0.206, -0.007]; S3 - original S2 -0.028 [-0.112, +0.065]; S3 - original S1 -0.028 [-0.127, +0.077]. Declarative: S3 - original S2 +0.161 [+0.029, +0.298].
- Of S3's wrong answers 24 (fresh) and 18 (original) are no answer; among answered questions S3 is 0.955 and 0.960 correct. Model time per answer about 200 s (long reasoning, one shared GPU), against 14 s on qwen-3.8-27b.
- Hand check (seed 20261202): 19/20 agree with the registered classifier; the disagreement is the alias `AS prob` (1 fresh and 3 original records carry it, against 25 and 30 on qwen-3.8-27b).
- The pre-run note about that alias was not added before the runs: the alias-aware variant is post hoc, the registered classifier primary.
- Same arm elsewhere: qwen-3.8-27b is Amendment 14 (section 2.5c: 0.941 / 0.895), Sonnet 5.5 is Amendment 15 (`RESULTS.md`: 0.971 fresh, 0.972 original; declarative 91% and 93%; no alias).

### 2.5e Amendment 17: Sonnet 5.5 on the NeuroLang arms Q0 and QG (Anthropic API, Margaret, 16 shards)

Q0 (no benchmark guidance) and QG (guidance v3 plus inspection) on NeuroLang `e3ff28833`, fresh (136) and original (143) sets; `probquery/RESULTS.md` Amendment 17, `probquery/results/amend17_analysis.txt`, cells `sonnet55-anthropic-a17-*`. The run was moved from the Mac to Margaret and sharded (PROTOCOL note of 4 December); rate limits 10,000 requests, 5 M input and 1 M output tokens per minute, 16 clients used at most 6% of them.

| cell | correct | declarative | hybrid | calls/question |
|---|---|---|---|---|
| Q0 fresh / original | 136/136, 143/143 | 0.993, 0.986 | 1, 2 (P5d) | 2.8, 2.9 |
| QG fresh / original | 136/136, 143/143 | 1.000, 1.000 | 0, 0 | 2.7, 2.9 |

- Amendment 8's carried predictions on Sonnet (fresh): 1 (QG - Q0 declarative share >= +0.10) **not shown** (+0.007 [+0.000, +0.022]); 2 (accuracy) **confirmed as a tie** (+0.000, ceiling). Amendment 9's prediction 4: **confirmed** (S1E 0.983 against 1.000 and 1.000 on P5-P7, one question).
- Both arms use `EXPECT[COUNT]` on all 18 P7 questions per cell (no per-element sums); only Q0 writes the union arithmetic over two `PROB` results (P5d); QG removes it.
- S1E - Q0 -0.037 [-0.103, +0.000], S3 - Q0 -0.029 [-0.066, +0.000] fresh accuracy (all worse or equal); verifiable share S1E -0.088, S3 -0.081 below Q0 (S3's gap at P1, equal to Q0 on P4-P7).
- Sonnet - qwen-3.8-27b (exploratory): Q0 +0.059 [+0.000, +0.154] (8 better, 0 worse), QG +0.029; 1.4 to 2.0 fewer model calls per question.
- Spend 34.04 USD at list for the scored cells (estimate 34.93), 5.7 USD billed (estimated, 7.5 expected); dev 5.7 and 1.0. Three questions failed on `Network is unreachable` from a node and were rerun once; no 400, 429, truncation or cap.

## 3. Scaling: NeuroLang's lifted inference against ProbLog and Scallop (`scaling/`)

- **Queries:**
  - six safe shapes (S1 existence; S2 existence through a join; S3 shared variable; S4 union; S5 conditional;
    S6 expected count);
  - two unsafe ones (U1 `R(x), S(x, y), T(y)`; U2 non-hierarchical).
- **Data:** synthetic data from 10² to 10⁶ uncertain tuples, drawn from the real tables' distributions, with the
  deterministic tables scaled at the real ratios; plus the real BiomedSQL tables as an anchor.
- **Runs:**
  - Slurm `--exclusive` on one node type (Xeon E5-2695 v3), median of 3 with min–max;
  - limits of 30 min and 32 GB; each failure repeated 3 times, and run once more at 64 GB / 2 h;
  - one tuning menu for every system, chosen by a rule fixed in advance (Amendment 1).
- **Versions:** NeuroLang on master f212ec64b with the grammar cache (Amendment 2); ProbLog 2.3.0 (SDD); Scallop 0.2.5,
  exact (top-k proofs with large k) and top-3 (approximate).

**Largest size finished:**

| Query | NeuroLang (lifted) | ProbLog | Scallop exact | Scallop top-3 (approx.) |
|---|---|---|---|---|
| S1 | **10⁶** | 10⁶ (279 s) | 10³ | 10⁶ |
| S2 | **10⁶** | 10⁵ | 3·10³ | 10⁶ |
| S3 | **10⁶** | 10⁵ | none (out of memory at 100) | 10⁶ |
| S4 | **10⁶** | 10⁴ | none | 10⁶ |
| S5 | **10⁶** | 10³ | none | 10⁶ |
| S6 | **10⁶** | 10⁵ (one query per answer) | 3·10³ | 10⁶ |
| U1 | none (out of memory at 100) | 100 | none | 10⁴ |
| U2 | 100 | 316 | none | 10⁵ |

- **NeuroLang at 10⁶:** 5.6–7.9 s and about 620 MB.
  - Its fixed cost per query is 0.15–1.0 s (0.53–1.48 s before the grammar cache, #1467).
  - Slopes: 0.26–0.54 for n ≥ 10³, and 0.63–0.86 for n ≥ 10⁵.
- **ProbLog:**
  - Its slopes are 1.0–1.8. It is about 40× slower on S1, its only shape reaching 10⁶.
  - At double the limits it finishes S2 and the per-answer S6 at 3·10⁵ (49 and 64 min).
  - It is faster than NeuroLang below about 100–900 tuples, depending on the query.
- **Scallop top-3** is fast but wrong. Its relative error against the exact answer is 0.6–1.0 on S1–S4 from 10³ tuples
  on, about 0.07 on S5, and up to 0.85 for the worst gene on S6.
- **Unsafe queries:** NeuroLang's model-counting fallback is no better than ProbLog's.
- **Correctness:**
  - On the micro instances, every option of every exact system equals brute force (746 runs, within 7e-14).
  - There are 153 closed-form comparisons (within 2e-11) and 119 pairwise ones (within 5e-12), with no disagreement.
- **Stated as favouring NeuroLang:** the safe queries were chosen to be liftable, and S5 and S6 need Python
  post-processing in the other systems.
- **Figures:** `scaling/results/fig1_safe_time`, `fig2_topk_error`, `fig3_unsafe_time` and `fig_memory_safe`
  (PDF + PNG), with `captions.md`, `slopes.tex` and `tables.md`.

### 3.1 Amendment 3: ProvSQL, a probabilistic SQL (`scaling/RESULTS.md`, `scaling/results/provsql/`)

- **System:** PostgreSQL 18.7 + ProvSQL 1.14.0 (`d69107ce`) + d4, built from source on Margaret. This version **implements safe plans**
  (inversion-free certification by default; a safe-query rewriter, Möbius and joint-width routes behind `provsql.provenance =
  'boolean'`), unlike the version described in its authors' ICDE 2026 paper. Options: the default, d4 forced, and `boolean`.
- **`boolean` is not eligible:** its Möbius route is nondeterministically wrong (S1 on a micro instance: P = 0 instead of 0.97 in 10
  of 60 runs; wrong again on the grid at n = 100). Default and d4 are exact everywhere they finish (to 1.8e-11; agree with NeuroLang in
  201 comparisons).
- **Default:** finishes 10^6 on S1, S2, S4, S5, S6 with slopes 0.89–0.93 (linear) in 74–156 s, of which 66–70 s is loading; times out
  on S3 at 3,162 rows. NeuroLang is 11–28× faster at 10^6 and lifts S3. With d4 forced, every safe query fails between 316 and 10^5 rows.
- **Prediction** ("like the grounding systems on S2–S5, linear on S6", default): S2, S4, S5 failed; S3 and S6 held.
- **Unsafe:** ProvSQL goes furthest of the exact systems (U1 to 316 rows, U2 to 1,000).
- **MayBMS:** not run (only a 2009 32-bit installer; no VM image).

## 4. Earlier analyses (`replication/`, `tools/hpo_benchmark/`)

- **Calibration:** the BiomedSQL engine's evidence predicates (`support_prior`, `support_graded`) give ECE 0.048.
- **Same evidence:** NeuroLang ties Sonnet reading the same evidence: Brier +0.0016 [−0.0011, +0.0044]. With the full
  table, Sonnet is ahead (+0.016).
- **Graded evidence:** its gain is not established under a locus split. 111 of the 131 evaluation genes share a locus
  with a fitting gene.
- **Ladder of FOL complexity:** the hypothesis that the engine does better on more complex formulas is not shown, and
  the second hypothesis came out reversed.
- **Latent model:** it helps where independence was wrong (−0.025), but is not ahead.
- **HPO diagnosis hybrid:** no gain (+0.028, not significant). The memorisation probe found synthetic patients −0.513,
  real patients +0.137, and recognition in 1 case of 184.

## 5. Engine and language work done along the way (NeuroLang PRs)

**Merged:**
- **Lifting:** #1414–#1418 (separator, at least k in a disjunction, shattering before planning, head constants,
  comparisons of constants, error hint) and #1440 (`PROB` over an existential).
- **Constructs:**
  - #1441 `PROB[COUNT(x) θ k | a]` (Poisson-binomial tail);
  - #1448 `EXPECT[COUNT(x) | a]`;
  - #1456 `EXPECT` projects `_`;
  - #1449 `REL_RISK[a // b]`, lifted from three positive probabilities.
- **Syntax and keywords:**
  - #1450 nullary atoms without parentheses;
  - #1455 keyword lists derived from the grammar;
  - #1460 `True`/`False` reserved, which also fixed `⊥` being silently dropped;
  - #1461 `Keyword` expressions declared by the solvers;
  - #1462 one list of aggregation names, with the limits in config;
  - #1464 `PROB`, `MARG` and `PROB[COUNT]` as IR nodes under `EventStatistic`;
  - #1465 `REL_RISK` as a node, used in the meta-analysis engine;
  - #1466 the Python builder.
- **Engine fixes:** #1454 (shattering lost a comparison in a negated existential; a single probabilistic fact in the
  REPL; negating an empty relation).
- **Guidance:** #1451 the inspection sentence.
- **Infrastructure:**
  - #1427 master CI fixed, and CI cut from 17 to 7 minutes;
  - #1458 viewer `/tmp` race;
  - #1467 grammar cache;
  - #1487 viewer column sorts through `PROB`/`EXPECT`/`REL_RISK`;
  - #1453 the contributing guide's "Code Rules".

**Open:**
- #1485: what each construct computes in plain probabilities, in the assistant's guidance (about 259 tokens).
- #1486: the REPL's 404 after a docs deploy (stale `bundle.json` in the CDN).
- #1405: this benchmark, the scaling study and the article draft.

## 6. Open items

0. Amendment 10 (ProvSQL agent arm S3, Qwen3.6-27B) ran unattended on 3-4 December (section 2.5d); Amendment 14 (qwen-3.8-27b, section 2.5c) and Amendment 15 (Sonnet 5.5) ran the same arm. Open: the Qwen3.6 truncations (a larger token cap would be a new amendment).

1. P5d: the lifted solvers refuse the single `PROB[...]` the guided agent insists on (2 questions per set unanswered);
   check whether it can lift, as an engine improvement.
2. An external benchmark (BLInD/QUITE) with LLM→ProbLog baselines. The plan is written.
3. Remove the out-of-date skip list in `check_lifted.py` (P4d, P5d, P6d).
4. Engine:
   - the model-counting fallback runs out of memory on unsafe queries;
   - the `polars` backend error (`_AggRowProxy`);
   - the composition PR (the disjoint-restriction rename on the negation path).
5. Article:
   - add the `[CITE]` references;
   - a Sonnet run without reasoning;
   - reconcile the Qwen GPU (hopper or A40);
   - the HPO licence.
6. Margaret clean-up: the superseded copy `nl_scaling/master/` (0.8 GB) and the `nl_probquery` copies once the runs
   end.

## 7. Files

| What | Path (under `tools/biomedsql_benchmark/` unless noted) |
|---|---|
| Article draft (Methods, Results) | `ARTICLE.md`, LaTeX tables in `article_tables/` |
| Benchmark protocol and results | `probquery/PROTOCOL.md`, `probquery/RESULTS.md` |
| Engine-only check, fresh set | `probquery/results/check_lifted_g.txt` |
| Scaling | `scaling/PROTOCOL.md`, `scaling/RESULTS.md`, `scaling/results/` |
| Earlier analyses | `replication/RESULTS.md`, `../hpo_benchmark/` |
| Amendment 8 analysis | `probquery/results/amend8_analysis.txt` |
