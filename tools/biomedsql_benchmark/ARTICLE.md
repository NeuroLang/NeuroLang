# Exact and verifiable probabilistic answers from a language-model agent writing probabilistic Datalog: Methods and Results (draft)

*Draft of the Methods and Results of an ICML-style paper, 2026-11-30. Every number is copied from the results and protocol files named next to
it; none is computed here. Tables are numbered in order of first mention; the LaTeX versions are in `article_tables/` (generated from this file by
`article_tables.py`). Figures are the PDFs of `scaling/results/`. `[CITE]` marks a reference still to be added.*

Language models asked a probabilistic question over a database must combine uncertain facts through joins, quantifiers and conditioning. Their
answers are usually computed by sampling, by top-k approximations or in the model's own reasoning [CITE], so nobody can check that the number is
the probability the question defines. We pair a ReAct agent with NeuroLang, a probabilistic Datalog engine whose lifted inference computes that
probability exactly in polynomial time on safe queries, and we measure accuracy, the form of the agent's programs, and the engine's scaling.

## 1. Methods

### 1.1 The system: probabilistic Datalog in NeuroLang and a ReAct agent

**Probabilistic Datalog.** A NeuroLang program holds deterministic relations, tuple-independent probabilistic relations (every row an
independent event with its own probability) and probabilistic choices (exactly one row true), and rules over them [CITE NeuroLang]. A query asks
for the probability of an event, per group of answer variables. The constructs used in this work are:
- `ans(x, p) :- PROB[e(x)] = p`, the marginal probability of the event `e` for each value of `x`;
- `PROB[e // c]`, the conditional probability of `e` given `c`;
- `EXPECT[f | e] = n`, the expected value of `f` summed over the answers of `e` (`EXPECT[1 | e]` is the expected number of answers), and
  `EXPECT[COUNT(x) | e]`, the expected number of distinct values of `x`, the other variables of `e` projected (#1448, which replaced #1444
  named in the protocol files);
- `PROB[COUNT(x) >= k | e] = p`, the probability that `e` holds for at least `k` values of `x` (#1441, which replaced #1424);
- `REL_RISK[a // b] = r`, the relative risk P(a | b) / P(a | ¬b), rewritten into the `PROB` rules of a, b and a ∧ b (#1449).

The agent runs of Section 2 used `PROB`, `//` and, from run B on, `EXPECT` (`probquery/PROTOCOL.md`, amendments 5 to 7); `PROB[COUNT]`,
`EXPECT[COUNT]` and `REL_RISK` were merged after those runs and are described in the engine's documentation (`doc/changelog.rst`).

**Lifted inference.** By the dichotomy of Dalvi and Suciu [CITE Dalvi & Suciu], a union of conjunctive queries over tuple-independent tables is
either safe, and its probability is computed by a lifted plan in time polynomial in the data, or #P-hard. NeuroLang tries two lifted solvers in
turn, a solver for the small-dichotomy fragment and the Dalvi–Suciu lifting (`small_dichotomy_theorem_based_solver`, `dalvi_suciu_lift`). A query
that neither lifts is either refused or, when the solver stack allows it, passed to weighted model counting on a sentential decision diagram
(`weighted_model_counting`, through `pysdd`). The lifted answer is exact by construction; we do not rely on that and check every answer against an
independent computation (Sections 1.3 and 1.6).

**The agent.** The agent is NeuroLang's ReAct agent, unchanged: at each step the model writes a thought and calls one tool among
`list_predicates`, `describe_predicate`, `search_values`, `check_query`, `run_query` and `final_answer`, at most 25 steps, no worked examples, no
verification round (`probquery/datalog_agent.py`). Its prompt holds the schema, the Datalog language notes of the engine's guidance, one paragraph
stating the uncertainty model and the form of the answer. The answer is the final query, run again by the harness: one row, its last numeric
value. A refused or failing query, several rows, or no final answer in 25 steps is no answer.

### 1.2 The benchmark: probabilistic questions over the BiomedSQL tables

**Database.** The five BiomedSQL tables [CITE BiomedSQL] plus four derived uncertain tables, every row an independent event
(`probquery/PROTOCOL.md`):
- `test_evidence(dataset, gene, disease, prob)`: a QTL dataset's SMR test is evidence that the gene mediates the disease, with π set by the
  test's −log10 p-value in three bins; rows with π below 0.01 are dropped;
- `dataset_reliable(dataset, prob)`: brain 0.9, blood 0.8, other 0.7;
- `indication_success(drug, mesh_heading, prob)`: by the indication's highest clinical phase, 1.0 for phase 4 down to 0.05;
- `snp_causal(snp, gene, disease, prob)`: a GWAS SNP's nearest gene is causal, 0.5 below p = 5e-8 and 0.1 below 1e-5.

`drug_target`, `drug_approved` and `dataset_organ` are deterministic. The SQL arm sees every table in DuckDB; the Datalog arm sees the same rows,
the uncertain ones as probabilistic facts.

**Levels and questions.** Seven levels of probabilistic structure, each with three templates (Table 1). Four further templates, shapes that the
lifted solvers refused while the benchmark was built (P4d, P4e, P5d, P6d), were restored as scored templates so that the template set is not
chosen by what the engine can solve (`probquery/PROTOCOL.md`, amendment 2). Hence 25 templates and 143 scored questions; instances were drawn with
a fixed seed among those whose lineage holds 2 to 20 uncertain rows, and no instance has a #P-hard query. Every question names the uncertainty
model in one sentence.

**Table 1.** Levels of probabilistic structure (`probquery/PROTOCOL.md`).

| Level | Structure | Example template |
|---|---|---|
| P1 | one uncertain row | probability that dataset D's test of gene G is evidence for PD |
| P2 | ∃ over independent rows | probability that G is evidence for PD in at least one brain dataset |
| P3 | ∃ through a join | probability that drug X targets at least one gene with evidence for PD |
| P4 | conjunction of subqueries sharing a variable (hierarchical) | probability that some target of X has both evidence for PD and a causal PD SNP |
| P5 | events sharing rows (inclusion–exclusion) | probability that G has evidence for PD in a brain dataset, or in at least two datasets |
| P6 | conditioning and negation | probability that X targets a PD-evidence gene, given that target G has evidence in some blood dataset |
| P7 | aggregation of probabilities | expected number of approved drugs, among those for indication M, that target a gene with evidence for PD |

**Gold and scoring.** The gold answer of every question is computed by enumerating all possible worlds of its lineage (at most 2^20) in plain
Python, sharing no code with NeuroLang; 10% of the questions are also checked by Monte Carlo (10^6 samples, within 3 standard errors). An answer
is correct within 1e-3 absolute of the gold (P7: within 1% relative). Intervals are 95% bootstrap intervals that resample templates, 10,000 draws.

### 1.3 Arms and models

Three arms, one run per question (`probquery/PROTOCOL.md`; the result files label them S0, S1, S2):
- **model alone**: the question and the schema, no database;
- **model + SQL**: a ReAct agent with one tool, `run_sql` (DuckDB, read-only, 200 rows shown), the schema and the uncertainty paragraph, no
  Python and no calculator; the answer is a number;
- **model + probabilistic Datalog**: the agent of Section 1.1 on an engine holding the same data, with the two lifted solvers only, so a
  refusal is a failure of that question.

Two models: **Sonnet 5.5** through OpenRouter, and **Qwen3.6-27B**, dense, open weights (official FP8 release), served with vLLM on the Margaret
cluster with native tool calls and thinking on, temperature 0, context 65,536 tokens, `max_tokens` 8,000 (amendments 3 and 4). The step cap is
25 in every arm. For every question and arm the harness logs tokens, cost at list price, model calls, tool calls and failed tool calls, agent
time (model plus tool) and the length of the final query (amendment 1).

### 1.4 Pre-registration

Every primary reading was written down before the run it describes, with its rule and, where there was one, the prediction; analyses
marked exploratory (the error analysis, the call breakdown) were not. Each protocol and
amendment has its time in an `.at` file next to it, and a deviation found afterwards is reported as a deviation. Table 2 lists the amendments of
the probabilistic-question benchmark; the scaling study has its own (Section 1.6).

**Table 2.** Amendments of `probquery/PROTOCOL.md`, all written before the runs they describe.

| Amendment | Date | Content |
|---|---|---|
| 1 | 2026-11-25 | log the effort of each answer: tokens, cost, calls, failed calls, time, length of the final query |
| 2 | 2026-11-25 | the build: 21 templates, the 4 refused shapes restored as scored templates, the engine and guidance of the Datalog arm |
| 3 | 2026-11-25 | a second model, Qwen3.5-122B-A10B |
| 4 | 2026-11-25 | Qwen3.6-27B instead, at the user's choice, before any Qwen answer existed |
| 5 | 2026-11-26 | declarativeness classifier; run A (engine fixes #1414–#1418, prompts unchanged); run B (three guidance rules) |
| 6 | 2026-11-29 | run C: the scope of `EXPECT`, Qwen, P7 only |
| 7 | 2026-11-29 | run D: how to look at a probabilistic relation, on the 15 questions where run B hit that refusal |

The primary reading of the base protocol (H7) is a difference of differences: (Datalog − SQL accuracy on the pooled P4 to P7) − (the same on the
pooled P1 and P2), above 0 if the Datalog arm's advantage grows with the probabilistic structure.

### 1.5 Declarativeness of the agent's programs and where its calls go

**Classifier.** A rule on the final program (`probquery/classify_queries.py`, written before runs A and B and applied to old and new answers
alike) puts each answer in one of five classes:
- **declarative**: exactly one top-level probability construct answers the question, with no arithmetic or aggregation applied to a variable it
  binds and no probability written as a numeric constant;
- **hybrid**: probability constructs whose values are combined by arithmetic or aggregation;
- **hand-grounded**: otherwise declarative, but quoting a constant, such as a gene or a dataset, that the question does not mention, that is,
  entities found by inspecting the data;
- **hand-coded**: no probability construct, or probabilities written as constants;
- **no answer**.

Twenty answers, drawn with seed 0, were also classified by hand. A declarative answer is the one whose number the engine alone has computed, and
hence the one that can be verified by re-running a single query.

**Call breakdown.** `probquery/calls_taxonomy.py` reads the logs of the Datalog arm and counts, per question, the model calls, the data searches
(`search_values`), the failed query calls by kind of error, and the query calls made after the first one whose result already holds the final
answer (exploratory; no model call).

### 1.6 Scaling study

**Claim and systems.** For safe queries, NeuroLang's lifted plans should grow polynomially in the data while grounding-based systems grow faster
or fail; for #P-hard queries no exact system is expected to scale (`scaling/PROTOCOL.md`). We compare NeuroLang with ProbLog 2.3.0 [CITE ProbLog]
(grounding, then compilation to an SDD, `pysdd` 1.0.7) and with Scallop [CITE Scallop] (`scallopy` 0.2.5, built from source) in two modes: top-k
proofs with k = 10^9, which keeps every proof and is exact, and top-3, Scallop's default approximate mode, labelled approximate everywhere.

**Queries.** Eight queries over the schema of Section 1.2 (Table 3): six safe ones, one per probabilistic level P2 to P7, and two unsafe
ones. In S2 to S5 the lineage of the answer grows with the data, which is the regime that separates lifted plans from grounding; S1 has 6 answers
whose lineage grows; S6 has many answers of constant-size lineage. NeuroLang answers S5 with `//` and S6 with a sum; ProbLog uses `evidence` for S5,
Scallop a ratio of two relations, and both sum S6's per-gene answers in Python.

**Table 3.** Queries of the scaling study (`scaling/PROTOCOL.md`; `te` = `test_evidence`, `R` = `dataset_reliable`, `O` = `dataset_organ`,
`T` = `drug_target`, `C` = `snp_causal`).

| Id | Shape (level) | Query |
|---|---|---|
| S1 | existence over rows (P2), 6 answers | `ans(s) :- te(d, g, s)` |
| S2 | existence through a join (P3) | `ans :- T(x, g), te(d, g, 'AD')` |
| S3 | shared variable (P4) | `ans :- R(d), te(d, g1, 'AD'), te(d, g2, 'PD')` |
| S4 | union sharing tuples (P5) | `ans :- te(d, g, 'AD'), O(d, 'brain')` ∨ `ans :- te(d, g, 'AD'), R(d)` |
| S5 | conditional (P6) | P(∃ te(d, g, 'AD') ∧ R(d) \| ∃ te(d2, g2, 'AD') ∧ O(d2, 'brain')) |
| S6 | expected count (P7) | Σ over genes g of P(∃d te(d, g, 'AD') ∧ R(d)) |
| U1 | unsafe, R(x) S(x, y) T(y) | `ans :- snp_flag(s), C(s, g, 'AD'), gene_marker(g)` |
| U2 | unsafe, non-hierarchical | `ans :- R(d), te(d, g, 'AD'), C(s, g, 'AD')` |

**Data.** Tuple-independent tables with the schema above, drawn with fixed seeds from the histograms of the real tables (`scaling/gen_data.py`).
The scale parameter n, the rows of `test_evidence`, takes nine values from 10^2 to 10^6 in half decades. The deterministic tables grow with n at
the real ratio of 28 datasets per 5,979 evidence rows, at least 4. The probabilities of `test_evidence` and `snp_causal` are multiplied by
min(1, 10 / rows), so that the expected number of true rows stays about 3 and the answers stay inside (0, 1); unscaled, any existence query over
10^5 rows is 1.0 in floating point and an agreement test would be vacuous. Two real anchors add the BiomedSQL tables themselves: `real`,
unmodified, with 805 rows of probability 1.0, so that existence answers saturate, and `realscaled`, with the probabilities scaled as above. The x
axis of every figure is the number of uncertain tuples the query loads.

**Tuning.** Every system gets the same rule (`scaling/PROTOCOL.md`, amendment 1 (c)). The menu is: for ProbLog, three knowledge compilers (`sdd`,
`fsdd`, `ddnnf`), evidence propagation for S5 and one query per answer for S1 and S6; for Scallop exact, k from 10 to 10^9, the smallest k that
stays exact; for NeuroLang, the two documented settings that change speed, the relational backend (`pandas` or `polars`) and contractions in the
probabilistic solver. Each option was run once at n = 10^3 and 10^4 on an exclusive node; it is eligible only if it equals the possible-worlds
enumeration on the 12 micro instances, and it replaces the default only if it finishes more dev sizes, or is at least 10% faster at the largest.
The choice was frozen before the grid (`scaling/results/tuning.json`), and both the default and the chosen option set run the whole grid.

**Hardware, caps and repeats.** Every timed run is one process with one thread per library, in a Slurm array task with `--exclusive --mem=0` on
nodes of one type (Intel Xeon E5-2695 v3 at 2.30 GHz, 56 logical CPUs, 503 GB). The primary time is `load + infer`, measured in the process with
library imports excluded; we report the median of 3 consecutive repeats with the minimum and maximum. Caps are 30 min wall and 32 GiB of address
space. At the first size where a repeat fails, the 3 repeats are completed, one more run is made at double caps (2 h, 64 GiB) and reported apart,
and the chain stops. Slopes are least-squares slopes of log time on log tuples over two ranges fixed beforehand, n ≥ 10^3 and n ≥ 10^5, on sizes
where all repeats finished and were exact, with at least 3 points.

**NeuroLang rerun (amendment 2).** The grid ran with NeuroLang at commit `2658dd89d`. It was rerun for NeuroLang only on master `f212ec64b`,
which adds engine fixes and a cache of the compiled Datalog grammar (#1467); ProbLog and Scallop cells were reused, their versions and data being
fixed. The grammar cache is warm, as a user's would be: in each chain task, the first process compiles the grammar into a fresh cache on the
node's disk and the timed runs load it. One cold-cache run per query at n = 10^2 is reported apart. One cold run per query cost 0.30 to 0.51 s more on five of the six safe queries (Section 2.5), consistent with the cost a user pays once.

**Correctness.** Four checks, the same for every system (`scaling/check.py`):
1. on 12 micro instances (at most 18 uncertain rows per query), every exact mode and every eligible option set must equal the enumeration of all
   possible worlds to 1e-9;
2. at every size, S1 to S6 are compared with their closed forms (they are read-once or independent across datasets and genes);
3. at every size where two exact modes finish, their answers must agree to 1e-9;
4. Scallop top-3's relative error is measured against the agreed exact answer.

A disagreement of NeuroLang would be an engine bug, fixed at the root in a separate pull request with a brute-force test.

## 2. Results

### 2.1 Accuracy

With Sonnet 5.5 both agent arms are near the ceiling: an accuracy of 0.958 with SQL and 0.993 with probabilistic Datalog (Table 4).
The model alone gets 4%, so the questions need the data. With Qwen3.6-27B the two agent arms tie at 0.867.

**Table 4.** Accuracy by level and arm, 143 scored questions, one run each; 95% intervals resample templates (`probquery/RESULTS.md`).

| Level | Sonnet alone | Sonnet + SQL | Sonnet + Datalog | Qwen alone | Qwen + SQL | Qwen + Datalog |
|---|---|---|---|---|---|---|
| P1 | 0.17 | 1.00 | 1.00 | 0.11 | 1.00 | 1.00 |
| P2 | 0.00 | 0.83 | 1.00 | 0.00 | 0.72 | 0.94 |
| P3 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.89 |
| P4 | 0.00 | 0.96 | 1.00 | 0.00 | 0.89 | 0.88 |
| P5 | 0.00 | 0.96 | 0.96 | 0.00 | 0.83 | 0.83 |
| P6 | 0.14 | 0.95 | 1.00 | 0.14 | 0.81 | 0.62 |
| P7 | 0.00 | 1.00 | 1.00 | 0.00 | 0.83 | 0.94 |
| All (143) | 0.04 [0.00, 0.11] | 0.958 [0.909, 0.993] | 0.993 [0.978, 1.000] | 0.035 [0.000, 0.089] | 0.867 [0.771, 0.953] | 0.867 [0.776, 0.938] |

The primary reading H7 is **not shown** for either model: −0.061 [−0.250, +0.045] for Sonnet (−0.069 [−0.250, +0.036] without the four restored
templates) and −0.134 [−0.341, +0.028] for Qwen. Both agents are near the ceiling at every level, so the advantage cannot grow with the level.
For Sonnet, Datalog minus SQL is +0.022 [0.000, +0.054] on P4 to P7 and +0.035 [0.000, +0.084] on all levels; for Qwen, +0.000 [−0.073, +0.075]
on all levels and −0.022 [−0.120, +0.068] on P4 to P7.

The errors differ in kind. Five of the six errors of Sonnet with SQL are queries that only retrieved rows, after which the model composed the
probabilities in its own reasoning and got the arithmetic wrong; the sixth enumerated possible worlds in SQL and got the sum wrong. The one
Datalog error (P5d-1) was a probability formula derived by hand and written as Datalog arithmetic. With Qwen the Datalog misses are translation
errors, not refusals (zero lifting refusals): a dropped "given" in 5 of the 6 P6a questions and quantifiers in the wrong scope. Qwen's SQL grows
with the level and its Datalog does not: at P5, 13.3 lines of SQL (433 characters) against 2.0 lines of Datalog (184).

These results demonstrate that, on this benchmark, writing probabilistic Datalog is as accurate as writing SQL and moves the probability
computation out of the model; they do not show an accuracy advantage that grows with the structure of the question.

### 2.2 Effort and cost

The Datalog arm costs more per correct answer (Table 5). With Sonnet it is 1.72 [1.49, 1.97] times the SQL arm's cost per correct answer and
takes 12.7 s of agent time against 7.7 s. The NeuroLang harness adds about 65 s of wall time per question that is neither model nor tool time.
SQL's short queries partly reflect arithmetic moved out of SQL into the model's reasoning, which the query-length measure does not see.

**Table 5.** Effort per question, Sonnet 5.5, all levels; means, intervals over templates (`probquery/RESULTS.md`).

| | Sonnet + SQL | Sonnet + Datalog |
|---|---|---|
| Cost | $0.030 | $0.053 |
| Cost per correct answer | $0.031 | $0.053 (ratio 1.72 [1.49, 1.97]) |
| Model calls | 2.1 | 2.8 |
| Failed tool calls | 0.02 | 0.09 |
| Agent time (model + tool) | 7.7 s | 12.7 s |
| Final query | 149 characters, 1.2 lines | 162 characters, 2.6 lines |

The whole Sonnet run cost $1.03 (alone), $1.63 (SQL) and $2.01 (Datalog), as billed. Run A, with the engine fixes, cost $1.46 for the Datalog arm,
and run B $1.47. In short, exactness costs about 1.7 times as much per correct answer with Sonnet at these sizes.

### 2.3 Declarativeness: engine fixes and guidance

Accuracy hides how an answer is reached. In the first Sonnet run, 14 questions hit a lifting refusal and ended hybrid or hand-grounded
(`probquery/PROTOCOL.md`, amendment 5); the fixes of those refusals were then merged (#1414–#1418). Run A repeats the Sonnet Datalog arm on that master with
prompts and guidance unchanged; run B adds three guidance rules (write the whole question as one `PROB[...]` query, use `//` for "given", never
combine probabilities by arithmetic) and the syntax of `EXPECT` (Table 6).

**Table 6.** Declarativeness and accuracy of the Datalog arm, runs A and B; paired differences by question, intervals resample templates
(`probquery/RESULTS.md`). Run B with Qwen includes the rerun of five questions lost to a server failure (Section 3).

| | Sonnet original | Sonnet run A | Sonnet run B | Qwen original | Qwen run B |
|---|---|---|---|---|---|
| Correct | 142 / 143 | 143 / 143 | 143 / 143 | 124 / 143 | 132 / 143 |
| Declarative | 112 (78%) | 126 (88%) | 142 (99%) | 90 (63%) | 141 (99%) |
| Paired difference, declarative | | +0.098 [+0.007, +0.225] (vs original) | +0.112 [−0.007, +0.256] (vs A) | | +0.357 [+0.227, +0.500] (vs original) |
| Paired difference, correct | | | 0 | | +0.056 [−0.067, +0.177] |
| P7 written with `EXPECT` | · | 0 / 18 | 18 / 18 | 0 / 18 | 18 / 18 |

The pre-registered readings, stated as confirmed or not:
1. **Run A, declarative share (primary): confirmed.** +9.8 points, interval excluding 0. All 14 questions that hit a refusal are now answered by
   one `PROB[...]` query (1 of 14 before); 14 answers became declarative and none moved the other way. The 17 remaining hybrid answers are all P7,
   a sum of `PROB` results by `AGGREGATE`, the only way to write an expectation before `EXPECT`.
2. **Run B, declarative share: confirmed for Qwen** (+0.357, interval excluding 0); **for Sonnet the interval touches 0**, from an 88%
   baseline. One Sonnet and two Qwen answers remain non-declarative.
3. **Run B, accuracy: not shown.** Unchanged for Sonnet; +5.6 points for Qwen with the interval across 0.
4. **Run B, specific prediction (P6a "given" questions answered with `//` and correctly): confirmed.** Qwen's P6a questions went from 5 of 6 wrong
   (none with `//`) to 6 of 6 right, all with `//`.
5. **Run C, specific prediction (the 9 wrong P7 answers of run B become correct and the 9 right ones stay right): partly confirmed.** Qwen fell
   from 17/18 to 9/18 on P7 in run B: it wrote every P7 question with `EXPECT` and left free in the event variables the question does not count,
   so `EXPECT[1 | ...]` counted combinations. One sentence on the scope of `EXPECT` (run C) brought P7 to 12/18: the 4 wrong P7b answers became
   correct, the 5 wrong P7a answers stayed wrong, and one right P7a answer was lost (Table 7). The remaining errors leave anonymous variables of
   a 22-column table outside `exists(...)`; `EXPECT[COUNT(x) | ...]`, merged afterwards (#1448), projects them.
6. **Run D, prediction (refusals of a plain query on a probabilistic relation fall to near 0): partly met.** On the 15 questions where run B hit
   that refusal, Qwen went from 15 refusals in 14 questions to 5 in 4, and from 8.9 to 5.9 model calls per question; Sonnet from 2 in 2 to 1 in 1.
   The questions were selected on run B's refusals, so part of the fall is regression to the mean.

**Table 7.** Run C, Qwen3.6-27B, P7 only (`probquery/RESULTS.md`, amendment 6).

| Template | Run B | Run C |
|---|---|---|
| P7a (drugs with an indication, then targets with evidence) | 1 / 6 | 0 / 6 |
| P7b (target genes with evidence in a reliable dataset) | 2 / 6 | 6 / 6 |
| P7c (reliable datasets where a target has evidence) | 6 / 6 | 6 / 6 |
| All P7 | 9 / 18 | 12 / 18 |

The classifier agreed with a hand reading on 20 of 20 answers. These results suggest that engine coverage and guidance both turn the agent's
answers into single verifiable queries: for Sonnet each added about ten points (+0.098 for the fixes, +0.112 for run B, whose guidance and
`EXPECT` cannot be separated), and for Qwen run B added 0.357, at a cost on P7 where the guidance was incomplete.

**Held-out rerun on current NeuroLang (amendment 8).** Runs B to D used the 143 questions the guidance was tuned on, on a master of 27 November. We reran
Qwen3.6-27B on NeuroLang `e3ff28833` (#1485 on top of master of 30 November; #1485 was not merged) with two arms: **Q0**, the base guidance only (317
tokens), and **QG**, the frozen guidance of runs B to D (565 tokens), on **136 fresh questions** (a new seed, every original instance removed from the
pools, same 23 templates; P4e and P6d have no unseen valid instance) and on the original 143. Both arms also carry the repository's own syntax
reference, which now includes the inspection sentence, the scope of `EXPECT`, `EXPECT[COUNT]`, `REL_RISK` and #1485's equivalences, so Q0 is a control
without the benchmark's guidance, not without guidance (Table 6b).

**Table 6b.** Qwen3.6-27B, Datalog arm, current NeuroLang (`probquery/RESULTS.md`, amendment 8); paired differences by question, intervals resample templates.

| | Q0 fresh | QG fresh | Q0 original | QG original | Qwen original S2 | Qwen run B |
|---|---|---|---|---|---|---|
| Correct | 130 / 136 | 130 / 136 | 136 / 143 | 139 / 143 | 124 / 143 | 132 / 143 |
| Declarative | 127 (93%) | 132 (97%) | 135 (94%) | 140 (98%) | 90 (63%) | 141 (99%) |
| QG − Q0, accuracy | | 0.000 [−0.101, +0.118] | | +0.021 [−0.021, +0.084] | | |
| QG − Q0, declarative | | +0.037 [+0.007, +0.074] | | +0.035 [+0.000, +0.077] | | |
| Q0 − original S2, accuracy / declarative | | | +0.084 [+0.034, +0.139] / +0.315 [+0.194, +0.452] | | | |

7. **Declarative share, QG − Q0 on the fresh set (primary; prediction: a clear margin, at least +0.10): not shown.** +0.037, interval above 0 but below the
   registered margin; Q0 is already 93% declarative.
8. **Accuracy, QG ≥ Q0 on the fresh set: met without an effect** (130 and 130 of 136). QG fixes the "given" questions (P6a: Q0 drops the condition in
   12 of 12, QG is right in 10 of 12) and loses elsewhere: a shared variable in four P6c questions, and two P5d questions per set left unanswered
   after 25 steps, because the rule "one `PROB` query" pushes the model to a form the lifted solvers refuse.
9. **Engine since the original S2 run, original set: confirmed.** Q0 is right on 136 against 124 questions (+0.084 [+0.034, +0.139]) and declarative on
   94% against 63%; this is the engine and the repository's syntax reference together.
10. **P7 improves over run B: confirmed.** 18/18 for both arms (run B 9/18, run C 12/18), mostly with `EXPECT[COUNT]`; no benchmark sentence is needed.
11. The inspection sentence matters in the guidance section more than in the reference: 29 refused plain queries on a probabilistic relation for Q0
    against 5 for QG, with the sentence in both. No internal error remains (51 failed calls in run B), and no engine bug was found.

### 2.4 Where the model calls go

Qwen spends its extra calls on failures and data searches, not on confirmation (Table 8). In run B it made 0.93 failed query calls per question
and 0.19 query calls after the first result holding the answer, so a stopping rule would save little.

**Table 8.** Model calls of the Datalog arm per question (`probquery/RESULTS.md`, `probquery/results/calls_taxonomy.txt`).

| Per question | Sonnet original | Sonnet run A | Sonnet run B | Qwen original | Qwen run B |
|---|---|---|---|---|---|
| Calls (mean / median) | 3.7 / 3 | 2.9 / 3 | 3.2 / 3 | 7.8 / 7 | 4.9 / 4 |
| Questions above 10 calls | 7 | 0 | 1 | 34 | 5 |
| Data searches (`search_values`) | 0.87 | 0.64 | 0.85 | 2.49 | 1.55 |
| Failed query calls | 0.37 | 0.10 | 0.10 | 1.82 | 0.93 |
| Query calls after the first that holds the answer | 0.10 | 0.06 | 0.17 | 0.80 | 0.19 |

The failed query calls of Qwen run B were internal errors (51, 0.36 per question), parse errors (33), plain queries on a probabilistic relation
(15), undefined predicates (11), unbound variables (9) and others (15). All 51 internal errors were one engine bug, a `PROB` over an `exists` with a
deterministic atom, fixed since (#1440). The parse errors were mostly nullary predicates written without parentheses, which #1450, merged since,
allows in the standard syntax; whether it accepts these exact programs is not tested. Hence the commonest failure of Qwen in run B came from an
engine defect that is now fixed, and most of its parse errors are targeted by another.

### 2.5 Scaling

NeuroLang answered all six safe queries at every size up to 10^6 rows of `test_evidence`, about one million uncertain tuples, with lifted
plans, in 5.6 to 7.9 s and about 620 MB (Fig. 1, Table 9). ProbLog reached 10^6 only on S1, in 279 s, and failed between 10^3 and 3 × 10^5
tuples on the other five; Scallop's exact mode finished at most 3,162 rows, and failed at 100 rows on S3, S4 and S5.

**Figure 1** (`scaling/results/fig1_safe_time.pdf`). Time to answer the six safe queries against the number of uncertain tuples loaded, median of
3 repeats of `load + infer` with min–max bars, exclusive nodes. Solid lines and filled markers: exact methods (NeuroLang lifted; ProbLog with
the option set chosen on the dev subset; Scallop top-k proofs with k large). Dashed line, open markers: Scallop top-3, approximate. Lighter lines:
default options where the tuned ones differ. Dotted blue line: NeuroLang at commit `2658dd89d`, superseded. Markers on the 30 min line: the first
size at which all 3 repeats timed out or ran out of memory (32 GiB). Stars: the real BiomedSQL tables.

**Table 9.** Summary of the scaling grid, median `load + infer` (`scaling/RESULTS.md`, `scaling/results/tables.md`; NeuroLang at `f212ec64b`,
the others reused from amendment 1). T/O: timeout at 30 min; OOM: out of memory at 32 GiB.

| Query | NeuroLang at 10^6 | ProbLog | Scallop exact | Scallop top-3 at 10^6 (approx.) |
|---|---|---|---|---|
| S1 | 6.08 s | 279 s at 10^6 | 46 s at 1000, OOM at 3162 | 12 s |
| S2 | 6.66 s | 193 s at 10^5, T/O at 316228 | 153 s at 3162, OOM at 10^4 | 20 s |
| S3 | 5.66 s | 699 s at 10^5, OOM at 316228 | OOM at 100 | 16 s |
| S4 | 6.43 s (tuned) / 5.69 s | 23 s at 10^4, OOM at 31623 | OOM at 100 | 15 s |
| S5 | 7.50 s (tuned) / 7.87 s | 0.35 s at 1000, OOM at 3162 | OOM at 100 | 16 s |
| S6 | 5.57 s | per answer: 357 s at 10^5, T/O at 316228 | 8.26 s at 3162, OOM at 10^4 | 20 s |
| U1 | OOM at 100 (647 tuples) | 0.39 s at 100, OOM at 316 | OOM at 100 | 118 s at 10^4, OOM at 31623 |
| U2 | 2.13 s at 100, T/O at 316 | 2.5 s at 316, OOM at 1000 | OOM at 100 | 25 s at 10^5, OOM at 316228 |

**Growth.** The slopes of log time on log tuples are 0.26 to 0.54 for NeuroLang over n ≥ 10^3 and 0.63 to 0.86 over n ≥ 10^5 (Table 10):
sub-linear, the remaining fixed cost of planning still weighing at 10^5. ProbLog is linear on S1 (0.97 and 0.99), on that shape it matches
NeuroLang's growth and not its constant (279 s against 6.08 s at 10^6); on S2, S3, S4 and S6 its slope is 1.23 to 1.83. Scallop top-3 is linear
(0.83 to 0.90 over n ≥ 10^3), 12 to 20 s at 10^6.

**Table 10.** Slopes of log(median time) on log(uncertain tuples), with standard error and number of points (`scaling/results/slopes.md`;
`slopes.tex` is the LaTeX version). Only chains with at least 3 sizes finished are listed.

| Query | System | Options | slope, n ≥ 10³ (points) | slope, n ≥ 10⁵ (points) | wall-time slope, n ≥ 10³ |
|---|---|---|---|---|---|
| S1 | NeuroLang (lifted) | default | 0.54 ± 0.07 (7) | 0.86 ± 0.01 (3) | 0.17 |
| S1 | ProbLog | default | 0.97 ± 0.02 (7) | 0.99 ± 0.00 (3) | 0.77 |
| S1 | Scallop top-3 (approx.) | default | 0.86 ± 0.05 (7) | 1.01 ± 0.01 (3) | 0.39 |
| S2 | NeuroLang (lifted) | default | 0.46 ± 0.07 (7) | 0.81 ± 0.02 (3) | 0.16 |
| S2 | ProbLog | default | 1.36 ± 0.10 (5) | · | 1.02 |
| S2 | Scallop top-3 (approx.) | default | 0.90 ± 0.04 (7) | 1.03 ± 0.04 (3) | 0.47 |
| S3 | NeuroLang (lifted) | default | 0.42 ± 0.07 (7) | 0.77 ± 0.00 (3) | 0.13 |
| S3 | ProbLog | default | 1.23 ± 0.06 (5) | · | 1.20 |
| S3 | Scallop top-3 (approx.) | default | 0.89 ± 0.05 (7) | 1.02 ± 0.02 (3) | 0.44 |
| S4 | NeuroLang (lifted) | default | 0.34 ± 0.06 (7) | 0.68 ± 0.01 (3) | 0.12 |
| S4 | NeuroLang (lifted) | contractions=False (tuned) | 0.36 ± 0.07 (7) | 0.70 ± 0.03 (3) | 0.15 |
| S4 | ProbLog | default | 1.83 ± 0.45 (3) | · | 1.37 |
| S4 | Scallop top-3 (approx.) | default | 0.84 ± 0.05 (7) | 1.01 ± 0.03 (3) | 0.44 |
| S5 | NeuroLang (lifted) | default | 0.27 ± 0.06 (7) | 0.63 ± 0.09 (3) | 0.13 |
| S5 | NeuroLang (lifted) | contractions=False (tuned) | 0.26 ± 0.06 (7) | 0.63 ± 0.05 (3) | 0.15 |
| S5 | Scallop top-3 (approx.) | default | 0.83 ± 0.06 (7) | 1.00 ± 0.03 (3) | 0.42 |
| S6 | NeuroLang (lifted) | default | 0.45 ± 0.08 (7) | 0.77 ± 0.02 (3) | 0.11 |
| S6 | ProbLog | per_answer=True (tuned) | 1.29 ± 0.11 (5) | · | 1.14 |
| S6 | Scallop top-3 (approx.) | default | 0.87 ± 0.05 (7) | 0.97 ± 0.01 (3) | 0.44 |
| U1 | Scallop top-3 (approx.) | default | 1.89 ± 0.13 (3) | · | 1.76 |
| U2 | Scallop top-3 (approx.) | default | 1.20 ± 0.09 (5) | · | 0.77 |

**The fixed cost and the grammar cache.** The rerun on master `f212ec64b` lowered NeuroLang's floor, its median time at n ≤ 10^3, from 0.53–1.48 s
to 0.15–1.03 s, by 0.29 to 0.49 s on every safe chain (`scaling/results/compare_a2.md`). One cold-cache run per query at n = 10^2, the first process on
the node, was 0.30 to 0.51 s slower than the warm median on five of the six safe queries (no difference on S5, whose warm repeats at 10^2
range from 1.03 to 1.38 s), consistent with the 0.3 to 0.5 s of grammar compilation that #1467 documents; all ten chains ran on one node, marg012. Hence default ProbLog
is now faster than NeuroLang only up to 243 to 247 tuples on S1, S2 and S6, and up to 104 on S3, against 929 to 934 and 247 before; on S4 and
S5, where NeuroLang's floor is 0.49 to 1.03 s, ProbLog remains faster up to 934 tuples. The slopes rose (from 0.21–0.35 to 0.26–0.54 over
n ≥ 10^3) because the constant fell; the times at 10^6 did not change beyond node-to-node noise.

**Failures and double caps.** Every failure was repeated 3 times at the same status; no cell was mixed. At double caps (2 h, 64 GiB; Table 11),
ProbLog finished S2 at 316,228 rows in 2,933 s and S6 per answer in 3,862 s, so these two timeouts are 1.6 and 2.1 times beyond the cap, not a
wall; every out-of-memory failure of ProbLog and Scallop exact stayed out of memory at 64 GiB.

**Table 11.** Double-cap runs, one at the failing size of each chain (`scaling/results/tables.md`).

| Query | System / options | failing size | standard caps (3 repeats) | double cap | wall (s) | peak memory (MB) |
|---|---|---|---|---|---|---|
| S1 | Scallop exact `default` | 3162 | oom (oom,oom,oom) | oom | 660 | 64300 |
| S1 | Scallop exact `k=1000` | 3162 | oom (oom,oom,oom) | oom | 733 | 64046 |
| S2 | ProbLog `default` | 316228 | timeout (timeout,timeout,timeout) | ok, 2933 s | 2938 | 1913 |
| S2 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 642 | 64299 |
| S3 | ProbLog `default` | 316228 | oom (oom,oom,oom) | oom | 2246 | 64859 |
| S3 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 64245 |
| S4 | ProbLog `default` | 31623 | oom (oom,oom,oom) | oom | 690 | 65328 |
| S4 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 529 | 63760 |
| S5 | ProbLog `default` | 3162 | oom (oom,oom,oom) | oom | 2590 | 65326 |
| S5 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 610 | 63932 |
| S6 | ProbLog `default` | 10000 | oom (oom,oom,oom) | oom | 1110 | 64689 |
| S6 | ProbLog `per_answer=True` | 316228 | timeout (timeout,timeout,timeout) | ok, 3862 s | 3866 | 1211 |
| S6 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 577 | 64185 |
| U1 | NeuroLang `default` | 100 | oom (oom,oom,oom) | oom | 1643 | 59772 |
| U1 | ProbLog `default` | 316 | oom (oom,oom,oom) | oom | 1429 | 65265 |
| U1 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 593 | 60184 |
| U1 | Scallop top-3 (approx.) `default` | 31623 | oom (oom,oom,oom) | oom | 169 | 54089 |
| U2 | NeuroLang `default` | 316 | timeout (timeout,timeout,timeout) | oom | 3720 | 64232 |
| U2 | ProbLog `default` | 1000 | oom (oom,oom,oom) | oom | 1119 | 65327 |
| U2 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 57853 |
| U2 | Scallop top-3 (approx.) `default` | 316228 | oom (oom,oom,oom) | ok, 237 s | 292 | 34915 |

**Approximation error.** Scallop top-3 is not an exact competitor (Fig. 2). Against the exact answer, its median relative error over S1's six
answers is 0.16 at 100 rows and 1.00 from 10^5 on; on S2, S3 and S4 it is 0.55 to 0.91 at 100 rows and 1.0 from 10^5, the returned probability
being about 10^-10 where the exact one is 10^-4 to 10^-1; on S5 it is 0.04 at 100 rows and 0.069 at 10^6; on S6 the median over genes is 0 and
the maximum rises from 0.06 to 0.85.

**Figure 2** (`scaling/results/fig2_topk_error.pdf`). Relative error of Scallop top-3 against NeuroLang's exact answer (itself checked against the
closed forms and, where they finish, ProbLog and Scallop exact), median over a query's answers with a band to the maximum; for S6, only the
maximum (dotted).

**Unsafe queries.** No exact system scales on U1 and U2 (Fig. 3). NeuroLang's lifted solvers refuse them and its model-counting fallback runs
out of memory on U1 at 647 tuples, at both caps, and on U2 it times out at 1,444 tuples, then runs out of memory at double caps; ProbLog reaches 647 (U1) and 1,444 (U2) tuples and Scallop exact fails at 100
rows. On #P-hard queries NeuroLang has no advantage.

**Figure 3** (`scaling/results/fig3_unsafe_time.pdf`). U1 and U2, conventions of Fig. 1.

**Real anchors.** On the real BiomedSQL tables (about 6,000 uncertain tuples), NeuroLang took 0.18 to 1.16 s, ProbLog 1.18 to 39 s on S1 to S4
and ran out of memory on S6 by default (5.89 to 6.00 s per answer), and Scallop exact finished only S2. The real data are one size, not a trend.

These results demonstrate that lifted inference keeps exact answers to safe queries within seconds at a million uncertain tuples, where
grounding and knowledge compilation run out of time or memory between 10^3 and 3 × 10^5 tuples;
on #P-hard queries they show nothing in NeuroLang's favour.

**ProvSQL** (`scaling/PROTOCOL.md` amendment 3, `scaling/results/provsql/`). We added ProvSQL 1.14.0 [CITE ProvSQL], a probabilistic
SQL on PostgreSQL 18.7, with three option sets: its default (a cost-based chooser of exact methods, including an inversion-free
certifier for safe queries), knowledge compilation with d4 forced, and the `boolean` provenance class (a safe-query rewriter). The
`boolean` class was excluded before the runs: its Möbius route returned a wrong probability on one micro instance in 10 of 60 runs. With
its default, ProvSQL answered S1, S2, S4, S5 and S6 exactly up to 10^6 rows, linearly (slopes 0.89 to 0.93), in 74 to 156 s, 11 to 28 times
NeuroLang's time (most of it loading the provenance); it timed out on S3 at 3,162 rows. With d4 forced, every safe query failed between
316 and 10^5 rows, like ProbLog. On the unsafe queries ProvSQL went further than the other exact systems (U1 to 316 rows, U2 to 1,000).
Lifted inference is therefore not unique to NeuroLang among current systems: what separates the systems at scale is whether their default
path is lifted (or tractable-circuit) or grounded, and, between the two lifted ones, a constant factor and S3.

### 2.6 Correctness

No exact system gave a wrong answer anywhere (`scaling/RESULTS.md`).
1. **Possible worlds.** On the 12 micro instances and 8 queries, all 746 non-degenerate runs of every menu option set of NeuroLang, ProbLog and
   Scallop exact equalled the enumeration, the largest difference 7.1e-14; at `f212ec64b`, NeuroLang's three option sets again equalled it on
   all 92 non-degenerate pairs each (7.1e-14).
2. **Closed forms and agreement.** At every size, 153 comparisons of an exact run with the closed forms of S1 to S6 (largest difference 9.8e-12 absolute,
   1.9e-11 relative) and 119 pairwise comparisons between exact runs (largest 4.8e-12) found no disagreement (`scaling/results/agree.json`).
3. **Old against new.** Every NeuroLang answer at `f212ec64b` equals the answer at `2658dd89d`, cell by cell, with the same solver and the same
   status (`compare_a2.md`): the merged stack introduced no regression on these queries, and no engine pull request was needed.
4. **Finite k.** Scallop exact with a tuned finite k is inexact at every size from 3,162 on (14 cells), as the protocol anticipated; those
   cells are not drawn as exact.

In short, the speed of the lifted plans was not bought with approximation: every NeuroLang answer that could be checked equals the exact
probability, by enumeration on the micro instances, by closed forms on the safe queries at every size, and against the other exact systems
where they finish (for the unsafe queries, only at the smallest sizes).

### 2.7 Additional analyses

Five earlier studies on the same SMR evidence and on rare-disease diagnosis bear on what exactness buys. They are reported in full in the files
named; their headline results are as follows.

- **Calibration** (`doc/biomedsql_calibration.rst`). Leaving one of 28 QTL datasets out, the engine's support of a gene (the share of the other
  datasets that found it significant, an exact conditional probability) was scored on 825,346 predictions. On the 3,960 with support above 0, its
  expected calibration error is 0.048 [0.035, 0.094] and its Brier score 0.145, against 0.620 and 0.620 for BiomedSQL's deterministic yes/no
  answer, which says "yes" for all of them while 38% replicate. Above 0.25 the support is overconfident by 6 to 12 points.
- **Replication and same evidence** (`replication/RESULTS.md`). On 240 held-out items, an agent wrote the conditional query correctly 240 of 240
  times; the exact share beats the majority vote on the same evidence (Brier −0.083 [−0.117, −0.050]) but loses to Sonnet reading the evidence
  table (+0.083 [+0.053, +0.114]). Given only the engine's own evidence, the engine and Sonnet are indistinguishable (`support_graded` − Sonnet
  +0.0016 [−0.0011, +0.0044], 1,437 items, intervals over loci); the model's lead on the full table is the extra evidence it reads.
- **Ladder** (`replication/RESULTS.md`, `PROTOCOL_LADDER.md`). On questions composed over three held-out datasets, the engine composes exactly
  and never violates the ordering P(all) ≤ P(at least 2) ≤ P(at least 1); Sonnet reading the full table violates it on 5 of 299 items. On the
  harder rungs Sonnet given the engine's evidence is better than the engine (+0.017 [+0.005, +0.026]), because the held-out datasets share GWAS
  and donors and the engine's independence assumption is wrong.
- **Latent dependence** (`PROTOCOL_LATENT.md`). A latent real effect per gene and disease, still a probabilistic Datalog program, improves the
  dependence-sensitive rungs (−0.025 [−0.044, −0.013]) and brings the engine level with Sonnet on the same evidence (+0.005 [−0.003, +0.011]); it
  remains behind Sonnet reading the full table (+0.014 [+0.004, +0.021]), and the lifted solvers covered only part of the harder rungs.
- **HPO rare-disease diagnosis** (`tools/hpo_benchmark/ARTICLE.md`, `RESULTS_HYBRID.md`, `RESULTS_UNION.md`). An exact naive-Bayes posterior
  over 12,867 diseases, one conditional query solved by lifted inference and equal to a numpy reference to 3.4e-13, ranks better than an overlap
  baseline (MRR 0.282 against 0.223, paired +0.059 [+0.035, +0.088]). An agent wrote the posterior query itself for 60 of 60 patients; Sonnet
  answering directly ranks better (MRR 0.430 against 0.217), and giving it the posterior's candidates does not detectably help
  (+0.028 [−0.015, +0.081], 184 patients).

All in all, exact inference makes the engine's numbers coherent, calibrated within the stated bounds and checkable; it does not make them more
accurate than a strong model reading richer evidence when the probabilistic model is misspecified.

### 2.8 A second model, and an SQL arm told to compute in SQL (amendment 12)

Amendments 9 and 8 asked whether the verifiability gap between SQL and Datalog is just a matter of instruction. Amendment 9 (an SQL arm S1E told to put the whole computation, every
probability combination, in the final query) never ran on Qwen3.6-27B; we ran it with the three other arms on a second model, `qwen-3.8-27b` on ILAAS, because it was the available
model that handles tool calls. All four arms (S1, S1E, Q0, QG) ran on it, on the 136 fresh questions (primary) and the 143 original ones, with the same prompts and NeuroLang commit as before; the comparisons are
within the one model.

On the fresh set, accuracy is 0.875 (S1), 0.890 (S1E), 0.941 (Q0) and 0.971 (QG). The rule works as a rule: the self-contained share of the final SQL rises from 0.169 to 0.721
(+0.551 [+0.435, +0.659]), and its accuracy does not change (+0.015 [-0.044, +0.074]); the final queries grow from 2.4 to 10.1 lines, growing 10-fold from the simplest to the structured levels (P4-P7), and each
question takes 1.6 more model calls. The four predictions of amendment 9 hold. The Datalog arms remain more accurate and far more verifiable: QG is above S1E by 0.081 [0.031, 0.130] in accuracy
(0.117 [0.033, 0.200] on P5-P7) and by 0.272 [0.176, 0.371] in verifiable share, with the caveat that the two shares are different checks: a self-contained SQL query is reproducible and
complete but its probability logic is whatever arithmetic the model wrote (16% of S1E's answers still contain typed probabilities), while a declarative Datalog program states the event and leaves the
arithmetic to the engine. The benchmark's guidance (QG - Q0) adds little on this model (+0.029 [-0.022, +0.101]), as its no-guidance arm is already declarative in 96% of the answers. Against Qwen3.6-27B the
Datalog arms differ by at most 0.015 in accuracy. Examples with S1, S1E and QG side by side are in `RESULTS.md`.

### 2.9 A probabilistic SQL as a fifth arm: ProvSQL on qwen-3.8-27b (amendment 14)

H2 asks whether the Datalog arm's advantage is that of a probabilistic query language rather than of Datalog. Arm S3 gives the SQL agent PostgreSQL with ProvSQL 1.14.0 (a probabilistic SQL: `provenance()`,
`probability_evaluate`, `expected`, `a | b` for a conditional), read like the Datalog arm: the answer is the final query, run again. Same model as the other arms (`qwen-3.8-27b`, ILAAS), 136 fresh questions (primary) and
143 original ones, the prompt, harness and classifier of amendment 10, no prediction registered, no error and no rerun.

On the fresh set S3 is correct on 0.941 [0.88, 0.99], as many as Q0 (0.941; difference 0.000 [-0.087, +0.101]) and above plain SQL (S1 0.875; +0.066 [-0.007, +0.138]) and the rule-told SQL (S1E 0.890; +0.051 [-0.029, +0.123]),
and below QG (0.971; -0.029 [-0.090, +0.022]). On the original set it is 0.895, below QG by 0.091 [0.042, 0.150] and equal to S1, S1E and the code interpreter (S4). The errors are in P6 and P7 (conditionals, expected counts):
P1 to P5 are 99 of 100 on the fresh set. With the registered classifier 76% (fresh) and 71% (original) of its final queries are declarative (one probability function, no arithmetic): 0.596 [0.435, 0.725] above S1's
self-contained share and level with S1E's, but 0.20 to 0.23 below the Datalog arms. The classifier counts the alias `AS prob` as a read of the column `prob`; a hand check agrees with it on 17 of 20 answers, the three
disagreements being this alias, and ignoring it raises S3's declarative share to 95% (fresh) and 92% (original), about the Datalog arms' (-0.015 [-0.075, +0.037] against Q0 fresh; reported beside the registered numbers, post hoc).
So the probabilistic-SQL arm closes most of the verifiability gap of the SQL arms, and part of the accuracy gap to the guided Datalog arm; what remains is on the hardest levels. It is also faster per answer than
every other arm (model time 14.3 s against 36 to 56 s; no tool time but 0.2 s). Files: `probquery/RESULTS.md` (Amendment 14), `probquery/results/amend14_analysis.txt`.

### 2.10 The NeuroLang arms on a second frontier model: Sonnet 5.5 (amendment 17)

Amendments 8 and 12 compared the benchmark's guidance (QG) with the repository's own syntax reference alone (Q0) on Qwen models. Amendment 17 runs the same two arms, the same NeuroLang commit (`e3ff28833`), prompts and harness on Sonnet 5.5 through the Anthropic API, on the 136 fresh and the 143 original questions (the runs were sharded over 16 Slurm clients on Margaret; the API's limits, 10,000 requests and 5 million input tokens per minute, were far above the load). **Both arms answer all 558 questions correctly.** The accuracy comparisons are therefore ties at the ceiling (QG - Q0 +0.000 [+0.000, +0.000] on both sets), and Amendment 8's prediction 2 is confirmed only as a tie. The benchmark's guidance adds almost nothing on this model: the declarative share is 0.993 for Q0 and 1.000 for QG on the fresh set (+0.007 [+0.000, +0.022]; prediction 1, which required +0.10, is not shown), and 0.986 and 1.000 on the original set. What the guidance removes is the last workaround: Q0 writes the probability arithmetic of a union (`a + (1 - a) * b` over two `PROB` results) in 1 fresh and 2 original P5d answers (correct, but hybrid), QG in none, and every P7 answer in all four cells uses `EXPECT[COUNT]` (no per-element `PROB` sum; Sonnet's old runs without the construct got 0/18 and 1/18 verifiable on P7). Amendment 9's prediction 4, untestable until now, holds: Sonnet's SQL arm told to compute in SQL (S1E) is below both Datalog arms on P5-P7 (0.983 against 1.000 on the fresh set, through one P7 question; 0.968 on the original set), and on all levels S1E is 0.037 below (fresh, 0 better and 5 worse, p=0.06) and 0.088 below in verifiable share [0.022, 0.167]. Sonnet's ProvSQL arm (S3) is 0.029 below both on accuracy (0 better, 4 worse) and 0.08 below on the declarative share, the share gap being at the simplest level, not at P4-P7 (equal to Q0's on the fresh set). Against qwen-3.8-27b (exploratory), Sonnet is more accurate on Q0 (+0.059 [0.000, 0.154], 8 questions better, none worse) and needs 1.4 to 2.0 fewer model calls per question on every arm. The run cost 34.0 USD at list price for the scored cells (about 5.7 USD billed, estimated), 0.9 of the estimate.

## 3. Limitations

- **The benchmark is ours.** We wrote the questions, the uncertainty model and the gold, and the Datalog guidance was tuned on the same 143
  questions across amendments 5 to 7 (runs B, C and D change the guidance after seeing earlier runs). Each amendment was written before its run.
  Amendment 8 tests the frozen guidance on 136 fresh questions drawn with a new seed, built by the same templates and rules, so questions and
  templates are not independent of the tuning: the held-out test is of instances, not of question shapes. The fresh set has no instance of P4e and P6d.
  An external benchmark is planned (open items).
- **SQL is near the ceiling with Sonnet** (0.958), so the benchmark cannot show an accuracy advantage for that model; the comparison rests on the
  form and verifiability of the answers, and on Qwen.
- **Qwen's P7 drop was partly due to the guidance.** Run B's `EXPECT` sentence gave the syntax and not its scope; P7 fell from 17/18 to 9/18 and
  run C recovered it only to 12/18.
- **Reruns after an infrastructure failure.** In Qwen run B, five questions failed because the vLLM server dropped its connections before the
  model saw them; they were rerun on a fresh server, which the protocol did not foresee. Without the rerun they count as no answer (127/143
  correct, 136 declarative). Amendments 6 and 7 fixed the rule beforehand: one rerun, reported.
- **Unsafe queries show no advantage.** On U1 and U2 NeuroLang's model-counting fallback fails at a few hundred to a few thousand tuples, as
  ProbLog does; the scaling claim holds for safe queries only.
- **ProbLog is faster at small sizes.** Default ProbLog beats NeuroLang up to 934 tuples on S4 and S5, up to 243 to 247 tuples on S1, S2 and S6 and up to 104 on S3, where NeuroLang's fixed planning
  cost of 0.15 to 1.03 s exceeds ProbLog's total time.
- **The scaling data are synthetic.** One family of tuple-independent tables drawn from the real histograms, with probabilities scaled by
  min(1, 10 / rows) so that answers stay inside (0, 1); the real tables enter only as two anchors of about 6,000 tuples.
- **The query choice favours NeuroLang**, as stated in the protocol before the runs: the six safe queries are chosen to be liftable and the data
  keep their hierarchical structure; their lineage grows with n, the regime where grounding suffers; S5 (conditioning) and S6 (sum) are native in
  NeuroLang and need Python post-processing in ProbLog and Scallop. Against this, NeuroLang has the smallest tuning menu, and its `polars`
  backend failed on the pinned commit, leaving two options.
- **The ILAAS model is a second model, not a replicate.** Amendment 12's results use `qwen-3.8-27b` served by ILAAS, which returns different tokens for identical temperature-0 requests, one run per question; the
  original-set Datalog cells are a day-older runs from another amendment; the Datalog dev run was stopped at 21 and 20 of 44 questions.
- **One run per question and model**, two models, one schema; the Sonnet runs went through OpenRouter, which turns on reasoning by default.

## 4. Open items before submission

1. **External benchmark (BLInD / QUITE), still planned.** The probabilistic-question benchmark is ours and the guidance was tuned on it; an
   external one is needed before any claim on accuracy.
2. Add the references marked `[CITE]`: Dalvi & Suciu, ProbLog, Scallop, BiomedSQL, HPO, NeuroLang.
3. ~~Rerun runs B to D on current master, on held-out questions.~~ Done (amendment 8, Table 6b): Qwen3.6-27B, Q0 and QG, fresh and original
   questions, NeuroLang `e3ff28833`. Still open: the same for Sonnet, and the run with #1485 merged (the run used its branch tip).
4. A Sonnet run without reasoning (direct API or the right OpenRouter setting), or a statement of the reasoning setting for every run.
5. Reconcile the GPU of the Qwen runs: amendment 4 says one hopper GPU; the results say the Datalog arm took about 14 h on one A40.
6. NeuroLang's `polars` backend errored at 10^3 on S2, S4, S5, U1 and U2 at `2658dd89d` (`_AggRowProxy` in `polars.py`); it passes the micro
   instances at `f212ec64b` but was not rechecked at 10^3 there. Fix it with a test and rerun those cells.
7. The model-counting fallback runs out of memory on U1 at 647 tuples where ProbLog finishes; its cause (variable order, grounding) is not known.
8. Verify the HPO licence before publishing the HPO results.
