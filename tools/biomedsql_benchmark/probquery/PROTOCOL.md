# Carrying probabilities through queries: Sonnet alone, Sonnet with SQL, Sonnet with probabilistic Datalog (written before any build or run, 2026-11-25)

Earlier tests asked Sonnet one-atom questions over evidence that had already been fetched and joined for it. There, an LLM reading a short table is
as good as the engine. BiomedSQL's own 40 templates have no join, no subquery and 2 aggregations. This benchmark asks the question where the
engine should matter: when carrying probabilities through a query becomes complex, does an agent writing probabilistic Datalog get the right
answer more often than an agent writing SQL?

## Database (identical for both agent arms)
The five BiomedSQL tables, as in the `biomedsql` engine, plus four derived **uncertain tables**. Every row of an uncertain table is an independent
event with probability `prob`. Questions state this, and both agents are told it.

| Uncertain table | Row | `prob` |
|---|---|---|
| `test_evidence(dataset, gene, disease, prob)` | a QTL dataset's SMR test is evidence that the gene mediates the disease | π of the test's −log10 p_SMR_multi (min over probes), the `evidence_strength` bins of `engines.yaml`; rows with π below 0.01 are dropped |
| `dataset_reliable(dataset, prob)` | the QTL dataset is reliable | brain 0.9, blood 0.8, other 0.7 (stated constants) |
| `indication_success(drug, mesh_heading, prob)` | the drug succeeds for the indication | by `max_phase_for_ind`: 4 → 1.0, 3 → 0.58, 2 → 0.29, 1 → 0.13, else 0.05 (stated constants) |
| `snp_causal(snp, gene, disease, prob)` | a GWAS SNP's nearest gene is causal | p_GWAS < 5e-8 → 0.5, < 1e-5 → 0.1 (PD and AD GWAS; others dropped) |

Deterministic joins:
- `drug_target(drug, gene)`, from `drug_indication.approvedSymbol`;
- `drug_approved(drug)`;
- `dataset_organ(dataset, organ)`.

The SQL arm sees every table in DuckDB. The NeuroLang arm sees the deterministic ones as relations and the uncertain ones as probabilistic facts.

## Levels of probabilistic structure (3 templates each, 6 instances per template: 126 questions)

| Level | Structure | Example template |
|---|---|---|
| P1 | one uncertain row | probability that dataset D's test of gene G is evidence for PD |
| P2 | ∃ over independent rows | probability that G is evidence for PD in at least one brain dataset |
| P3 | ∃ through a join | probability that drug X targets at least one gene with evidence for PD |
| P4 | conjunction of subqueries with a shared variable (hierarchical) | probability that some target of X has both evidence for PD and a causal PD SNP |
| P5 | events sharing rows (inclusion-exclusion) | probability that G has evidence for PD in a brain dataset, or in at least two datasets |
| P6 | conditioning and negation | probability that X targets a PD-evidence gene, given that target G has evidence in some blood dataset; or targets PD evidence but no AD evidence |
| P7 | aggregation of probabilities | expected number of approved drugs, among those for indication M, that target a gene with evidence for PD |

- **Templates** are written as natural-language questions that name the uncertainty model in one sentence ("each row of `test_evidence` is an
  independent event with probability `prob`").
- **Instances** (genes, drugs, indications) are drawn with seed 5 among those whose lineage holds 2 to 20 uncertain rows, so that exact
  enumeration is possible. For P7, the expectation is a sum of per-drug probabilities, each with lineage of at most 20 rows.
- **No instance has a #P-hard query:** every template is tractable, hierarchical or a union of hierarchical ones. The NeuroLang arm is solved with
  the lifted solvers only; a refusal is a failure of that question.

## Gold (independent of NeuroLang)
- For every question, a Python reference enumerates all possible worlds of its lineage rows (at most 2^20), evaluates the question as a Python
  predicate on each world, and sums the world weights.
- It shares no code with NeuroLang.
- 10% of questions are also checked by Monte Carlo (10^6 samples, within 3 standard errors).

## Arms (Sonnet 5.5 through OpenRouter; same step cap 25, same `max_tokens`, one run per question)
- **S0, Sonnet alone:** the question and the schema description, no database.
- **S1, Sonnet + SQL:** a ReAct agent with one tool, `run_sql` (DuckDB, read-only, 200 result rows shown), the schema and the uncertainty paragraph;
  no Python and no calculator; the final answer is a number.
- **S2, Sonnet + probabilistic Datalog:** the existing NeuroLang ReAct agent and engine guidance, plus the same schema and the same uncertainty
  paragraph, with the uncertain tables named as probabilistic relations.

No worked examples for either agent arm. Development uses 2 extra instances per template, not scored, only to make the harnesses run.

## Scoring and readings, fixed now
- **Correct:** within 1e-3 absolute of gold (P7: within 1% relative).
- Also reported: absolute error, the share of questions with no answer, steps and cost.
- Intervals are 95% and resample templates (21 clusters), 10,000 draws.

1. **Per level:** the accuracy of S0, S1 and S2.
2. **Primary (H7):** S2 − S1 accuracy on the pooled P4 to P7, against the same difference on the pooled P1 and P2 (difference of differences),
   resampling templates.
   - Above 0: the Datalog arm's advantage grows as the probabilistic structure gets harder. That is the claim this benchmark exists to test.
   - Containing 0: not shown.
3. **Secondary:** S2 − S1 on the pooled P4 to P7 alone, and on all levels.
4. **S0 is a floor.** Without the database it cannot know the rows, so near-zero accuracy is expected and shows that the questions need the data.
5. Every arm and level is reported, whichever way it comes out.

## Amendment, before any scored run (2026-11-25): the cost of each agent's effort
Requested before the build finished; no scored answer exists. For every question and arm, the harness logs:
- input, output and reasoning tokens, and the dollar cost at list price ($2 / $10 per million);
- steps (model calls) and tool calls, and of those, failed tool calls (SQL errors, NeuroLang parse or solver errors);
- wall-clock time, split into model time and tool time (SQL or engine execution);
- the length of the final query the agent relied on (characters and lines; for SQL also the number of `JOIN`, sub-`SELECT` and aggregate
  clauses).

Reported per level and pooled, S2 against S1, with intervals resampling templates:
- mean cost, steps, failed tool calls and time per question;
- **cost per correct answer** (total dollars over number correct), and the ratio S2 / S1;
- the final query's length.

Reading: no threshold is fixed. The effort comparison is descriptive and reported beside H7: whether the Datalog arm is cheaper, dearer, or
equal per question and per correct answer, and how the gap moves with the level.

## Amendment 2, before any scored run (2026-11-25): the build
What the build changed, and why, before any scored answer existed (development answers only: 7 questions per arm, S1 and S2 7/7, S0 0/7):
- **Templates.** 21 templates were written, 3 per level, as listed in `questions.json`. Four example shapes of the level table were first replaced
  because NeuroLang's lifted solvers refused them:
  - P4, evidence in both a brain and a blood dataset;
  - P4, both PD and AD evidence (too few instances rather than refused);
  - P5, "or in at least two datasets" (needs `!=`);
  - P6, PD but not AD evidence (the same table used positively and negated).

  Choosing templates by what the engine can solve would favour S2. **These four shapes are therefore restored as additional scored templates**
  (P4d, P4e, P5d, P6d, `engine_refused: true`), worded as in the protocol. Where S2 cannot produce an answer, it is scored as wrong, as the protocol
  says. Every reading is reported twice: on all templates, and without these four.
- **Other build choices:**
  - Instances whose gold is exactly 0 or 1 are not drawn.
  - Evidence-only templates draw from all six diseases (PD alone gives too few drug instances).
  - P6a conditions on evidence in a reliable dataset; the protocol's example, "given G has blood evidence", makes the answer always 1.
  - P1's lineage is one row, by the level's definition.
- **The S2 engine** is a NeurolangPDL with only the two lifted solvers. It loads the five BiomedSQL tables, the deterministic tables, and the
  uncertain tables as probabilistic facts, and holds no other relation of the `biomedsql` engine (no `qtl_*`, `unit_*`), so S1 and S2 see the same
  data.
  - S2's guidance is the uncertainty paragraph plus the Datalog language notes of the `biomedsql` guidance. The rest of that guidance (BiomedSQL's
    answer conventions and the `qtl_*` relations) is left out.
  - No worked examples for either arm.
- **Time.** Agent time (model plus tool) is reported separately from wall time, because S2's harness adds about 45 s per question that is neither.
- **Runs** happen on the Margaret cluster: DuckDB 2.0.1, one run per question and arm, `--max-usd 40`.

## Amendment 3, before any run with the second model (2026-11-25): a second model, Qwen3.5-122B-A10B
- **Why:** to test whether the comparison between the arms depends on the model.
- **Model:** Qwen3.5-122B-A10B (open weights; 10 B parameters active per token), official GPTQ-Int4 release. It is served with vLLM 0.33 on
  2 hopper GPUs of the Margaret cluster, with native tool calls (`qwen3_coder` parser) and thinking on (`qwen3` reasoning parser), as Sonnet
  reasons through OpenRouter.
- **What stays the same:** context 65,536 tokens; `max_tokens` 8,000; temperature 0; step cap 25. The same 143 scored questions, gold, prompts,
  schema and guidance. All three arms (S0, S1, S2), one run each; results in `results/qwen122/`.
- **Readings:** every reading of the protocol, including H7 and the effort comparison, is repeated for Qwen. Cost is reported as tokens and GPU time
  (no list price applies to a self-hosted model).
- **Comparison between the models:** descriptive only; no threshold is fixed. Is the S2 - S1 difference of the same sign and size?
- **Disclosed:** while setting this up, a few lines of the Sonnet S1 run's log were seen (single answers against gold). No Sonnet reading had been
  computed.

## Amendment 4, before any run with the second model (2026-11-25): Qwen3.6-27B instead of Qwen3.5-122B-A10B
At the user's choice, the second model of amendment 3 is **Qwen3.6-27B** instead: the newest Qwen generation, dense, 27 B parameters, official FP8
release, served with vLLM on 1 hopper GPU. Qwen 3.6 has no larger open-weight model. Everything else in amendment 3 is unchanged (parsers,
thinking on, context, `max_tokens`, temperature, step cap, questions, readings, descriptive comparison between the models). Results go to
`results/qwen36-27b/`. No answer from either Qwen model existed when this was written.

## Amendment 5, before any run it describes (2026-11-26): declarativeness after the engine fixes, and a guidance arm
**Why.** In the Sonnet run, S2 was right on 142 of 143 questions. But 14 questions hit a lifting refusal and ended hybrid or hand-coded (`lifting_gaps.md`).
The fixes for those refusals are now in NeuroLang master (#1414–#1418). The Qwen3.6-27B S2 misses were not refusals but translation errors (a dropped
"given", a wrong quantifier scope) and probabilities combined by hand. These runs measure how the answers are reached, not only whether they are right.

**Classification of a final answer** (`classify_queries.py`, written before the runs; applied to old and new answers alike):
- **declarative**: the final program has exactly one top-level probability construct answering the question (`PROB[...]`, or `EXPECT[...]` / a
  `COUNT` threshold where available), and no arithmetic on probabilities: no arithmetic builtin (`+ - * /`, `log`, `exp`, `AGGREGATE` over a
  probability) applied to a variable bound by a probability construct, and no numeric literal standing for a probability;
- **hybrid**: probability constructs whose values are combined by arithmetic or aggregation;
- **hand-grounded**: otherwise declarative, but quoting a constant (a gene, a dataset) that the question does not mention, i.e. entities
  found by inspecting the data and written into the query (added to the classifier before any run of this amendment);
- **hand-coded**: no probability construct, or probabilities written as constants;
- **no answer**.
The rule is mechanical. 20 answers are also classified by hand, and their agreement with the script is reported.

**Run A, engine only.**
- Sonnet 5.5 S2 on NeuroLang master at the commit recorded with the results (with #1414–#1418), guidance and prompts unchanged, 143 scored
  questions, through OpenRouter as before. Results in `results/sonnet-master/`.
- *Primary:* the share of declarative answers, against the original Sonnet S2 run, paired by question, interval resampling templates; also
  restricted to the 14 questions that hit a refusal.
- *Secondary:* accuracy against the original run.

**Run B, guidance.**
- S2 with the Datalog guidance extended by three rules: "write the whole question as one `PROB[...]` query; use `//` for 'given' or 'conditional on';
  never combine probabilities by arithmetic or hard-code a probability". If `EXPECT` (#1419) and `PROB[COUNT(x) θ k | ...]` (#1424) are merged
  before the run, the guidance also gives their syntax in one line each, and the run records it.
- For both Sonnet 5.5 (OpenRouter) and Qwen3.6-27B (vLLM on Margaret, settings of amendment 4), on master at the recorded commit. Results in
  `results/<model>-guidance/`.
- *Primary:* the declarative share and accuracy, against run A for Sonnet and against the original Qwen S2 run for Qwen, paired by question,
  intervals resampling templates.
- *Specific prediction:* the P6a "given" questions, all 5 scored wrong by Qwen S2, are answered with `//` and correctly.

**Fixed now.**
- No new questions, gold, schema or uncertainty text.
- S0 and S1 are not rerun (they do not use the engine).
- Every run and every reading is reported, whichever way it comes out.

**Run B, recorded before the run (2026-11-27).** `EXPECT` (#1419) is merged (master 07793ce14); `PROB[COUNT(x) θ k | ...]` (#1424) is not, so the
guidance gives the `EXPECT` syntax only (one sentence appended to `RULES_V2` in `datalog_agent.py`). The NeuroLang commit of each run is written
in its log.

## Amendment 6, before the run it describes (2026-11-29): the scope of EXPECT, Qwen on P7
**Why.** In run B, Qwen3.6-27B wrote all 18 P7 questions with `EXPECT` and got 9 right (17 in its original S2 run). Each wrong answer left a
variable the question does not count free in the event, so `EXPECT[1 | ...]` counted combinations. The run B guidance gave the `EXPECT` syntax
but not its scope.

**Run C.**
- `PQ_GUIDANCE=v3`: the run B guidance plus one sentence (`RULES_V3` in `datalog_agent.py`): "EXPECT sums over every variable of its event,
  unlike PROB, which marginalises them: a variable the question does not count goes under exists(...). EXPECT[1 | exists(y; a(x, y))] = n is
  the expected number of x; EXPECT[1 | a(x, y)] = n is the expected number of pairs (x, y)." It uses generic predicates, and paraphrases
  `tutorial_datalog.rst`.
- Qwen3.6-27B, S2, the 18 scored P7 questions only, NeuroLang master 07793ce14, the vLLM settings of amendment 4. Results in
  `results/qwen36-27b-guidance-v3/`.
- *Primary:* P7 accuracy against run B (9/18), paired by question, intervals resampling the 3 P7 templates (wide; reported anyway).
- *Specific prediction:* the 9 wrong P7 answers of run B, all free-variable over-counts, become correct, and the 9 right ones stay right.
- *Also reported:* the declarative share and how many answers use `exists` inside `EXPECT`.
- One run. Infrastructure failures (the server unreachable, the model never called) are rerun once and reported as such. The other levels are not
  rerun, so no claim is made about v3 on P1–P6.

## Amendment 7, before the run it describes (2026-11-29): saying up front how to look at a probabilistic relation
**Why.** A plain query on a probabilistic relation is refused. Since #1414, the error names the `PROB[...]` form to use. In run B the refusal
still occurred in 2 Sonnet questions and 14 Qwen questions, and each cost a step. Before proposing the sentence for the assistant's shared syntax
reference, it is tested here.

**Run D.**
- `PQ_GUIDANCE=v2` (run B's guidance) plus `PQ_INSPECT=1`: one sentence (`RULES_INSPECT` in `datalog_agent.py`), "A probabilistic relation
  cannot be queried as plain data: to see its rows, query them with their probabilities, ans(x, p) :- PROB[a(x)] = p."
- The 15 questions where run B hit that refusal for either model: P2a-1, P2a-4, P4a-4, P4b-0, P4b-3, P4c-1, P4d-5, P4e-0, P4e-1, P5d-0, P5d-1,
  P5d-5, P6c-2, P7a-2, P7a-3. Both models, master 07793ce14 as run B. Results in `results/<model>-inspect/`.
- *Primary:* the number of these refusals, and of questions hitting one, against run B on the same 15 questions.
- *Prediction:* they fall to near 0 for both models.
- *Also reported, paired with run B:* model calls per question, accuracy, the declarative share. The selection is on run B's refusals, so a fall
  partly regresses to the mean. This is a check of the sentence, not an estimate of its effect on the whole benchmark.
- Infrastructure failures are rerun once and reported.

## Amendment 8, before any scored model call (2026-11-30): Qwen3.6-27B on current NeuroLang, a no-guidance control and fresh questions
**Why.** Runs B to D ran on NeuroLang master of 27 November (07793ce14), and the guidance (`PQ_GUIDANCE` v2, v3, `PQ_INSPECT`) was tuned on the same 143
questions across amendments 5 to 7. Since then master has gained #1440 (PROB over an existential), #1441 and #1448 (`PROB[COUNT]`, `EXPECT[COUNT]`), #1456
(`EXPECT` projects `_`), #1449 and #1465 (`REL_RISK`), #1450 (nullary atoms without parentheses), #1451 (the inspection sentence in the assistant's
syntax reference), #1460 to #1466 (`True`/`False`, Keyword and IR nodes) and #1467 (grammar cache). Two things were missing: a control without the
benchmark's guidance, to tell the effect of the engine from the effect of the guidance, and questions that the guidance was not tuned on. Qwen3.6-27B only.

**NeuroLang commit.** `e3ff28833`, the tip of the branch `keywords/7-guidance-equivalences` of NeuroLang/NeuroLang, which is #1485 on top of
`7aa992ccf` (#1466). **#1485 was not merged at the time of the runs.** It is one commit behind master `ecb624402`, which adds #1487 (a fix of the REPL
viewer; no effect on the benchmark). The run's built copy is `/scratch/dwasserm/nl_probquery/master_g/` (its uv environment differs from run B's only in
`pandas` 3.1.2 against 3.1.1 and `narwhals` 2.30.0 against 2.29.0, from the lock file).

**What the agent sees.** `language_notes()` in `datalog_agent.py` reads the `biomedsql` engine's `guidance.yaml`, not `prompts.py`. But the agent's
system prompt always holds the assistant's Datalog syntax reference (`prompts.reference("datalog")`, 6,236 characters, 1,918 Qwen tokens): so the
sentence of #1451 on inspecting a probabilistic relation, the scope of `EXPECT` with `exists` and `_`, `EXPECT[COUNT]`, `PROB[COUNT]`, `REL_RISK`, and
#1485's probability-only equivalences ("still write the construct, never this arithmetic over PROB results") reach **every arm**, including Q0. Hence:
- **Q0 is a control without the benchmark's guidance, not a control without guidance.** It carries the repository's own reference, which now says
  much of what QG's sentences say. The QG − Q0 difference measures what the benchmark's sentences add to that reference, and is expected to be smaller
  than the run B effect over the original S2.
- **Q0 against Qwen's original S2** measures the engine (fixes since the original run) together with the syntax reference of `e3ff28833`, not the
  engine alone.

**Arms**, both S2 (the NeuroLang ReAct agent on probabilistic Datalog, lifted solvers only), Qwen3.6-27B, the settings of amendment 4. The text of each
arm is in `results/prompts/` (`<arm>_guidance.txt`, `<arm>_syntax_reference.txt`, `<arm>_system_prompt.txt`, counts in `tokens.txt`, tokenizer of
`Qwen/Qwen3.6-27B-FP8`; 10,888 characters, **3,884 tokens**, against S1's 3,374):
- **Q0:** the base guidance only (`PQ_GUIDANCE` and `PQ_INSPECT` unset): the language notes of the `biomedsql` guidance, the uncertainty paragraph and the
  form of the answer, 1,306 characters, **317 tokens**. The whole system prompt (without the listing of the engine's predicates, the same in both arms)
  is 5,486 tokens.
- **QG:** `PQ_GUIDANCE=v3 PQ_INSPECT=1`: Q0's text plus `RULES_V2`, `RULES_V3` and `RULES_INSPECT` of `datalog_agent.py` (quoted in amendments 5 to 7),
  2,365 characters, **565 tokens**; whole system prompt 5,731 tokens.
- No new wording. `RULES_INSPECT` and `RULES_V3` now say what the syntax reference says (the inspection sentence of #1451; the scope of `EXPECT`):
  they are kept, frozen, in QG.

**Question sets.**
- **Fresh (primary):** `questions_fresh.json`, `gold_fresh.json`. Same builder (`questions.py`), templates and rules (the 25 templates; the candidates of
  each template listed and sorted, visited in the order of one permutation of a numpy `default_rng`; kept when their lineage holds 2 to 20 uncertain
  rows and their answer is not trivial; the first 6 scored, the next 2 dev; the restored templates drawn last). **Seed 20261130**, fixed before any
  model answer (the first value tried; it was not changed). Gold from possible-world enumeration (`gold.py`, 10% checked by Monte Carlo: 0 failures of
  18). With seed 5 and no exclusion the builder reproduces `questions.json` byte for byte, and the data tables have the same checksums as the ones the
  original gold used (the original gold recomputed equals `gold.json`).
- **The one rule changed:** every instance of the original set (scored and dev) is removed from each template's pool before the permutation, so that no
  fresh question repeats an old one. Check: the literal parameter tuples of each template, fresh against original: **0 in common** (and 0 repeated within
  the fresh set). The consequence is that some templates have fewer valid unseen instances: **P4e and P6d have none** (the original build found only 2 and
  3 valid instances), **P4c has 4 scored and no dev**, the others have 6 scored and 2 dev. The fresh set is thus **136 scored questions in 23 templates**
  (P1 18, P2 18, P3 18, P4 22, P5 24, P6 18, P7 18) and **44 dev questions**, not 143. (The task text refers to a literal draw "from pairs with signal"
  of an "amendment 1": that rule belongs to the ladder benchmark (`replication/PROTOCOL_LADDER.md`), not to this one; the builder's coded rules are used.)
- **Original (secondary):** `questions.json` and `gold.json`, the 143 scored questions of runs A to D, comparable with them.
- The harness takes the set from `PQ_SET` (unset: original; `fresh`); each record carries its set; `score.py`, `classify_queries.py`, `check_lifted.py` and
  `amend8.py` read the set's own files, so no id is joined to the other set's questions.

**Classifier.** `classify_queries.py` is updated before the run: `MARG` and `REL_RISK` count as probability constructs (an answer written with
`REL_RISK[...]` would otherwise be called hand-coded); `EXPECT[COUNT]` and `PROB[COUNT]` were already matched by `EXPECT[` and `PROB[`. Run again on the old result
files it gives the same counts as before (Qwen original 90 declarative, Sonnet original 112, Sonnet run A 126, Sonnet run B 142, Qwen run B 136 + 5 of
the rerun). The IR nodes (#1461 to #1466) change nothing the classifier reads: it reads the text of the final program.

**Cells.** Q0 and QG, each on fresh and on original: four scored cells, `results/qwen36-27b-g-{q0,qg}-{fresh,orig}/S2.jsonl`. The 44 fresh dev questions
are run first with both arms (`.../dev/S2.jsonl`), only to see that the harness runs on the current engine; **no guidance changes after the dev run**
(`calls_taxonomy.py` error patterns may be updated to the engine's current messages, before the scored runs, since it only reads logs).

**Readings, fixed now.**
Primary, on the fresh set, paired by question, 95% intervals resampling the templates (10,000 draws, seed 5, as `score.py`):
1. QG − Q0 accuracy (correct = within 1e-3 of gold; P7 within 1%; no answer is wrong);
2. QG − Q0 share of declarative answers (`classify_queries.py`).

Secondary:
- the same two readings on the original set;
- Q0 (original set) against Qwen's original S2 run (`results/qwen36-27b/`), paired by question: accuracy and declarative share;
- QG (original set) against Qwen's run B (`results/qwen36-27b-guidance/` with its rerun), and, for P7, against run C (12/18) and, for the 15 questions of
  amendment 7, against run D;
- model calls per question, QG − Q0; the `calls_taxonomy.py` breakdown of the failed calls; accuracy per level and per template; the readings without
  the restored templates (P4d, P4e, P5d, P6d).

**Predictions, written before any scored call** (with what counts as failing):
1. *QG ≥ Q0 on the declarative share by a clear margin* (fresh set). Confirmed: difference ≥ +0.10 with the interval above 0. Not shown: 0 < difference
   < +0.10, or ≥ +0.10 with the interval touching 0. Failed: difference ≤ 0. Risk stated up front: Q0 already holds the syntax reference of the repository,
   which now carries the same instructions in part; a small margin would be the finding.
2. *QG ≥ Q0 on accuracy* (fresh set). Confirmed: difference ≥ 0. Tie: between −0.02 and 0 (at most 2 questions of 136). Failed: difference ≤ −0.02.
   Whether the interval excludes 0 is reported, and "shown" is claimed only then.
3. *On the original set, Q0 beats Qwen's original S2* (accuracy, 124/143; engine and syntax reference since the original run). Confirmed: at least 3
   more questions right (≥ +0.021). Not shown: 1 or 2 more. Failed: not more.
4. *P7 improves over run B because `_` is now projected* (QG, original set, 18 questions; run B 9/18, run C 12/18). Confirmed: ≥ 12/18. Partly: 10 or
   11. Failed: ≤ 9. The wrong P7 answers are read to see whether an anonymous variable still causes them.

**Fixed now.**
- vLLM settings of amendment 4: `qwen36-27b-vllm` (hopper) or `qwen36-27b-vllm-ampere`, FP8, `--max-num-seqs 32`, the `qwen3_coder` tool parser, the
  `qwen3` reasoning parser, context 65,536. Two servers are submitted (one per variant), the first to answer is used and the other cancelled.
- Step limit 25, `max_tokens` 8,000, temperature 0, the tools and prompts of the agent unchanged; no sampling seed was passed in runs B to D and none is
  now. Answers can still vary slightly between runs through batching on the GPU.
- **Concurrency differs from runs B to D** (one client at a time): up to four clients run in parallel against the one server, one per cell. This is
  disclosed; it changes times, not the questions, prompts or settings.
- One run per question and cell. **Infrastructure failures** (the server unreachable, the model never called) are rerun once, on the same server or a
  fresh one, reported, in a `-rerun` folder whose records replace the failed ones.
- No new questions or gold after this commit. Every reading and prediction is reported, whichever way it comes out.
- Engine bugs found are fixed at the root in a separate PR on NeuroLang master and reported; they are not worked around in the guidance.
- **Build check before the runs** (`check_lifted.py`, a hand-written reference program per template on the engine of `e3ff28833`, never shown to an agent,
  `results/check_lifted_g.txt`): 0 mismatches or refusals on the fresh set (164 questions, scored and dev, P4d and P5d skipped as refused) and on the
  original set.

## Amendment 9, before any scored model call (2026-12-02): Qwen3.6-27B's SQL arm told to put every computation in the final SQL
**Why.** In the SQL arm (S1) the agent often runs queries that only fetch rows and composes the probabilities in its own reasoning, or types numbers
into a final query; the final SQL then cannot be checked against the question. The final Datalog program of S2 is the whole computation. A fair
comparison of verifiability needs an SQL arm that is told to put the whole computation in the final query. Mechanical check on the old runs
(`classify_sql.py`, below): of Qwen's original S1 answers, 52/143 (36%) have a self-contained final SQL, 25 (17%) typed constants, 65 (45%) are not
self-contained, 1 no answer; of Sonnet's original S1 answers, 13 (9%), 6, 124 and 0.

**Arms**, both S1 (SQL over DuckDB, `sql_agent.py`), Qwen3.6-27B, the settings of amendment 4. Prompts in `results/prompts/` (`s1_system_prompt.txt`,
`s1e_system_prompt.txt`, `s1e_rule.txt`; counts in `tokens_s9.txt`, tokenizer of `Qwen/Qwen3.6-27B-FP8`):
- **S1** (control): the SQL arm exactly as before, the prompt unchanged (`PQ_SQL_RULES` unset), 8,657 characters, **3,374 tokens**.
- **S1E:** `PQ_SQL_RULES=explicit` adds one section, `RULES_EXPLICIT` of `sql_agent.py`, frozen here, before the answer-format line (466 characters with its
  heading, **91 tokens**; whole prompt 9,125 characters, **3,466 tokens**):
  > # Final query
  > The final SQL query must compute the answer from the tables by itself, so that it can be checked against the question. Every probability combination
  > (products, complements, inclusion-exclusion, sums of expectations, conditioning ratios) must be written in that query. The answer must not be computed
  > outside SQL or in earlier steps, and no probability or intermediate result may be typed in as a number. Earlier queries are only for exploring the data.
- The tool, the step limit (25), temperature 0, `max_tokens` 8,000 and the answer format are unchanged.

**Server.** Qwen3.6-27B on Margaret's vLLM, as amendments 4 and 8: `margaret-llm serve qwen36-27b-vllm` (hopper) or the `-ampere` variant, FP8,
`--max-num-seqs 32`, the `qwen3_coder` tool parser, the `qwen3` reasoning parser, context 65,536. Two servers are submitted (one per variant), the
first to answer is used and the other cancelled. No sampling seed; answers can vary slightly between runs through batching on the GPU. At most 4
clients run at once against the one server (one per cell); the SQL queries run on the client's node (DuckDB, 4 threads). The NeuroLang engine is not
used; the harness runs from a copy of the probe branch's `probquery` folder and `neurolang_apps` package (`/scratch/dwasserm/nl_probquery/sqlE/`).

**Question sets.** Fresh (primary; `questions_fresh.json`, `gold_fresh.json`; 136 scored, 44 dev) and original (secondary; the 143 scored questions).
**Both arms are rerun on both sets on the current harness and server**; Qwen's old S1 run (`results/qwen36-27b/S1.jsonl`, 86.7%) is not used as the
control (it is months older), only compared with the new S1 as a check. Cells: `results/qwen36-27b-s9-{s1,s1e}-{fresh,original}/S1.jsonl`
(`original`, not `orig`: `*orig` is in `.gitignore`). Order: the 44 fresh dev questions with both arms first (`.../dev/S1.jsonl`), only to see the
harness runs; **the rule is not changed after the dev run**; then the four scored cells.

**The mechanical verifiability check (`classify_sql.py`), fixed now.** The counterpart of `classify_queries.py`. The final SQL is the record's
`final_query`: the last query that ran without error. A query that explored the data after the one that computed the answer therefore counts as the
final one (reported as it comes). Classes:
- *self-contained*: re-executing the final SQL alone on the S1 database returns exactly one row with a numeric cell equal to the submitted answer
  (|difference| <= 1e-3; P7: <= 1% of the cell), and the query holds no numeric literal other than 0, 1 and the numbers of the question text (comments
  and string literals are not read; digits inside identifiers are not literals). A probability column read from a table is fine; a typed probability is not;
- *typed constants*: it returns the answer but holds other numeric literals (precomputed values). Reported also split into queries with a non-integer
  literal (a typed probability) and with integers only (e.g. `ROUND(x, 4)`, `LIMIT 5`, `POWER(x, 3)`); the class is the strict one;
- *not self-contained*: no final query, an error, a result of more than one row, or no cell equal to the answer: the answer was computed outside it;
- *none*: no answer.
Number words in the question ("two") are not read as numbers (a literal 2 then counts as a typed constant). **Hand check** before the runs
(`classify_sql_handcheck.py`, seed 20261202, 20 answers drawn from the pooled old runs: Qwen original S1, Sonnet original S1, Sonnet dev S1; labelled by
reading the question, the final SQL and its result, before the classifier was shown): 20/20 agree (`results/classify_sql_handcheck.txt`); the sample
holds 4 self-contained, 2 typed constants, 14 not self-contained, 0 none, so it checks the "not" and the boundary cases more than the others.

**Readings, fixed now** (as `score.py`, `amend8.py`: correct = within 1e-3 of gold, P7 within 1%; no answer wrong; paired by question; 95% intervals
resampling the templates, 10,000 draws, seed 5; script `amend9.py`).
Primary, fresh set:
1. S1E - S1 share of self-contained answers;
2. S1E - S1 accuracy.
Secondary: the same two on the original set; per level; S1E - S1 for model calls and for final query length (lines, characters); the P4-P7 pooled
versions of 1 and 2; the share of typed constants; **S1E against the Datalog arms of amendment 8 (Q0 and QG) on the same questions**, accuracy (all levels
and P5-P7) and the verifiable share (S1E's self-contained SQL against the Datalog arm's declarative programs). *The two checks are not identical:*
"self-contained" means the SQL, run alone, gives the answer without typed probabilities, but the probability logic is whatever SQL the agent wrote;
"declarative" means one PROB/EXPECT construct gives the answer (the engine does the probability logic) and no arithmetic is applied to its values.
A declarative program is verifiable against the question's wording; a self-contained SQL query is reproducible and complete, and verifiable only by
reading its arithmetic. Also reported: the new S1 against the old S1 run (original set), and the answers whose class is none.

**Predictions, written before running** (with what counts as failing):
1. *S1E raises the self-contained share a lot* (fresh). Confirmed: difference >= +0.30 with the interval above 0. Not shown: 0 < difference < +0.30, or
   >= +0.30 with the interval touching 0. Failed: difference <= 0.
2. *Accuracy falls, or rises less than the self-contained share, on P4-P7* (fresh). Confirmed: S1E - S1 accuracy on P4-P7 is below the S1E - S1
   self-contained share on P4-P7 (point estimates). Failed: it is at least as large. Whether accuracy falls (difference < 0) and whether the interval
   excludes 0 are reported.
3. *S1E's final queries grow with the level* (lines, fresh). Confirmed: mean lines on P4-P7 are at least twice those on P1-P2 and the rank correlation
   of the seven level means with the level is >= 0.7. Failed: ratio < 1.5 or correlation < 0.3. Otherwise not shown.
4. *S1E stays below the Datalog arms in accuracy on P5-P7* (fresh; pooled P5-P7 accuracy, point estimates). Confirmed: below both Q0 and QG. Partly:
   below one. Failed: below neither.

**Fixed now.** The server settings above; step limit 25, temperature 0; one run per question and cell; infrastructure failures (the server
unreachable, the model never called) are rerun once, in a `-rerun` folder whose records replace the failed ones, and reported. No new questions or
gold, no change of the rule or of the check after this commit. Every reading and prediction is reported, whichever way it comes out.

**Pre-run note (2026-12-04, before any scored model call of this amendment).** The clients' environment on Margaret
(`sqlE/venv`) could not import `neurolang_apps.utils.llm.providers`, which `sql_agent.py` imports on its first call:
the engine registry needs `nibabel` and the monorepo packages. Added to the venv: the packages `neurolang`, `nl_core`
and `nl_expr` (a `.pth` file pointing to copies of the same probe-branch code) and `nibabel`, `omegaconf`,
`typing-inspect`, `lark`, `scipy`, `rdflib`. The import was checked on a compute node. No prompt, rule, question or
reading changes; the SQL arm does not use the NeuroLang engine.

## Amendment 10, before any scored model call (2026-12-02): a third agent arm on a probabilistic SQL, ProvSQL (Qwen3.6-27B; Sonnet 5.5 deferred)
**Why (H2).** The Datalog arm (S2) is compared with an SQL arm (S1) whose engine knows nothing of probabilities: the agent composes them itself.
A reviewer will ask whether the Datalog arm's advantage is that of a *probabilistic* query language rather than of Datalog. ProvSQL 1.14.0 is a
probabilistic SQL (a PostgreSQL extension; the build, its versions and the verified function names are in `../scaling/PROTOCOL.md`,
Amendment 3 (a)). Arm **S3**: the SQL arm on a PostgreSQL + ProvSQL database, with the answer read as in the Datalog arm.

**Models.** **Qwen3.6-27B** now, with the settings of amendments 4, 8 and 9 (vLLM, FP8, `--max-num-seqs 32`, the `qwen3_coder` tool parser, the
`qwen3` reasoning parser, context 65,536, `max_tokens` 8,000, temperature 0, no seed). Two servers are submitted (`qwen36-27b-vllm` on hopper,
`-ampere`), the first to answer is used and the other cancelled; they are this amendment's own (the servers of Amendment 9 are not shared, its
runs are not touched). **Sonnet 5.5 is deferred**, at the user's request ("for now just do the tests with QWEN"): it is not run under this
amendment, and when it is, it will be under its own amendment with the same harness and prompt.

**Harness (`provsql_agent.py`, a copy of `sql_agent.py`).**
- **Database:** the twelve tables of S1, loaded once from the same parquet files into a PostgreSQL 18.7 + ProvSQL 1.14.0 cluster (a template
  directory copied to the client node's local disk by each job, where the job starts its own server; `../scaling/provsql_server.py`). The five
  BiomedSQL tables as S1's DuckDB views show them (missing text `''`, booleans the text `'True'`/`'False'`, missing numbers NULL); column types
  from the parquet schema; column names in lower case (PostgreSQL folds unquoted names; the schema text is S1's, unchanged). The four uncertain
  tables carry provenance (`add_provenance`) and each row's token has the probability of its column `prob` (`set_prob(provenance(), prob)`); the
  column `prob` stays, as in S1. The deterministic tables have no provenance. `ANALYZE`, no index. `provsql.rv_mc_samples = 0`: an expectation is
  exact or an error, never sampled.
- **One tool, `run_sql`:** one statement, which must start with `SELECT`, `WITH`, `VALUES` or `TABLE`, run as a role `agent` with
  `default_transaction_read_only = on`, `statement_timeout` = 300 s, no right to execute the ProvSQL functions that change provenance or
  probabilities (`set_prob`, `add_provenance`, `remove_provenance`, `repair_key`, `create_provenance_mapping[_view]`, `set_table_info`,
  `set_ancestors`, `remove_table_info`, `reset_constants_cache`, `prob_cache_reset`: revoked); at most 200 rows shown, as S1. After every
  question the harness checks that `get_prob(provenance())` still equals `prob` on every row of the four uncertain tables
  (`probabilities_unchanged` in each record).
- **The answer is the final query run again by the harness**, exactly as for the Datalog arm (the H1 strict harness): the last query that ran
  without error, re-executed after the agent's last reply; it must return exactly one row, and the last numeric value of that row is the answer
  (ProvSQL appends a `provsql` token column to results over tracked tables: not numeric, never read). Several rows, no row, no number, an error,
  no successful query, or no final reply within 25 steps: no answer. **The reply's text, an `ANSWER:` line included, is ignored.** The agent
  stops at its first reply without a tool call.
- Step cap 25, temperature 0, 300 s per query, no examples, as S1.

**Prompt** (`system_prompt()`; the text is frozen in `results/prompts/s3_system_prompt.txt` with its token count, tokenizer of
`Qwen/Qwen3.6-27B-FP8`): S1's role sentence adapted to PostgreSQL with ProvSQL; S1's schema text and uncertainty paragraph, unchanged; a short
description of ProvSQL's probability functions from the 1.14.0 documentation (`PROVSQL` in `provsql_agent.py`: what `provenance()` is and how
joins, `GROUP BY`/`DISTINCT`/`UNION` and `EXCEPT` combine tokens; `probability_evaluate(provenance())` with one example; the conditional
`probability_evaluate(a | b)` / `cond(a, b)`; `expected(COUNT(*))`, `expected(SUM(x))`; the appended `provsql` column and the `n (*)` display of
aggregates over tracked tables); the guidance (`RULES`), translated from the Datalog arm's run B: one query returns the answer; ProvSQL's
functions for every probability (`|` for "given", `expected` for an expected value); no arithmetic on probabilities or on the column `prob`; no
number or entity copied from an earlier result; if a query fails, rewrite the query, not the arithmetic; and the form of the answer (`ANSWER`).
No worked examples. Nothing in the prompt is changed after the dev run.

**Question sets and cells.** The original 143 scored questions (`questions.json`) and the 136 fresh ones (`questions_fresh.json`; Amendment 8
is complete). Cells `results/qwen36-27b-s10-s3-{fresh,original}/S3.jsonl`; the 44 fresh dev questions first (`.../dev/S3.jsonl`), only to see
that the harness runs. At most 2 clients at once against the one server (one per cell), each with its own database server. Infrastructure
failures (the server unreachable, the model never called, the database server down) are rerun once in a `-rerun` folder whose records replace
the failed ones, and reported.

**Classifier of S3 answers (`classify_provsql.py`, fixed now).** Classes as for the Datalog arm (Amendment 5):
- *declarative*: exactly one call of a ProvSQL probability function (`probability_evaluate`, `expected`) in the final query, its value the
  answer column with no arithmetic on it (only `ROUND`, a cast, `COALESCE`, `ABS` or an alias around it; or a subquery's column, the outermost
  `SELECT` list then holding no arithmetic and no aggregate; parsed with sqlglot 30.36.0, PostgreSQL dialect), the column `prob` not read, and no
  non-integer numeric literal absent from the question;
- *hybrid*: several probability-function calls, or `prob` read, or arithmetic or an aggregate on the call's value;
- *hand-grounded*: otherwise declarative, but quoting a constant the question does not mention;
- *hand-coded*: no probability-function call, or a typed non-integer literal (a typed probability);
- *none*: no answer.
Tested before the run on hand-written queries (declarative, ROUND-wrapped, conditional `|`, ratio, `1 - p`, sum over a subquery, `prob`
arithmetic, grounded, typed). 20 scored answers (seed 20261202) are also classified by hand after the run, before the script's output is read
for them, and the agreement is reported.

**Measures M1–M6 and the computed / plugged-in / hidden shares.** The scripts the request cites (`papers/icml_units_of_evidence/scripts/
complexity/run.py`, `hidden.py`) exist in no branch or checkout found, and `ARTICLE.md` and `SUMMARY.md` do not define these measures. We
define the nearest well-defined ones now, **ours, not the paper's**, on the final query of every SQL answer (S3 here; S1 and S1E for
comparison):
M1 characters; M2 lines; M3 joins (`JOIN` keywords plus extra tables of comma-separated `FROM` lists); M4 sub-SELECTs (SELECTs after the
first); M5 aggregate calls (`arms._AGGREGATES`); M6 arithmetic operators (`+ - * /`, `power`, `exp`, `ln`, `log`) outside strings and comments
(`classify_provsql.measures`). For the Datalog arms M1 and M2 only. The shares are the classes of Amendment 9's `classify_sql.classify` renamed:
**computed** = self-contained, **plugged-in** = typed constants, **hidden** = not self-contained (the submitted answer is not what the final
query returns), plus none. **Under the strict harness the hidden share of S3 is zero by construction** (its answer *is* the final query's
output); it is reported to show that, and S1's shares are reported beside it.

**Readings, fixed now** (`amend10.py`; correct = within 1e-3 of gold, P7 within 1%; no answer wrong; paired by question; 95% intervals resampling
the templates, 10,000 draws, seed 5, as `score.py` / `amend8.py`):
1. Accuracy of S3 by level and overall, both sets.
2. Paired differences: S3 − QG and S3 − Q0 (Amendment 8's Datalog cells on the same questions, both sets); S3 − original S2 and S3 − original
   S1 (Qwen's original runs `results/qwen36-27b/`, original set). All levels, P4–P7 pooled, per level.
3. The declarative share of S3, against the Datalog arms' (`classify_queries.py`) on the same questions, paired.
4. M1–M6 and the computed / plugged-in / hidden shares, S3 against S1 (original run).
5. Time per answer (model seconds + tool seconds, and wall) and cost per correct answer in GPU time: the model seconds of the answers
   (client-side, a share of one GPU), and the server job's GPU hours over the correct answers of the cells it served.
6. **Every question where ProvSQL refused a query** (an error from ProvSQL, as opposed to a syntax or name error; mechanically, an error text
   mentioning ProvSQL, provenance or probability, then checked by reading) **or a query ran out of time**, and whether the final answer was
   affected.
No prediction is registered: the arm is descriptive (H2), and every reading is reported, whichever way it comes out.

**Recorded before any model call (2026-12-02), after an end-to-end test of the loop with a scripted client (no model):** (i) an aggregate
over tracked tables prints as `value (*)`; the answer extraction now reads its value (without this, a `SUM`/`COUNT` answer row would have
been scored as no answer); (ii) the agent's connection is reopened if a backend fails; (iii) the client's environment holds the monorepo's
packages and their dependencies (the LLM client's package imports the engine registry, which imports `nibabel`); (iv) a dev gate,
`s10_devcheck.py`: after the dev run the job fails, and the scored cells (dependent on it) do not start, if a dev record is missing, holds a
harness or model exception, or the probabilities changed, or fewer than half the dev questions have an answer (accuracy is not read). The
prompt and the classifier are unchanged.

**Fixed now.** No new questions or gold; no change of the prompt, the harness or the classifier after this commit; Amendments 8 and 9 are not
modified and their runs are only read. Engine bugs found in NeuroLang (none is used here) would be fixed at the root in a separate pull request.

**Run-time note (2026-12-04, after the runs finished unattended; nothing above is changed).** The dev run and the two scored cells ran as fixed (jobs 1004231, 1004232, 1004233; two clients at once; no rerun, no retry, no `LLMError`, no timeout; probabilities unchanged
after every question). Differences from what the amendment anticipated: (i) 12 fresh, 14 original and 3 dev records hold replies truncated at `max_tokens` 8,000 (the reasoning model still thinking), 19 of the scored ones ending with no query, which the amendment did not foresee and
does not rerun (it reruns infrastructure failures only); (ii) the dated pre-run note about the classifier's `AS prob` defect, which had been promised before any run, **was not added before the runs**, so the alias-aware reading (`amend10_alias.py`) is post hoc and the registered classifier stays the
primary reading; (iii) the hand check's seed is the one stated here (20261202); the population (answered records of both cells, sorted by cell and id) follows `amend14.py`. The results are in `RESULTS.md`, Amendment 10.

## Amendment 11, before any scored model call (2026-12-02): a code-interpreter arm (S4), Sonnet 5.5 and qwen-3.8-27b
**Why.** The paper compares an agent that writes SQL (S1) with one that writes probabilistic Datalog (S2). The natural competitor is a model that
offloads the arithmetic to a program it writes (Program-of-Thoughts, Chen et al., TMLR 2023; PAL, Gao et al., ICML 2023). Without it, the Datalog
advantage can be read as "use any program instead of mental arithmetic", not "use a language with a probabilistic semantics". S4 has the model, data,
uncertainty description, step cap and scoring of S1 and S2, plus a Python interpreter; like S2, its answer is read from a program the harness re-runs,
never from the model's prose. (Amendment 10 is the ProvSQL arm S3, written by another session; the two do not share runs.)

**The arm S4** (`code_agent.py`; the loop, client, step cap `MAX_STEPS = 25`, temperature 0, `max_tokens` 8,000, observation cap 30,000 characters
and record of S1 are `sql_agent.run` itself, given the extra tools: no second loop). `score.py` and the other scripts read its records as S1's.
- **Tools.** `run_sql(query)`, S1's, unchanged. `run_python(code)`: a fresh process, its stdout then stderr, cut at the observation cap.
  `submit(code)`: the final answer: the harness runs `code` again in a fresh process with the same limits and the same `con`; **the answer is the last
  number printed to stdout** (`code_agent.LAST_NUMBER`: `arms._NUMBER`, not preceded by a letter, digit, `_` or `.`, over the whole stdout).
  **As S2's `final_answer`** (which rejects a query that fails and lets the agent correct it), a submission whose program fails (an error, the time
  or memory cap) or prints no number is **rejected**, with its output, and the model may correct it; the first accepted submission ends the run; no
  accepted submission within the 25 steps is no answer. A reply without a tool call gets the nudge "Call run_sql or run_python, or give your final
  answer with submit(code)." The reply prose is never scored; the last `ANSWER: <number>` of any reply is recorded as `answer_prose`.
- **What a program has.** Python 3 (the interpreter of the harness's environment), the standard library, math, numpy, pandas, and `con`: a DuckDB
  connection opened `read_only=True` on a database file holding S1's twelve views (built by `sql_agent.create_views`, shared with S1's `Database`), with
  S1's settings (`sql_agent.lock_statements`: no file but the tables' can be read, external access off, configuration locked).
- **Limits and how each is enforced** (tested by `python code_agent.py`, 18/18 pass, `results/code_sandbox_test.txt`, before any run):
  60 s of wall clock, then the process group is killed; **2 GiB**: macOS enforces neither `RLIMIT_AS` nor `RLIMIT_DATA` (`setrlimit` fails), so a
  watchdog sums the resident memory of the process and its descendants every 50 ms and kills the group above 2 GiB (tested with touched numpy pages
  and with a grandchild; the overshoot is under 0.15 GiB); **no network** and no writes outside the run's own empty directory: `sandbox-exec` with the
  profile `code_agent.PROFILE` (`deny network*`, `deny file-write*` but the run's directory), which also denies reading the gold, the questions, the
  results and the protocol of the benchmark and the shell files that hold keys; a minimal environment (`PATH`, `HOME`, `TMPDIR`, `LANG`; no key of any
  provider reaches a program, tested); the logs of the runs (`/private/tmp/nlca_logs`, which print the gold) and the session files (`~/.claude`,
  `/private/tmp/claude-*`) cannot be read (tested); NeuroLang's packages cannot be imported (an import hook of the prelude).
- **Prompt** (`results/prompts/s4a_system_prompt.txt`, 8,920 characters; tools in `s4_tools.txt`): S1's prompt with these changes. The role
  sentence "You have no other tool: no Python and no calculator; compute with SQL. Explore the tables as you need, then give your final answer in a
  reply without a tool call." becomes "You can run Python with run_python, and you must answer with submit(code): a program whose last printed number is
  the answer. No calculator; compute with code. Explore the tables as you need, then give your final answer with submit(code)." The uncertainty
  paragraph (`UNCERTAINTY`) and the schema (`schema.txt`) are unchanged. S1's last line (end the reply with `ANSWER: <number>`) contradicts the
  answer rule, so it is replaced (a fourth change, needed) by: "Answer with a single number: call submit(code) with a program whose last printed number
  is the answer (a decimal number, no percent sign). The program is run again in a fresh process and the last number it prints is the answer; a
  program that fails or prints no number is rejected and you can correct it." No worked examples, no verification round.
- **Run B** (`PQ_CODE_RULES=guidance`, `s4b_system_prompt.txt`, 9,298 characters): a section `# Rules` before the answer line, mirroring the run-B
  guidance of the Datalog arm (`results/prompts/qg_guidance.txt`):
  > Read every probability from the tables inside the submitted program; never type a probability or a count you saw in an earlier result. The
  > submitted program must answer the question from the data alone, so that it stays right if the data change. Write the event the question asks
  > about, then compute its probability; check whether events share rows before multiplying.
- **Development** used only dev questions (46 original dev questions, before this commit): Sonnet run A and B, all 46 each; qwen-3.8-27b run A 7 and
  run B 15 (stopped there, as the ILAAS server was slow); a few dev questions of Qwen's S1 and S2 (QG) to check the harness on ILAAS. One change was made
  during development: the first version ended the run at the first `submit` whatever its outcome; two Sonnet dev programs failed on a DuckDB
  function name (`prod`) with no chance to correct them, so the rule was aligned with S2's `final_answer` (above); the dev records of the first
  version were deleted and the dev runs redone. The run driver (`amend11_runs.py --rehearse`) was then run on two dev questions per cell (all
answered, no retry, no cut reply; records deleted). Nothing changes after this commit.

**Models.**
- **Sonnet 5.5** through the route of `arms.py` (OpenRouter, Anthropic as host), as S1 and S2; `--max-usd` 40 per run.
- **qwen-3.8-27b** on ILAAS (`https://devllm.ilaas.fr/v1`, OpenAI-compatible; `PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1
  PQ_API_KEY_ENV=ILAAS_API_KEY`), temperature 0, `max_tokens` 8,000. ILAAS does not serve Qwen3.6-27B (the Qwen of amendments 4 to 10);
  `qwen-3.6-35b-instruct` answers HTTP 400 to requests with tools. qwen-3.8-27b returns reasoning tokens (counted in `usage.reasoning`; the reasoning
  text is not sent back on the next turn, as with vLLM before) and, on the dev questions, no reply was cut at `max_tokens` (`usage.truncated`, new)
  and no reasoning text reached the content. ILAAS returns no price: cost is recorded as 0 (tokens are recorded), so `--max-usd` does not stop a Qwen
  run; `list_cost` is at Sonnet's list price and means nothing for Qwen.
- The client retries HTTP 429 and 5xx answers itself (`providers.py`: at most 6 attempts, waiting as the server asks or 2^k s, at most 60 s);
  each retried answer is now logged in `usage.retries` (`arms.py`). A request that times out (600 s) is not retried: the question ends with an
  `LLMError` (no answer).

**Comparators.** Every earlier Qwen run (S1, S2, and the Q0/QG cells of amendment 8) used Qwen3.6-27B, so none is a paired comparator for
qwen-3.8-27b. New runs on qwen-3.8-27b, under the protocol of the runs they repeat:
- **S1** (`sql_agent.py`, the prompt unchanged: `s1_system_prompt.txt` is identical before and after this amendment's refactor of `sql_agent.py`) on
  the 143 original and the 136 fresh questions;
- **S2 Q0** (amendment 8's no-guidance arm: `PQ_GUIDANCE`, `PQ_INSPECT` unset) on the 143 original questions: the comparator of run A;
- **S2 QG** (amendment 8's run-B configuration: `PQ_GUIDANCE=v3 PQ_INSPECT=1`) on the 136 fresh and the 143 original questions: the comparator of run B.
  S2 runs on **NeuroLang `e3ff28833`**, as amendment 8 (this branch's NeuroLang has no `EXPECT`), assembled in `/private/tmp/nl-code-arm-engine`: a
  detached checkout of `e3ff28833`, plus this branch's `biomedsql` engine folder and its `engines.yaml` entry, plus this branch's `probquery` folder as
  of this commit; its own uv environment; lifted solvers only.
For **Sonnet**, the existing runs are the comparators: `results/S1.jsonl` and `results/S2.jsonl` (the original S1 and S2, 143 questions) for run A;
for run B, `results/sonnet-guidance/S2.jsonl` (amendment 5's run B: `PQ_GUIDANCE=v2` on NeuroLang master `07793ce14`), **which is not QG's
configuration** (v3 and the inspection rule, on `e3ff28833`), and `results/S1.jsonl`. No Sonnet S1 or S2 exists on the fresh questions: Sonnet's
run B on the fresh set is reported without a paired comparator.
**The run-A Datalog comparator differs between the models**: Sonnet's is the original S2 (an older engine and syntax reference); Qwen's is Q0 on
`e3ff28833`, whose syntax reference already carries much of the run-B guidance (amendment 8). Prediction 3 and the falsification criterion inherit
this difference. Secondary for Sonnet: `results/sonnet-master/S2.jsonl` (amendment 5's run A, master `07793ce14`, no benchmark guidance).

**Cells** (`results/<tag>/<arm>.jsonl`; tags do not end in `orig`, which `.gitignore` hides):
- Sonnet: `sonnet-s4a-original/S4` (run A), `sonnet-s4b-original/S4`, `sonnet-s4b-fresh/S4` (run B);
- qwen-3.8-27b: `qwen38-27b-ilaas-s4a-original/S4` (run A), `-s4b-original/S4`, `-s4b-fresh/S4` (run B), `-s1-original/S1`, `-s1-fresh/S1`,
  `-q0-original/S2`, `-qg-original/S2` (its second half, run by a second client, in `-qg-original-r/S2`), `-qg-fresh/S2`.
**Order and concurrency** (`amend11_runs.py`): all scored runs in one turn of this Mac's shared heavy-job lock, in four lanes at once, so at most four
clients against ILAAS (before the runs, one request to each provider must succeed; a cell stops after 5 LLM errors in a row, and a stopped
or interrupted lane is relaunched, each cell resuming at its first question without a record: that is the protocol run continuing, not a rerun;
the losses before the stop stay in the protocol count): two lanes of S2 (14 GB of memory each: Q0 original then the first half of QG original; QG fresh then the second half), one lane
of Qwen's S1 and S4 cells, one lane of Sonnet's S4 cells. Concurrency changes times, not prompts or settings.

**Question sets.** Run A: the 143 scored original questions. Run B: the 136 fresh questions of amendment 8 (`questions_fresh.json`,
`gold_fresh.json`; primary for run B, as in amendment 8) and the 143 original. No new questions or gold.

**Measures** (`measures_code.py`, frozen now). The program an answer is read from: S4 the submitted code; S1 the final SQL (`final_query`, the last
query that ran); S2 the final Datalog program. Shares are over the answers given (no answer, no program). *Not* amendment 10's M1-M6: its M5 is a
count of aggregate calls; here M5 is the rule count below.
- **IS** (instance-specific constants): the literals that are neither in the question nor generic: numbers other than 0, 1 and the question's
  numbers (digits and number words one to twenty), not counting the digits of a rounding (second argument of round/ROUND), a LIMIT, an ORDER BY or
  GROUP BY position or a format specification; strings naming values (SQL and Datalog: every quoted string; Python: a string compared, listed, used as a
  dict key or value, or given to isin) that are not in the question (case-insensitive) and are not a table or column name, 'True', 'False' or ''.
  SQL inside Python (a string or f-string holding SELECT ... FROM) is measured as SQL and added. IS_num: numbers only (the variant).
- **M5** (probability rules applied by hand), on the syntax tree (Python `ast`; SQL DuckDB's `json_serialize_sql`; Datalog the text outside the
  brackets of PROB/EXPECT/... by regular expressions): complements 1 - x; products x * y, PRODUCT, prod, `*=`, EXP(SUM(LN)); powers; noisy-or (a
  complement of a product or power, counted besides them); sums (SUM/sum of a non-constant, `+=`) as expectations; inclusion-exclusion a + b - (...*...);
  divisions x / y as conditioning (x, y not numbers).
- **Hand check** (`measures_handcheck.py`, `results/measures_handcheck.txt`): 20 programs per language drawn with seed 2026120211 (SQL: Sonnet and
  Qwen3.6-27B original S1; Datalog: Sonnet original S2, Qwen3.6-27B original S2, Sonnet run B, Qwen Q0 original; Python: the dev S4 programs above),
  labelled by reading (M5 > 0? IS > 0?) without seeing the program's own counts: **60/60 agree on both**. Before labelling, the aggregate shares of
  the measures had been printed for some of the pooled files (a test of the script), not per program. While labelling the SQL sample, the rule was
  refined once (ORDER BY / GROUP BY positions are not constants). The Datalog sample holds one program with M5 > 0 and none with IS > 0, so the check
  says little about those cases there.
- S1's final SQL is often not where S1 computes (Sonnet's original S1: 124 of 143 answers not self-contained, amendment 9), so S1's M5 undercounts
  the rules it applies (in its prose). Reported beside it: `classify_sql`'s classes of S1's answers (computed, typed constants, hidden).
- Python only: Halstead volume and effort (`radon.metrics.h_visit`), McCabe complexity (radon's `ComplexityVisitor`: the module's own plus its
  functions', since `cc_visit` leaves out code outside functions); **not comparable across languages**. Declarative share is not defined for Python;
  reported instead: the share of programs with exactly one query, M5 <= 1 and IS = 0 ("one expression over a query result").
- Hidden: S4's answer is the program's by construction (0% hidden); reported: the share of answers whose `answer_prose` differs from the scored answer.

**Readings, fixed now** (`amend11.py`; correct = within 1e-3 of gold, P7 within 1% relative; no answer is wrong; 95% percentile intervals of 10,000
bootstrap draws of the templates, seed 5, as `score.py`; a paired difference is the mean over the questions of both cells):
- Primary, run A (original set), each model: **S4 - S1** and **S4 - S2**: the paired accuracy difference with its interval, **McNemar's exact
  test** (two-sided binomial on the discordant questions), and **equivalence by TOST with margin +-0.05**, declared now: equivalent when the 90%
  template-bootstrap interval of the paired difference lies inside (-0.05, +0.05). Primary, run B (qwen-3.8-27b, fresh set): **S4 - QG** and
  **S4 - S1**, the same tests. No other test is confirmatory.
- Secondary: run B on the original set (Qwen: S4 - QG, S4 - S1; Sonnet: S4 - amendment 5's run B, with the configuration mismatch above, and S4 - S1);
  Sonnet's run B on the fresh set alone; accuracy per level and overall for every cell; the measures above per cell and their paired differences; cost,
  tokens (input, output, reasoning), model calls, time per question; retries, LLM errors and rejected submissions.
- **H1**, no model call: S1 scored as H1, the answer being the single number of the final query's output (one row, one numeric column; otherwise no
  answer), the final query re-run on S1's database; for Sonnet's original S1 and qwen-3.8-27b's S1 (both sets), reported beside S1 with H1 - S1.

**Predictions, written before any scored call** (run A, original set; with what counts as failing):
1. *S4 accuracy >= S1, for both models* (S1's arithmetic errors come from prose). Confirmed: the paired difference >= 0 for both models (point
   estimates); "shown" only where the interval excludes 0. Failed: < 0 for either model.
2. *S4 programs apply probability rules by hand (M5 > 0) at least as often as S1's final SQL, for both models* (Python has no probabilistic
   semantics). Confirmed: share(M5 > 0, S4) >= share(M5 > 0, S1) for both. Failed otherwise. (Given the undercount of S1 above, this is the easy side.)
3. *S4 programs hold instance-specific constants (IS > 0) more often than S2's, for both models.* Confirmed: share(IS > 0, S4) > share(IS > 0, S2) for
   both. Failed otherwise.

**Falsification criterion**, per model, on run A (S4 against S2) and, secondary, on run B (S4 against QG, and Sonnet's against amendment 5's run B):
if S4 is TOST-equivalent to S2 in accuracy (margin +-0.05) **and** its share of answers with M5 = 0 and IS = 0 is within 10 points of S2's, the paper's
claim that the probabilistic language, not the program, moves the computation out of the model is **not supported**, and the paper must say so.

**Outputs.** `results/<tag>/<arm>.jsonl`; `results/amend11_analysis.txt` and `amend11_numbers.json` (from `amend11.py`); a section "Amendment 11:
code-interpreter arm" in `RESULTS.md`; for the paper, LaTeX fragments written by `paper_s4.py` from the result files (`results/paper_s4/`: the
"+ Python" column of Table 2 per model, accuracy rows and complexity block; the row of the harness table of App. C; a draft paragraph for Sec. 5.1;
H1). The paper's `main.tex` and a `measures.py` with `m5_sql_v2`, `is_count`, `is_alt_extra` exist in no branch of origin or upstream: IS and M5 are
implemented here from their definitions above, for all three languages, so the comparisons use one implementation.

**Fixed now.** S1, S2, the questions, the gold and the uncertainty model are not changed. One run per question and cell. A question lost to an
infrastructure failure (an `LLMError`: the server unreachable, a timeout, retries exhausted) counts as no answer in the protocol count, is listed, and
is rerun once in a `-rerun` folder, reported separately (never merged into the protocol count). The prompt, harness, measures and analysis do not
change after this commit; every reading and prediction is reported, whichever way it comes out.

## Amendment 12, before any scored model call (2026-12-03): amendment 9's SQL arms and amendment 8's Datalog arms on qwen-3.8-27b (ILAAS)
**Why.** Amendment 9 (S1 against S1E on Qwen3.6-27B) never ran a scored call: the GPU queue of Margaret blocked it for more than a day and its jobs
were cancelled (nothing of it was run, so its prompts, rule, check and four predictions stand unchanged and are carried over here). The user chose
ILAAS (`https://devllm.ilaas.fr/v1`) instead. ILAAS does not serve Qwen3.6-27B; the model that handles tool calls is `qwen-3.8-27b` (`qwen-3.6-35b-instruct`
answers HTTP 400 to requests with tools; amendment 11). **All four arms run on `qwen-3.8-27b`, so every comparison below is within that one model.** Its
results are not comparable with amendments 4 to 8 except as a second model (exploratory reading 5). *Numbering:* the request that started this work
called it "amendment 10"; amendments 10 (ProvSQL, S3) and 11 (code interpreter, S4) were written meanwhile by other sessions, so this is amendment 12.

**What already exists, said before the runs.** Amendment 11 ran qwen-3.8-27b on ILAAS yesterday, under the same harness and prompts: S1 on both sets,
Q0 on the original set, QG on both sets (`results/qwen38-27b-ilaas-{s1,q0,qg}-*`; amendment 11's analysis is in `results/amend11_analysis.txt` and
`RESULTS.md`). The author of this amendment has counted their records, times and retries but has **not read their accuracy or any analysis of them**; they
are nevertheless known to exist and may have been read by others, so readings that use only new cells are the blind ones. **Decision, before any run:**
- **S1, S1E (both sets) and Q0, QG on the fresh set are run again, now, under tags `qwen38-27b-ilaas-a12-<arm>-<set>`.** S1 and S1E run at the same
  time on the same server, so the paired S1E - S1 reading has a same-run control; likewise Q0 and QG. Amendment 11's S1 (both sets) and QG fresh cells
  are loaded by `amend12.py` only as **replicates** (a12 - a11 paired by question), in no prediction.
- **Q0 and QG on the original set are not rerun** (about 5 client-hours each at 2 minutes a question, and the original set is secondary): amendment 11's
  cells `qwen38-27b-ilaas-q0-original` and `-qg-original` (`-r`) are used, unchanged. They are not same-run controls for the a12 SQL cells (a day apart);
  every reading that uses them is marked and secondary.
- The harness did not change between amendment 11's protocol commit (263bf2532) and this one: `git diff 263bf2532 HEAD` touches no file of the arms
  (`sql_agent.py`, `datalog_agent.py`, `arms.py`, `run.py`, `classify_*.py`, `score.py`).

**Arms**, all on `qwen-3.8-27b`, ILAAS, `max_tokens` 8,000, temperature 0, step limit 25, no sampling seed (the client sends none; ILAAS does not take
one into account that we know of: two identical requests of the probe below came back with 35 and 68 completion tokens, so runs are not repeatable to the
token), one run per question and cell. The prompts are those of amendments 8 and 9, unchanged (`results/prompts/`):
- **S1:** SQL over DuckDB (`sql_agent.py`), `PQ_SQL_RULES` unset.
- **S1E:** S1 with `PQ_SQL_RULES=explicit`: the section `# Final query` of amendment 9 (`RULES_EXPLICIT`, frozen there, unchanged).
- **Q0:** probabilistic Datalog on the NeuroLang engine (`datalog_agent.py`), `PQ_GUIDANCE` and `PQ_INSPECT` unset: the benchmark's guidance absent.
- **QG:** as Q0 with `PQ_GUIDANCE=v3 PQ_INSPECT=1`, the frozen guidance bundle of amendment 8.
Token counts of the system prompts (no Qwen3.8 tokenizer is available here; `tokens_s12.py`, `results/prompts/tokens_s12.txt`): the **server's own
`usage.prompt_tokens`**, for a request with the prompt as system message and 'ok' as user message minus the same request with the system message 'x',
tool definitions excluded: **S1 3,375, S1E 3,465** (the rule 90), **Q0 5,485, QG 5,730**. (Amendment 9 counted 3,374 and 3,466 with the Qwen3.6-27B-FP8
tokenizer: the two models tokenize alike.) The prompt files are those of amendments 8 and 9, byte for byte (checked after the build, below).

**NeuroLang for the Datalog arms: `e3ff28833`, the code of amendment 8 and 11.** It is the head of the still-open NeuroLang PR #1485 ("The assistant's
syntax reference gives what the probability constructs compute"), so **#1485 is in** (its equivalences are in the syntax reference both arms read); it is
not in master (`905f4a956` at this date). Same build as amendment 11 (`amend11_engine.sh`: a detached checkout of `e3ff28833`, the branch's `biomedsql`
engine and `probquery` folder as of this commit, its own uv environment; lifted solvers only), at `/private/tmp/nl-a12-engine`. The SQL arms do not use
the engine and run from this worktree's own `.venv`.

**Server and concurrency.** ILAAS (OpenAI-compatible), `PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY`;
the key reaches only the clients' environment. Probe before this commit (a short tool-call request, 1, 2, 4, 8 in parallel): all answered, 0.3 to
1.5 s, tool call returned, reasoning tokens in `usage.completion_tokens_details.reasoning_tokens` (30 of 68, or 0 of 35 for a few identical requests),
reasoning text in `message.reasoning_content` (not content; the harness does not send it back), no rate limit, no HTTP error. The harness needs nothing
special (no reasoning-parser setting: the server does it). Amendment 11 ran about 1,100 questions through four clients at once with **no `LLMError`, no
retry of any request** (`usage.retries` empty in every record of its cells) and 6 replies cut at `max_tokens` (S1). **Concurrency is fixed at four
clients**, one turn of the shared heavy-job lock (`/private/tmp/nmethods-heavy.queue`, `heavy.py`) for all four lanes (`amend12_runs.py`): Q0 fresh
(S2), QG fresh (S2), S1 fresh then S1 original, S1E fresh then S1E original. The S2 lanes need about 14 GB each (the machine has 64 GB). A relaunch
resumes each cell at its first question without a record. Cells stop after 5 LLM errors in a row (the harness's rule).

**Question sets.** Fresh (primary; `questions_fresh.json`, `gold_fresh.json`: 136 scored, 44 dev) and original (secondary: 143 scored). **Dev first:**
the 44 fresh dev questions, all four arms (`.../a12-<arm>-fresh/dev/`), only to see that the harness runs on this server; **no prompt, rule, check or
reading changes after the dev run**; then the scored cells. Cells (the folder names do not end in `orig`, which `.gitignore` hides):
`qwen38-27b-ilaas-a12-{s1,s1e,q0,qg}-fresh`, `-a12-{s1,s1e}-original`; reused: `qwen38-27b-ilaas-{q0,qg}-original`.

**Readings and predictions** (`amend12.py`, frozen at this commit; correct = within 1e-3 of gold, P7 within 1% relative, no answer is wrong; paired by
question; 95% percentile intervals of 10,000 draws of the templates, seed 5; SQL classes from `classify_sql.py`, Datalog's from `classify_queries.py`):
1. **Amendment 9's readings and four predictions, carried over unchanged, on this model, fresh set** (S1E - S1 self-contained share; S1E - S1 accuracy;
   the P4-P7 versions; calls and final-query length; the share of typed constants), with their criteria:
   P1 *S1E raises the self-contained share a lot*: confirmed if the difference >= +0.30 with the interval above 0; not shown if 0 < d < +0.30 or the
   interval touches 0; failed if d <= 0. P2 *accuracy falls, or rises less than the self-contained share, on P4-P7*: confirmed if the S1E - S1 accuracy
   difference on P4-P7 is below the self-contained one (point estimates). P3 *S1E's final queries grow with the level* (lines, fresh): confirmed if mean
   lines on P4-P7 >= 2 x those on P1-P2 and the Spearman correlation of the seven level means with the level >= 0.7; failed if the ratio < 1.5 or the
   correlation < 0.3. P4 *S1E stays below the Datalog arms on P5-P7* (fresh, point estimates): confirmed if below both Q0 and QG, partly if below one.
   (Here the Datalog arms are this amendment's fresh Q0 and QG, same model.)
2. **Amendment 8's primary readings, fresh:** QG - Q0 accuracy and QG - Q0 declarative share (no prediction attached, as there).
3. **The cross-arm reading, fresh primary and original secondary:** for all four arms, the **verifiable share** (SQL: self-contained, Datalog:
   declarative) and the **accuracy per level**, and the six pairwise paired differences (S1E - S1, QG - Q0, S1E - QG, S1E - Q0, S1 - QG, S1 - Q0), each
   for accuracy (all levels, P4-P7, P5-P7, each level) and for the verifiable share (all levels, P4-P7), paired by question with intervals resampling
   templates. **The two checks differ.** "Self-contained" means the SQL, run alone, gives the answer without typed probabilities, but the probability
   logic is whatever SQL the agent wrote; "declarative" means one PROB/EXPECT construct gives the answer (the engine does the probability logic) and no
   arithmetic is applied to its values. A declarative program is verifiable against the question's wording; a self-contained query is reproducible and
   complete, and verifiable only by reading its arithmetic. The difference in verifiable share between a SQL and a Datalog arm compares two checks.
   No prediction.
4. **Secondary:** the same on the original set (Datalog arms: amendment 11's, marked), the new S1 against amendment 11's (replicate), the a12 QG fresh
   against amendment 11's QG fresh, per level model calls and final-query lines for every cell, the typed-constants split, the answers whose class is none.
5. **Exploratory, no prediction: this model against Qwen3.6-27B** on the same arms and questions, paired: Q0 and QG (fresh and original) against
   amendment 8's `qwen36-27b-g-{q0,qg}-{fresh,orig}`; S1 (original) against the old run `results/qwen36-27b` (S1E and S1 on the fresh set have no Qwen3.6
   run). Accuracy, declarative or self-contained share, calls.

**Outputs.** `results/qwen38-27b-ilaas-a12-*`; `results/amend12_dev.txt`, `results/amend12_analysis.txt` (from `amend12.py`), the call breakdown
(`calls_taxonomy.py` on the cells, `results/calls_taxonomy_a12.txt`); a section "Amendment 12" in `RESULTS.md`, `ARTICLE.md` and `../SUMMARY.md`.

**Fixed now.** Prompts, rule, harness, classifiers, scoring, step limit (25), temperature (0), `max_tokens` (8,000), the model, the concurrency (4), the
NeuroLang commit. **Reruns:** only a question lost to an infrastructure failure (an `LLMError`: HTTP 5xx, a timeout, rate limits exhausting the
client's retries) is rerun, **once**, in a `-rerun` folder; as in amendments 8 and 9, **the rerun record replaces the failed one in the readings**
(amendment 11 left them out; here a question lost to the server says nothing about the arms), and the list of such questions is reported. Nothing else
is rerun. Every reading and prediction is reported, whichever way it comes out; an engine bug found on the way is fixed at the root in a separate
NeuroLang PR on master with a brute-force test, never worked around in the guidance.

**Pre-run note (2026-12-03, before any scored call of this amendment).** The dev run was cut short: the SQL dev cells ran in full (44 questions each, S1
and S1E), the Datalog dev cells (Q0, QG) were stopped by hand after 21 and 20 of the 44 questions (the first questions of each level order: P1 to P4),
because the Datalog arms take about 5 minutes a question under four concurrent clients and the other session's scored runs were waiting for the shared
lock. All 41 Datalog dev records ran without an error, a reply cut at max_tokens or an LLM error, so the harness is seen to run on this server; the
dev results are in `results/amend12_dev.txt`. Nothing of the arms, prompts, rule, step limit, concurrency, sets or readings changes. The usage notes of
`amend12_runs.py` and `tokens_s12.py` now name the key file `~/.secrets_env` (renamed by the user; the clients' environment still receives the key
only through the shell that launches them).

## Amendment 13, before any scored model call (2026-12-03): the Qwen3.6-27B cells the paper still reports, S0 and S2 on the original engine, repeated on qwen-3.8-27b (ILAAS)
**Why.** The paper replaces every Qwen3.6-27B result with qwen-3.8-27b, the model ILAAS serves (it does not serve Qwen3.6-27B). Amendment 11
(S1 original and fresh; S2 Q0 original; S2 QG original and fresh; S4) and amendment 12 (S1, S1E, Q0 and QG on the fresh set) already ran on it. Two
Qwen3.6-27B results of the paper have no qwen-3.8-27b repeat in either: **the model alone (S0)** and **the Datalog arm on the original engine and
guidance, the "as run" numbers before the engine fixes and `EXPECT` (S2-orig)**. Each is repeated under the protocol of the run it repeats, so that every
Qwen number of the paper comes from one model. *Numbering:* the request called this "amendment 12"; amendment 12 (above) was written meanwhile by another
session and is running, so this is amendment 13. **No scored call has been made when this is committed**; nothing here changes an earlier amendment or any
file of `results/` of an earlier amendment.

**Not rerun, and why.** *Q0 on the fresh set* (the paper's third cell) is amendment 12's `qwen38-27b-ilaas-a12-q0-fresh` (same model, same NeuroLang build
`e3ff28833`, same prompt): reading 3 uses that cell if it exists; this amendment never runs it. *Run C* (amendment 6: `PQ_GUIDANCE=v3`, P7 only) and *run D*
(amendment 7: `PQ_INSPECT=1`) are inside QG (`v3` and inspection), run on qwen-3.8-27b on both sets (amendment 11 original, amendment 12 fresh): the
paper reports QG's P7 accuracy and refusal counts in their place. *Amendment 9* (S1E) is amendment 12's. *Amendment 10* (S3, ProvSQL) is not in the paper's results.

**Cells** (`results/<tag>/<arm>.jsonl`; no tag ends in `orig`, which `.gitignore` hides):
1. **S0 original**, `run.py S0`, the 143 scored original questions, `qwen38-27b-ilaas-s0-original`. The prompt is the original S0's (`sonnet_alone.py` and
   `arms.py`'s schema, uncertainty paragraph and answer line; `results/prompts/s0_system_prompt.txt`, 8,523 characters, written by `prompts_s13.py`).
2. **S2-orig**, `run.py S2`, the 143 scored original questions, `PQ_GUIDANCE` and `PQ_INSPECT` unset, on the NeuroLang of the original Qwen3.6-27B S2
   run (below), `qwen38-27b-ilaas-s2orig-original` (first half of the questions) and `-s2orig-original-r` (second half, a second client).

**The NeuroLang commit of the original S2 run, and how it was pinned.** The Margaret copy the job (988206, `qwen_S2.sbatch`:
`/scratch/dwasserm/nl_probquery/repo`) ran from is a file copy, not a git checkout, and its logs record no commit. It was pinned by content: every file
under `packages/` of the copy (743 files hashed with `git hash-object`, on Margaret) was compared with the same tree of every commit of this repository from
10 to 26 November. The tree **without the `biomedsql` engine folder and its block of `engines.yaml`** is identical to NeuroLang master **`9848159f5`**
("Lifting: constants a deterministic atom excludes (#1402)", 21 November, in `upstream/master`) and unchanged until the probe commit `a04bf6211` (24
November), which adds the `biomedsql` engine and one line to a test list (`test_engine_inheritance.py`, a test file, not in the engine's code path). With
the engine folder and `engines.yaml` the copy equals the tree of the probe commit `7098bd839` (25 November, 15:00) and of the 21 probe-branch commits that
follow it up to 26 November. The `biomedsql` engine files of the copy (`init.py`, `guidance.yaml`, `examples.yaml`, `engines.yaml`) are
**byte-identical** to this branch's. So the pin is exact for the NeuroLang code; this is **before** the lifting fixes #1414 to #1418 and `EXPECT` (#1419),
as the paper's "as run" numbers require. `uv.lock` of the copy differs from the repository's in one file only (not the engine's code). **What differs from
the original run**, said now: (a) the harness files (`arms.py`, `run.py`, `datalog_agent.py`, `score.py`, `sql_agent.py`, `questions.py`, `gold.py`,
`check_lifted.py`) are this branch's, which add the question-set switch, retry logging (`usage.retries`, `usage.truncated`) and the `PQ_GUIDANCE`/`PQ_INSPECT`
text, **which are off by default: `datalog_agent.GUIDANCE` is byte-identical to the original's when both variables are unset** (checked by the diff of
the two files, which shows only those additions; `results/prompts/s2orig_guidance.txt` equals `q0_guidance.txt`); (b) the model, route and server (vLLM
on Margaret then, ILAAS now); (c) `results/prompts/s2orig_syntax_reference.txt` (the assistant's syntax reference of the pinned NeuroLang, 3,260
characters) differs from `q0_syntax_reference.txt` (that of `e3ff28833`): that is the point of the cell, and `s2orig_system_prompt.txt` (13,057 characters, without
the engine's predicate listing) is the prompt the model sees.

**Build.** `amend13_engine.sh` (amendment 11's `amend11_engine.sh` with the commit as `9848159f5`): a detached worktree `/private/tmp/nl-a13-engine`, this
branch's `biomedsql` engine folder and `engines.yaml` block, this `probquery` folder, its own uv environment; lifted solvers only (`engine.py`). **Checked,
no model call:** `check_lifted.py` on that build (all templates, every hand-written query solved by the lifted solvers, as gold): **170 questions ok, 0
mismatches or refusals** (`results/check_lifted_a13.txt`); the engine loads this branch's `biomedsql` folder without a patch. The harness copy in the
worktree is rsynced again from this commit before the first run (`diff -r` of the two `probquery` folders, results and data excluded, must be empty).

**Model and route**, as amendment 11 and 12: `PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY`; temperature 0,
`max_tokens` 8,000, step cap 25, the client's retry rules (HTTP 429 and 5xx retried up to 6 attempts; a timeout of 600 s is an `LLMError`, no answer). No sampling
seed: runs are not repeatable to the token. One run per question and cell. Token counts of the two prompts (server `usage.prompt_tokens`, as
`tokens_s12.py`) are **to be filled at the first run**: `tokens_s13.py` needs the key and makes two tiny requests (no question); the character counts
are above. **Server, concurrency and the key.** `amend13_runs.py scored ENGINE_DIR`: one turn of the shared heavy-job lock (`heavy.py`), three clients (S2-orig
first half, S2-orig second half, S0), so at most four clients against ILAAS **in total with amendment 12's: the runs start only after amendment 12's cells have
finished and its lock turn is released** (the lock enforces the order; the driver also refuses to start while an `amend12_runs.py` process is alive). The
key `ILAAS_API_KEY` is exported by `~/.secrets_env` (the path is the variable `KEYFILE` of the driver); it is loaded **only in the subshell of each client
process** (`. ~/.secrets_env && exec <client>`), never in the driver's environment, never printed or logged (the file's other secrets are not used);
sourcing resets `PATH`, so every binary is called by its full path. Before the runs one request must succeed (`preflight`, in a key subshell). A cell stops
after 5 LLM errors in a row and a relaunch resumes at its first question without a record (the protocol run continuing, not a rerun). **Infrastructure
failures** (an `LLMError`: the model never saw the question) are rerun once, by `amend13_runs.py rerun`, in `-rerun` folders; as in amendment 12, the rerun
record replaces the failed one in the readings, and the list of such questions is reported.

**Readings, fixed now** (`amend13.py`, frozen at this commit; numbers in `results/amend13_numbers.json`, output in `results/amend13_analysis.txt`;
correct = within 1e-3 of gold, P7 within 1% relative, no answer is wrong; intervals resample templates, 10,000 draws, seed 5; McNemar exact; paired by
question; the script was tested end to end on the existing cells, with the Qwen3.6-27B runs standing in for the two empty ones, `--stand-in`):
1. **S0** accuracy, all and per level (Table 2's "alone" column).
2. **S2-orig against Q0** (original set: amendment 11's `qwen38-27b-ilaas-q0-original`): accuracy and declarative share (`classify_queries.py`); **QG
   against S2-orig** (amendment 11's `-qg-original` and `-r`): the same (tab:declarative's "orig." and "B" columns). Per level too.
3. **Q0 fresh against QG fresh**: accuracy and declarative share, from amendment 12's `qwen38-27b-ilaas-a12-q0-fresh` and `-a12-qg-fresh`. `amend13.py`
   reads them if present and says so if not (or if incomplete); it does not run them.
4. **`classify_sql.py` on S1 original** (amendment 11's cell): hidden (not self-contained), plugged in (typed constants), computed (self-contained); and the
   **"by hand" share** of S1 original, S2-orig, Q0 and QG (original): SQL, hidden or M5 > 0 of the final SQL; Datalog, M5 > 0 (`measures_code.py`), over the answers given.
5. **`measures_code.py` shares** (M5 > 0, IS > 0, neither) for S2-orig (S0 has no program; the other cells are in `amend11_numbers.json` and recomputed here).
6. **The P7 sub-count:** among S2-orig's P7 answers, those that are not declarative, and of them the expected counts written as **one `PROB` per element
   and a `sum` aggregation** (a rule `... @ sum(p)` over probabilities, with a `PROB[` and no `EXPECT`; `amend13.per_element`), with their accuracy.
   (The old engine has no `EXPECT`; the class `hand-coded` of `classify_queries.py` is also reported.)

**Predictions, written before any run.** Disclosure: the test of `amend13.py` printed amendment 11's cells (Q0, QG, S1 original) and the existing
Qwen3.6-27B S0 and S2 numbers (already in `RESULTS.md`); no qwen-3.8-27b S0 or S2-orig record exists. Amendment 11's Q0 and QG original are known to be high
(declarative share 0.97 and 0.99 there), which makes prediction 2 a real test of the old engine and not of the guidance.
1. *S0 alone is below 10% accuracy* (Qwen3.6-27B: 3.5%; no database, 126 probabilistic questions needing the data). Failed if the accuracy is above 0.10.
2. *S2-orig is below Q0 in declarative share, as Qwen3.6 was* (point estimate of the paired difference < 0; "shown" if its interval excludes 0). Failed if >= 0.
3. *S2-orig is below Q0 in accuracy, and QG is above S2-orig in accuracy and in declarative share* (point estimates). Failed if S2-orig >= Q0 in accuracy.
4. *The by-hand share of S2-orig is above Q0's* (the old engine pushes the model to combine probabilities itself). Failed if not above.
5. *At least half of S2-orig's P7 answers (9 of 18) are expected counts written as one `PROB` per element* (`EXPECT` does not exist on that engine). Failed if fewer.
**Falsification criterion** for the paper's claim that the engine fixes and `EXPECT`, not the model, moved the answers to the declarative form: if S2-orig's
declarative share on qwen-3.8-27b is within 5 points of Q0's, the claim is **not supported on this model** and the paper says so.

**Outputs.** `results/qwen38-27b-ilaas-s0-original/`, `-s2orig-original/`, `-s2orig-original-r/`; `results/amend13_analysis.txt`, `amend13_numbers.json`;
`results/prompts/{s0,s2orig}_*.txt` (written now), `tokens_s13.txt` (at the first run); a section "Amendment 13" in `RESULTS.md`.

**Fixed now.** The questions, gold, schema, prompts, guidance, step cap (25), temperature (0), `max_tokens` (8,000), the model, the NeuroLang commit
`9848159f5`, the readings and the predictions. Every reading is reported, whichever way it comes out. An engine bug found on the way is fixed at the root in a
separate NeuroLang PR on master with a brute-force test, never worked around.

**Run-time note (2026-12-03, after the scored runs started; no prompt, rule or reading changes).** The scored runs started once Amendment 12's lock
turn was released (its three leftover wait-loops, which matched `pgrep -f amend12_runs.py` forever, were stopped by their session first). The ILAAS
preflight passed. The prompt token counts, left to the first run above, are in `results/prompts/tokens_s13.txt`, counted by the server's
`usage.prompt_tokens` as in Amendment 12: **S0 3,338, S2-orig 4,572** (tool definitions excluded).

## Amendment 14, before any scored model call (2026-12-03): the ProvSQL arm S3 on qwen-3.8-27b (ILAAS), run from Margaret CPU nodes
**Why.** Amendment 10's S3 (SQL on PostgreSQL + ProvSQL) was queued for Qwen3.6-27B on Margaret GPU servers that have not started (jobs 1003962,
1003963; no model call of Amendment 10 has been made). ILAAS serves `qwen-3.8-27b`, on which amendments 11, 12 and 13 ran every other arm. This
amendment runs S3 on that model, so that S3 is compared with S1, S1E, Q0, QG, S4, S0 and S2-orig **within one model**. It was agreed with the
session that owns Amendment 10, which keeps its own queued chain untouched (its jobs are neither used nor modified here). *Numbering:* the request
called this "amendment 14"; amendments 10 to 13 exist.
**The model is ILAAS `qwen-3.8-27b`, not Qwen3.6-27B**, so Amendment 10's readings are carried over **to a new model**: nothing of Amendment 10 was
run, and the numbers here are not comparable with Qwen3.6-27B results except as a second model.

**Predictions: none.** Amendment 10 registers none ("the arm is descriptive (H2), and every reading is reported, whichever way it comes out"), and
none was added to it, to RESULTS or to the article since. None is invented here; the carried-over items are Amendment 10's readings.

**Same harness, prompt and classifier as Amendment 10, byte for byte.** `provsql_agent.py`, `classify_provsql.py`, `s10_devcheck.py`,
`results/prompts/s3_system_prompt.txt` (the frozen prompt of Amendment 10), `sql_agent.py`, `datalog_agent.py`, `arms.py`, `run.py`, `score.py`,
`classify_sql.py`, `classify_queries.py`, the question and gold files and `../scaling/provsql_server.py`: `git diff fcef41c96 HEAD` (the commit of
Amendment 10's last change) is **empty** for all of them, checked when this is committed. The step cap is 25, 300 s per query, temperature 0,
`max_tokens` 8,000 (as for ILAAS in Amendment 11), one run per question, no seed. The answer is the final query run again by the harness (strict
harness), exactly as Amendment 10 defines it. Environment only: `PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1
PQ_API_KEY_ENV=ILAAS_API_KEY`, `SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt`. The prompt's token count for this model is not measured (no
Qwen3.8 tokenizer here); Amendment 10's count (3,884, Qwen3.6-27B-FP8 tokenizer) is indicative, the two tokenize alike (Amendment 12).
**No harness change was needed.**

**Where it runs.** Margaret `normal` partition (CPU nodes; no GPU, no model server). Each client job copies the read-only template
`/scratch/dwasserm/nl_provsql/agentdb` (PostgreSQL 18.7 + ProvSQL 1.14.0, the twelve tables; `PQ_PROVSQL_TEMPLATE`, never written to) to its node's
local disk and starts its own server (`margaret/a14_client.sbatch`, a copy of `s10_client.sbatch` without the GPU-server wait). The code is a
`git archive` of this amendment's commit under `/scratch/dwasserm/nl_provsql/a14/code` (its SHA in `a14/code/SHA`); logs and results are under
`a14/`, copied back to `results/qwen38-27b-ilaas-s3-{fresh,original}`. The ILAAS key reaches only the job's environment (read over ssh stdin and
exported for the `sbatch` call; never on a command line, in a script, a log or a record). **Concurrency:** 2 clients (one per cell) at first;
more only when the coordinator says so (at most 4 across the sessions) or, for 3, when no `amend13_runs.py` runs and S2-orig is at 143/143.

**Question sets and cells.** Dev first: the 44 fresh dev questions, one client, `results/qwen38-27b-ilaas-s3-fresh/dev/S3.jsonl`. **Dev gate**
(`s10_devcheck.py`, Amendment 10's, unchanged): the dev job fails and the scored cells, submitted with `--dependency=afterok`, do not start if a dev
record is missing, holds a harness or model exception, the probabilities changed, or fewer than half of the dev questions have an answer (accuracy
is not read). Then the scored cells: **fresh** (136 questions, `questions_fresh.json`; primary) `results/qwen38-27b-ilaas-s3-fresh/S3.jsonl` and
**original** (143, secondary) `results/qwen38-27b-ilaas-s3-original/S3.jsonl`. No prompt, harness, classifier or reading changes after the dev
run. If the gate fails on **infrastructure** (ILAAS unreachable, a node or database-server failure, an `LLMError`), the dev job is rerun once; if it
fails for any other reason (a harness fault) the run stops and is reported, nothing is changed. **Reruns:** only a question lost to an
infrastructure failure (an `LLMError` or a database server down) is rerun, **once**, in a `-rerun` folder whose record replaces the failed one in the
readings (as Amendments 8, 9, 12); the list is reported. A cell that stops on the harness's rule (5 LLM errors in a row) resumes at its first
question without a record.

**Readings** (`amend14.py`, frozen at this commit; correct = within 1e-3 of gold, P7 within 1% relative, no answer is wrong; paired by question
over the questions both cells have; 95% percentile intervals of 10,000 draws of the templates, seed 5): Amendment 10's six readings, carried over
with the Qwen3.6-27B comparators replaced by same-model cells, and the paired readings against those cells added.
1. Accuracy of S3 by level and overall, both sets (S3 against the same-model cells in one table).
2. Paired accuracy differences S3 − X, for X in the comparators below, all levels, P4–P7, P5–P7 and each level.
3. The verifiable share of S3 (the "declarative" class of `classify_provsql.py`) and its paired difference with the verifiable share of S1, S1E
   (self-contained, `classify_sql.py`), Q0, QG and S2-orig (declarative, `classify_queries.py`), all levels and P4–P7; the checks differ
   (Amendment 12, reading 3). S3's classes, and the computed / plugged-in / hidden shares against S1 and S1E (hidden is zero for S3 by construction).
4. M1–M6 of the final query of S3 against S1 and S1E (and M1, M2 for Q0, QG).
5. Time per answer (model seconds, tool seconds, wall) and the number of model calls. **No GPU cost per correct answer**: ILAAS gives no GPU time.
6. Every question where ProvSQL refused a query or a query ran out of time, and whether the final answer was affected.
7. S3 against amendment 11's S1 (both sets) and QG fresh, as replicates only, in no reading above.
20 scored answers (seed 20261202; drawn over the union of both cells) are classified by hand after the run, before the script's output for them
is read, and the agreement with `classify_provsql.py` is reported (Amendment 10).

**The same-model comparators, named now** (all `qwen-3.8-27b` on ILAAS, `results/<folder>`; `-r` and `-rerun` folders are read with them):
- *Fresh set:* S1 `qwen38-27b-ilaas-a12-s1-fresh`; S1E `...-a12-s1e-fresh`; Q0 `...-a12-q0-fresh`; QG `...-a12-qg-fresh`; S4 run B
  `...-s4b-fresh` (the only fresh S4 cell).
- *Original set:* S1 `...-a12-s1-original`; S1E `...-a12-s1e-original`; Q0 `...-q0-original` and QG `...-qg-original` (+`-r`), amendment 11's (not
  rerun in Amendment 12); S4 run A `...-s4a-original` and run B `...-s4b-original`; S0 `...-s0-original`; S2-orig `...-s2orig-original` (+`-r`),
  amendment 13's, **read as they are when `amend14.py` is run for the analysis**: if amendment 13's S2-orig cell is then still incomplete, the
  paired readings use the questions both cells have and say so with n (it had 127 of 143 when this was written).
- *Replicates only:* amendment 11's `...-s1-fresh`, `...-s1-original`, `...-qg-fresh`.
**Said before the run:** the comparators' cells exist and their accuracies were printed once (by `amend14.py`, to test that it loads them) before any
S3 call; S3 itself has no record. Amendment 13 is still running (S2-orig and S0 may change); the other session's S2-orig and S0 are not touched.

**Outputs.** `results/qwen38-27b-ilaas-s3-{fresh,original}` (and `fresh/dev`), `results/amend14_dev.txt`, `results/amend14_analysis.txt` (from
`amend14.py`), the classifier's output and the hand check; a section "Amendment 14" in `RESULTS.md`, and a subsection in `../ARTICLE.md` and
`../SUMMARY.md`. **Fixed now:** the harness, prompt, classifier, scoring, step cap, temperature, `max_tokens`, model, comparators and readings. Engine
bugs found in NeuroLang (none is used here) or in ProvSQL would be reported, a NeuroLang fix going into a separate pull request.

## Amendment 15, before any scored model call (2026-12-04): Sonnet 5.5 on the SQL (S1, S1E) and ProvSQL (S3) arms, through the Anthropic API
**Why.** The paper's SQL, explicit-SQL and ProvSQL arms exist on qwen-3.8-27b (Amendments 12 to 14); on Sonnet 5.5 only S1 (original set) and the
code arm S4 (Amendment 11) exist. The same arms are run on Sonnet 5.5 so that both models are reported. *Already there, not rerun:* S4
(`sonnet-s4a-original` 143, `sonnet-s4b-original` 143, `sonnet-s4b-fresh` 136), S0, S1, S2 (`results/S{0,1,2}.jsonl`, 143 each, the 27 Nov
engine), S2 run A (`sonnet-master`, 143) and run B (`sonnet-guidance`, 143), all through OpenRouter. *Run here:* S1 (fresh and original; the old S1
stays a replicate, the new one is S1E's same-run control), S1E (fresh, original) and S3 (fresh, original; Amendment 10 deferred Sonnet).

**Model and route.** Sonnet 5.5, `claude-sonnet-5-5`, on the **Anthropic API** (`https://api.anthropic.com/v1/messages`) with the Inria
organisation's key (`ANTHROPIC_API_INRIA_KEY`), instead of OpenRouter (`anthropic/claude-sonnet-5.5`, Anthropic as host). **The harness change**
is one switch in `arms.py`, `PQ_PROVIDER=anthropic`: `openrouter_client()` then subclasses the NeuroLang assistant's `AnthropicChatClient` (the
messages API) instead of its `OpenAIChatClient`; every other line of the request loop, the agents and the records is shared. Unset, the OpenRouter
and the OpenAI-compatible (ILAAS, vLLM) routes are unchanged: a dry run on a mock transport (no network, a fake key; a tool call then an answer)
gives byte-identical requests and records before and after the change on both routes. Environment: `PQ_PROVIDER=anthropic
PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY`. **Differences from the OpenRouter
route, all recorded here:**
- *Temperature is not sent.* Sonnet 5.5 rejects non-default sampling parameters on the messages API, and the assistant's Anthropic client never
  sends them; the OpenRouter cells sent `temperature: 0`, which OpenRouter accepted (no request failed); whether it reached the model is not known. No seed
  either way. `max_tokens` 8,000, as before.
- *Thinking and effort:* no parameter sent, on either route: the model's defaults (adaptive thinking, effort `high`). The OpenRouter records show
  reasoning tokens (52,072 output tokens of reasoning over S1's 143 questions), so thinking ran there too. Here the API does not report reasoning
  tokens apart from the output: `reasoning` is recorded as 0, inside `output`.
- *Thinking blocks go back:* each reply's content blocks (thinking with its signature, text, tool use) are sent back unchanged as the assistant
  turn, the k-th assistant message being the client's k-th reply (one client per question), as the messages API asks for tool use with thinking.
  Through OpenRouter's chat API the client sent back text and tool calls only.
- *Prompt caching, as on OpenRouter:* the OpenRouter route marked the system message and the end of the conversation (`cache_control`
  ephemeral); the Anthropic client marks the system block and the last user block, so the same prefix (tools, system prompt, conversation so far)
  is cached. It changes no output. Checked on the first dev records: their cached input tokens are reported.
- *Cost:* the API reports no price, so a call's `cost` (which `run.py`'s `--max-usd` sums) is its tokens at the list price, `arms.PRICE` (2 USD
  per million input tokens, cache reads and writes included at that price, 10 per million output), as `list_cost`. The cap is therefore
  conservative (the bill with cache prices is lower). Cache writes are recorded (`cache_write`) so that the bill can be estimated (`amend15.bill`:
  0.10 USD per million cache reads, 2.50 per million cache writes).
- *Retries:* the client retries 429 and 5xx answers (6 attempts); Anthropic's 529 (overloaded) is retried as a 429 and logged as 529 in
  `retries`. Rate limits are those of the Inria organisation (unknown before the run; reported). Host recorded as `Anthropic API`.
- The `X-Title: NeuroLang` header is sent as before (ignored by the API).
**Preflight:** one tiny request per route (`amend15_preflight.py`; locally, and from a Margaret compute node) before any dev run; if the key is
rejected the amendment stops. Margaret's compute nodes reach `api.anthropic.com` (unauthenticated request answered 401 from a `normal` node,
with `SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt`). The key is never printed, logged, stored or put on a command line: local clients source
`~/.secrets_env` in a subshell; Margaret jobs get it over ssh stdin, exported for `sbatch --export=ALL`.

**Cells, prompts and harness: unchanged from the amendments they repeat.** S1 and S1E: `sql_agent.py` (S1E with `PQ_SQL_RULES=explicit`,
Amendment 9's rule), DuckDB over the parquet tables, local Mac clients. S3: `provsql_agent.py`, strict harness, 300 s per query, Margaret `normal`
CPU nodes, one PostgreSQL + ProvSQL server per client from the read-only template `/scratch/dwasserm/nl_provsql/agentdb`
(`margaret/a15_client.sbatch`, a copy of `a14_client.sbatch` with the route changed; code a `git archive` of this commit in
`/scratch/dwasserm/nl_provsql/a15/code`). `git diff fcef41c96` (Amendment 10's last change, as Amendment 14 checked) is empty for
`provsql_agent.py`, `classify_provsql.py`, `s10_devcheck.py`, `sql_agent.py`, `run.py`, `score.py`, `classify_sql.py`, `classify_queries.py`,
`heavy.py`, the question and gold files, `results/prompts/{s1,s1e,s3}_system_prompt.txt`, `s1e_rule.txt` and `../scaling/provsql_server.py`; only
`arms.py` differs (the switch above). The prompts generated now equal the frozen files (up to the final newline). Their SHA-256 are in
`results/amend15_numbers.json`. Step cap 25, one run per question. Question sets: fresh (136 scored, primary) and original (143, secondary).
Cells `results/sonnet55-anthropic-{s1,s1e,s3}-{fresh,original}/` (`S1.jsonl` for s1 and s1e, `S3.jsonl` for s3).

**Dev, then scored.** Dev on the 44 fresh dev questions of each arm (S1, S1E locally, S3 on Margaret with Amendment 10's gate `s10_devcheck.py`),
only to see the harness runs on this route; not on the 46 original dev questions (the dev budget below does not cover both, and Amendments 9, 12
and 14 also ran dev on the fresh set only). Nothing is changed after the dev run. **Cost check** (`amend15.py --dev`): if a dev cell's estimated
bill per question is above twice the estimate below (after caching), the scored cells do not start and the coordinator is told. The scored cells
are started by hand after that check (no `afterok` chain).

**Spend, estimated before running** (at list price, from the existing Sonnet S1 and S4 records and qwen-3.8-27b's ratios between arms): per
question S1 0.031 USD original / 0.035 fresh, S1E 0.047 / 0.051, S3 0.037 / 0.036; the scored cells about 33 USD, dev 5 to 11, reruns 4 to 5:
**about 42 to 50 USD without prompt caching, about 16 to 20 with it** (in the OpenRouter runs 94% of the input came from the cache and the bill was
37% of list: 0.0114 USD per question for S1 against 0.0305). **Caps** (`--max-usd`, tokens at list price): S1 10 USD per set, S1E 15, S3 12, dev
10 in all (S1 3.0, S1E 3.5, S3 3.0); worst case about 84 USD. A cell that reaches its cap stops and is reported; a cap is not raised without
reporting first. Actual spend per cell (tokens at list, estimated bill, cached share) is reported.

**Order, concurrency, failures.** At most 4 clients on the API at once: S1 and S1E on this Mac in one turn of the heavy-job lock
(`amend15_runs.py`, two lanes: S1 fresh then original, S1E fresh then original) and the two S3 cells on Margaret. A cell stops after 5 LLM errors in
a row (`run.py`) and resumes at its first question without a record. Infrastructure failures (the model never saw the question: an `LLMError`, a
database server down) are rerun once in a `-rerun` folder whose records replace the failed ones, and listed.

**Readings and predictions: carried over unchanged, on Sonnet** (`amend15.py`, a copy of `amend14.py`'s readings with Sonnet's cells;
`amend14.py` is not changed):
- *Amendment 9* (S1E − S1, paired; fresh primary, original secondary): the self-contained share, accuracy, both on P4–P7, per level, model calls,
  final-query length (lines, characters), the typed constants; the new S1 against the old S1 (original set). Its four predictions with their
  criteria: 1. self-contained share S1E − S1 ≥ +0.30 with the interval above 0 (fresh); 2. on P4–P7 the accuracy difference below the
  self-contained difference; 3. S1E's lines on P4–P7 at least twice those on P1–P2 and rank correlation ≥ 0.7; 4. S1E below Q0 and QG on P5–P7
  (fresh). **Prediction 4 cannot be tested on Sonnet**: there is no Sonnet Q0 or QG on the fresh set. It is reported as not testable; S1E against
  Sonnet's original-set Datalog cells (S2, run A, run B) is printed as a substitute, not as the prediction.
- *Amendment 10* (S3): accuracy by level; the classes of `classify_provsql.py` as registered; M1–M6 and the computed / plugged-in / hidden shares
  (`amend10.py`'s functions), S3 against S1 and S1E; time per answer and model calls; every ProvSQL refusal or timeout and whether the answer was
  affected; 20 S3 answers (seed 20261202) classified by hand before the script's classes for them are read.
- *Amendment 14* (paired comparisons of S3 with the same-model arms): S3 − X accuracy (all levels, P4–P7, P5–P7, each level) and the verifiable
  share (S3 declarative; S1, S1E self-contained; S2, run A, run B declarative; the checks differ), **with the registered classifier primary and
  Amendment 14's alias-aware variant (`AS prob` not read as the column `prob`) post hoc**, beside it. Same-model comparators: *fresh* S1, S1E (this
  amendment), S4 run B; *original* S1, S1E (this amendment), the old S1 (replicate), S0, S2, S2 run A, S2 run B, S4 run A, S4 run B.
  **Missing comparisons:** no Sonnet S0, S2, Q0 or QG cell exists on the fresh set, so S3 − S0/S2/Q0/QG and S1E − Q0/QG are read on the original
  set only. The comparators' accuracies were printed once (`amend15.py --pre`) and written to `results/amend15_numbers.json` before any model call.

**Fixed now.** No new questions, gold, schema, prompts, rules or guidance; the harness, classifiers, scoring, caps and readings above; every reading
reported whichever way it comes out. Engine bugs found in NeuroLang (none is used here) would be fixed at the root in a separate pull request.

## Amendment 16, before any scored model call (2026-12-04): a MeSH hierarchy mixed with the probabilistic tables (S1E, S3, Q0, QG on qwen-3.8-27b, ILAAS)
**Why.** The paper's thesis is that an agent should write its analysis as one probabilistic logic program, so that the engine, not the model, computes
the probability; ProvSQL (S3) and NeuroLang (Q0, QG) are two instances of it. This amendment asks whether the effect survives a **hierarchical
vocabulary**: indications are MeSH headings, and questions ask about a heading "and everything under it". *Numbering:* the request called this
"amendment 15"; amendment 15 (Sonnet 5.5 on S1, S1E, S3 through the Anthropic API) exists, so this is amendment 16. **ILAAS only:** no Sonnet cell is run.
**MeSH is not claimed as a NeuroLang-over-ProvSQL result.** ProvSQL supports `WITH RECURSIVE` over tracked relations and a closure table is a fair
baseline; NLM's MeSH RDF is not OWL (descriptors are individuals with `broaderDescriptor`), so NeuroLang's ontology rewriting does not fire here: its
closure is a recursive deterministic rule over the `rdfs:subClassOf` facts the ontology loader makes (`doc/ontologies.rst`, `individuals=True`).

**What already exists, said before the runs.** No model call of this amendment has been made. Before it, with no model: the data and tables
(`build_mesh.py`), the 56 instances and their gold (`gold_mesh.py`), and four build checks written in this commit, all clean (outputs in `results/`):
`check_mesh_ontology.py` (NeuroLang derives from the Turtle file exactly networkx's closure), `check_lifted_mesh.py E|C` (a hand-written Datalog query per
question on the S2 build, lifted solvers only, equals gold, 0 refusals), `check_provsql_mesh.py` (a hand-written ProvSQL query per question on each
template database equals gold) and `check_gold_mesh.py` (an independent possible-worlds enumeration in plain Python, for the questions of at most 16
lineage rows). The hand-written queries are never shown to an agent. **Findings of the build, recorded because they shaped the design:**
- **MeSH 2024 has a cycle** (Ocular Motility Disorders and Strabismus, each under the other, in trees C10 and C11). The closure must be a DAG, so
  `build_mesh.py` drops, from each cycle, the edge of the deepest tree number (one edge; named in `results/amend16_stop1.txt`).
- **Two templates were reworded before registration** because the lifted solvers refuse them (the protocol allows replacing a refused template): the
  first M2 (some approved drug succeeding under X targets *a* gene with AD evidence in a reliable dataset) chains through `drug_target` and has only 4
  instances with a lineage of at most 20 rows; M2 now **fixes the gene**. The first M4 (conditioned on the drug *failing* for every indication under Y)
  conditions on a negation, which is not liftable; M4 now conditions on the drug **succeeding** under Y.
- A rule head with a repeated variable (`res(l1, l1) :- ...`) silently derived nothing in the engine; the checks write the reflexive case with two
  variables. Reported, not fixed here (an engine matter for a separate pull request).

**Data (`build_mesh.py`).** MeSH 2024 descriptor records (`desc2024.xml`, URL and SHA-256 pinned in the script and asserted, downloaded 2026-12-04).
`drug_indication.mesh_id` (D-numbers) is mapped to descriptors by id, never by heading string; the IDs that are unmapped or outside the Diseases (C) and
F03 trees, and the rows they affect, are in `results/amend16_stop1.txt`. `mesh_parent(child, parent)`: a descriptor's parents are the descriptors of its
tree numbers with the last segment removed (a descriptor with several tree numbers has several parents: the polyhierarchy), restricted to the ancestors
of the headings of `indication_success`. `mesh_ancestor(descendant, ancestor)`: the reflexive transitive closure, computed with networkx independently of
every engine, the graph asserted acyclic. Both are keyed by heading, as `indication_success.mesh_heading` is (1 D-number to 1 heading, asserted). A third
file, `mesh_ontology.ttl`, holds the same edges as `rdfs:subClassOf` between class IRIs, each class with its heading as `rdfs:label`. (The column is
`descendant`, not `desc`, a reserved word.)

**Questions** (`gold_mesh.py`, `questions_mesh.json`, `gold_mesh.json`; `PQ_SET=mesh`). "Under X in MeSH" means X or a heading below it. Four templates, 14
instances each (12 scored, 2 dev; 48 scored, 8 dev), drawn by `questions.py`'s rules (candidates listed and sorted, one permutation of
`default_rng(5)`, a lineage of 2 to 20 uncertain rows, answer strictly between 0 and 1) with one addition, **polyhierarchy**: some indication row the
question reads sits under X by two or more distinct paths of parent edges, so that a hand-written noisy-or over a walk of the parent edges that does not
remove duplicates counts it twice (the instances where the answer is 1 because of phase-4 rows of probability 1.0 are excluded by the non-triviality
rule). M1: the drug D succeeds for at least one indication under X. M2: some approved drug that succeeds for an indication under X targets the gene G,
and G has evidence for AD in a reliable QTL dataset. M3: the expected number of drugs that succeed for at least one indication under X (a unit per drug,
at most 20 rows per drug, 2 rows or more in all). M4: given that D succeeds for at least one indication under Y, the probability that D succeeds for at
least one indication under X (X and Y overlap and neither is above the other). Gold: networkx's closure, then `gold.py`'s exact possible-worlds
computation; 200,000-sample Monte Carlo on every question within 3 standard errors (0 failures); an independent enumeration where the lineage allows.
**Convention, stated to every arm in the question text:** a drug with rows for both "Neoplasms" and "Breast Neoplasms" has two independent success events,
one per row.

**Arms and conditions**, all on `qwen-3.8-27b`, ILAAS, `max_tokens` 8,000, temperature 0, step limit 25, one run per question and cell, no seed (as
amendments 12 to 14): **S1E** (`PQ_SQL_RULES=explicit`), **S3** (ProvSQL, the strict harness of amendment 10), **Q0** and **QG** (`PQ_GUIDANCE=v3
PQ_INSPECT=1`; NeuroLang `e3ff28833`, the build of amendments 11 to 13). Each in two conditions (`PQ_MESH`):
- **E (the edges):** SQL arms get the table `mesh_parent(child, parent)`; Q0 and QG get the ontology file, i.e. the relations `rdfs:subClassOf(c, p)` and
  `rdfs:label(c, heading)`. **A registered asymmetry:** in E the Datalog arms must join a class to its heading through `rdfs:label` before the
  indication tables apply; the SQL arms need no such join. The control C removes it.
- **C (the closure given, the control):** every arm gets `mesh_ancestor(descendant, ancestor)`, a certain table (a relation for Q0 and QG).
Cells: 4 arms x 2 conditions x 48 = **384 scored calls** (and 64 dev calls). **The only change to the prompts is the schema lines** of the new table
(or, for Q0 and QG in E, the one line describing the two ontology relations), frozen in `results/prompts/a16/` (one file per arm and condition, from
`prompts_a16.py`); `schema_mesh_{E,C}.txt` and `schema_datalog_mesh_{E,C}.txt` are the schema files. **Checked, and kept in the repository:** with
`PQ_MESH` unset every prompt is byte-identical to the frozen one of earlier amendments (`check_prompts_default.py`, `results/amend16_default_prompts_check.txt`);
the harness diff against the commit before this one is `arms.py` (the `PQ_MESH` switch, off by default), `engine.py` (the `mesh` argument, off by default),
`datalog_agent.py` (passes it), `provsql_agent.py` (`build_mesh_template`, off by default); `sql_agent.py`, `run.py`, `score.py`, the classifiers and every
question and gold file of earlier amendments are untouched. The description of the parent edges (the table `mesh_parent`, the ontology line) says that a heading can have several parents;
none says how to deduplicate.

**Where it runs.** S1E, Q0, QG on this Mac, three lanes at once under one turn of the shared heavy-job lock (`amend16_runs.py`, the helpers of
amendment 11; E then C in each lane), against the S2 build `/private/tmp/nl-a16-engine` (`e3ff28833`, built by `amend11_engine.sh`). S3 on Margaret CPU
nodes, **one client at a time** (`margaret/a16_client.sbatch`; the C job depends on the E job), so four clients use ILAAS in all. The two ProvSQL
templates are copies of amendment 10's finished template with one more deterministic, untracked table (`margaret/a16_agentdb.sbatch`,
`provsql_agent.build_mesh_template`): `/scratch/dwasserm/nl_provsql/agentdb_mesh_E` and `agentdb_mesh_C`; the original template is not modified. (The
request named one directory `agentdb_mesh`; two are needed because an agent that could see both tables would have the control in condition E.) The code
on Margaret is a `git archive` of this amendment's commit under `/scratch/dwasserm/nl_provsql/a16/code` (SHA in `a16/code/SHA`). The key reaches only the
clients' environment, never a command line, file or log.

**Dev first, then scored.** The 8 dev questions in each of the 8 cells (`.../dev/`), only to see that the harness runs; the gate is `a16_devcheck.py`
(a record missing, a harness or model exception, probabilities changed for S3, or fewer than half answered fails it; accuracy is not read). **No prompt,
rule, classifier or reading changes after the dev run.** Results: `results/qwen38-27b-ilaas-a16-{s1e,s3,q0,qg}-{E,C}` (no tag ends in `orig`).
**Reruns:** only a question lost to an infrastructure failure (an `LLMError`, a database server down) is rerun, **once**, in a `-rerun` folder whose record
replaces the failed one; the list is reported. Nothing else is rerun.

**Hypotheses, registered now** (`amend16.py`, frozen at this commit; correct = within 1e-3 of gold, M3 within 1% relative, no answer is wrong; paired by
question; 10,000 draws, seed 5). **Two interval estimates are printed for every difference**: the *template bootstrap* of earlier amendments (the 4
templates drawn with replacement; with 4 templates it is coarse, and said to be) and a *question bootstrap* (questions drawn with replacement inside each
template); **the verdicts use the question bootstrap**, chosen before any run because 4 templates cannot give an interval. Exact McNemar tests beside both.
Equivalence is TOST at 0.05: the 90% interval of the paired difference lies inside (-0.05, +0.05).
- **HM1: Datalog and ProvSQL tie in E.** The Datalog arm is **QG** (its guidance is what S3's prompt translates; Q0 is the secondary reading). Confirmed if
  the QG - S3 difference is equivalent; **failed** if its point estimate is outside +-0.05 and its 95% interval excludes 0; otherwise not shown.
- **HM2: S1E loses at least 10 points against both S3 and QG in E**, because a heading reached by several paths is counted twice in a hand-written
  noisy-or, while Boolean lineage deduplicates it. Confirmed if both differences are at least +0.10 with 95% interval above 0; partly if only one is;
  failed if either difference has a 95% upper bound below +0.10; otherwise not shown.
- **HM3: every arm ties in C** (all six pairs, equivalent). Failed if any pair's point estimate is outside +-0.05 with the 95% interval excluding 0;
  otherwise not shown. **Power, said before the runs:** with 48 questions per cell an interval half-width under 0.05 needs both arms near ceiling, so
  "not shown" is a likely verdict for HM1 and HM3 and is reported as such, not as a tie.

**Readings, all reported whichever way they come out, including those that can go against the paper:** (1) accuracy per arm, condition and template, with
both intervals; (2) HM1 to HM3 with their verdicts, and the secondary Q0 readings; (3) E against C within each arm, paired (what deriving the closure
costs); (4) **duplicate-derivation errors**: `classify_dup.py` (written and frozen in this commit) takes the answer the question would get if each row
entered the noisy-or once per path from its heading up to X (the "double-counted value") and calls an answer a duplicate-derivation error if it is
wrong, lies within the tolerance of that value, and that value itself differs from gold by more than the tolerance; counts per arm and condition; (5) the
share of final programs with M5 > 0 (probability rules applied by hand, `measures_code.py`), the median Halstead difficulty (a language-neutral token
count, `amend16.py`), wall time, and the time of the final query; (6) records without an answer. **Not claimed whatever comes out:** that a result here
shows NeuroLang over ProvSQL (the questions are within ProvSQL's reach: the check queries exist); that E measures the language alone (E's Datalog arms
carry the label join and the SQL arms do not); that a result on this model holds for another (one model, one run per question).

**Outputs.** `results/amend16_analysis.txt` and `results/amend16_macros.tex` (every number the paper may cite: accuracy per arm and condition with
intervals, HM1 to HM3 and their verdicts, M5 rates, Halstead medians, times, duplicate-derivation counts), `results/amend16_dev.txt`, a section
"Amendment 16" in `RESULTS.md`. **Fixed now:** questions, gold, tables, prompts (schema lines only), harness, classifiers (including `classify_dup.py`),
scoring, caps, model, concurrency, comparators and readings. An engine bug found on the way is fixed at the root in a separate NeuroLang pull request with
a brute-force test, never worked around in a prompt.

## Part B (no model call): the EFO pilot, feasibility only
Decided separately from this amendment (`EFO_PILOT.md`, written after Amendment 16's runs are under way); no amendment 17 is written before its
recommendation is read.

## Amendment 17, before any scored model call (2026-12-04): Sonnet 5.5 on the NeuroLang arms Q0 and QG, through the Anthropic API
**Why.** The paper reports Sonnet 5.5's NeuroLang arm only from older runs: OpenRouter, an older engine, before `EXPECT` (#1419) and before run B's
guidance. Amendment 15 ran Sonnet on S1, S1E and S3 on the fresh and original sets and said that, without a Sonnet Q0 and QG on the fresh set,
Amendment 9's prediction 4 is not testable and that S1E and S3 can be compared with the Datalog arms on the original set only, against old cells. This
amendment runs Sonnet 5.5 on the same engine (`e3ff28833`), harness and prompts as qwen-3.8-27b's Q0 and QG cells (Amendments 12 and 13), so each arm of
the paper is compared within each of two LLMs. *Numbering:* Amendments 10, 11, 13, 15 and 16 belong to the other session (ProvSQL/Qwen); 17 is ours.

**What already exists, said before the runs.** *Not rerun:* Sonnet's S1, S1E, S3 (Amendment 15: `results/sonnet55-anthropic-{s1,s1e,s3}-{fresh,original}`),
S4 (Amendment 11) and Sonnet's older NeuroLang cells, all on OpenRouter and on the original set only, kept as replicates (no prediction):
the original S2 (`results/S2.jsonl`, 25 Nov, before the lifting fixes #1414-#1418, no benchmark guidance; its commit is not recorded for Sonnet, Amendment 13
pinned Qwen's copy of the same period to `9848159f5`), run A (`sonnet-master`, master `b89d83164`, no benchmark guidance), run B (`sonnet-guidance`, master
`07793ce14`, `PQ_GUIDANCE=v2`) and run D (`sonnet-inspect`, master `07793ce14`, v2 + `PQ_INSPECT=1`, the 15 questions of run B's refusals). *Known when this is written:*
the accuracy of every comparator was printed once by `amend17.py --pre` and written to `results/amend17_numbers.json` before any call: Sonnet's old Datalog
cells are at or near the ceiling on the original set (S2 142/143, run A 143/143, run B 143/143; declarative 112, 126, 142), Sonnet's S1E is 131/136 fresh and
135/143 original, S1 131/136 and 138/143, S3 132/136 and 139/143. So the accuracy readings below have little room and many ties: this is said now, not found later.
No Sonnet Q0 or QG record exists on either set, and none of this amendment's cells has been read.

**Cells.** `results/sonnet55-anthropic-a17-{q0,qg}-{fresh,original}/S2.jsonl` (dev in `.../dev/`; no tag ends in `orig`). **Q0** (`PQ_GUIDANCE`, `PQ_INSPECT` unset) and
**QG** (`PQ_GUIDANCE=v3 PQ_INSPECT=1`), each on the **fresh** set (136 scored, primary; 44 dev) and the **original** set (143 scored, secondary), Sonnet 5.5
with Amendment 15's route unchanged: `PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY`;
no temperature sent, thinking at the model's defaults, thinking blocks sent back, prompt caching (system block and last user block), `max_tokens` 8,000, step cap 25, one run
per question, the client's retries (429 and 5xx; 529 logged). The differences from OpenRouter are those listed in Amendment 15, not repeated. Q0 and QG run **at the same time**
(two lanes), fresh then original, so each pair has a same-run control (as Amendment 12). The original set's Q0/QG are therefore also same-run, unlike Amendment 12's.

**One difference of the Datalog loop from S1's, said now.** Amendment 15 checked the thinking-block return on `sql_agent`. The NeuroLang `ReactAgent` asks again once for an empty reply
(`_complete`), which makes two replies for one assistant message; the harness pairs the k-th assistant message with the k-th reply (`arms.py`), so after such a retry the
following assistant turns could carry the wrong blocks and the API could answer 400. `arms.py` is frozen: if it happens, the question is an infrastructure failure (an `LLMError`),
rerun once (below) and listed; if more than 2% of a cell's questions are lost that way, the cell is stopped and reported (a harness change is then needed). The dev run shows whether it occurs.

**NeuroLang build and harness.** `e3ff28833`, the tip of #1485 (the equivalences in the syntax reference), the build of Amendments 8, 11, 12 and 13, in the detached worktree
`/private/tmp/nl-a12-engine` (its own uv environment; lifted solvers only). Checked now, no model call: the worktree is at `e3ff288337232d03d1b52dd86dc3192b3aab186b`; the prompts built
from it with this harness (`check_prompts_default.py`) equal `results/prompts/q0_system_prompt.txt` and `qg_system_prompt.txt` byte for byte (and S1E's and S3's). Before the first run
`amend17_runs.py check` re-verifies that and that the harness files of the build (`arms.py`, `datalog_agent.py`, `run.py`, `engine.py`, `score.py`, `classify_queries.py`, `heavy.py`, the
question, gold and schema files) are identical to this folder's, after the harness is synced into the build (as `amend11_engine.sh` does). **Frozen, checked with `git diff` against this
commit's parent: `arms.py`, `datalog_agent.py`, `run.py`, `sql_agent.py`, `classify_*.py`, `score.py`, `amend8.py`, `amend12.py`, `amend15*`, `results/prompts/`, questions and gold: the diff is empty.**
Only new files are added (`amend17.py`, `amend17_runs.py`, `amend17_preflight.py`, `PROTOCOL17.at`, `results/amend17_numbers.json`). Amendment 16 changed `arms.py`/`datalog_agent.py` after Amendment 15 (the `PQ_MESH` switch); it is inert
when `PQ_MESH` is unset, which the driver guarantees (`unset PQ_MESH`) and `check_prompts_default.py` confirms. The classifier of the Datalog arms is `classify_queries.py` as in Amendment 8.

**Preflight (2026-12-04, 13:12 CET, no question).** `amend17_preflight.py`: one tiny request through the harness client in the Datalog arm's request shape (a system message and the six tool definitions of
the assistant, `prompts.TOOLS`), run locally with the engine's Python, the key from a per-process subshell (`( . ~/.secrets_env; ... )`, binaries by full path; never printed, logged, stored or put on a command line).
Result: the route answered (`claude-sonnet-5-5`, Anthropic API), reply "OK", no tool call, 895 input tokens (891 written to the cache), 4 output tokens, no retry. The key is accepted.

**Cost, estimated before running** (`amend17.py --pre`, written to `results/amend17_numbers.json`, key `estimates`). Method: Sonnet's run A (for Q0) and run B (for QG) on OpenRouter give input and output
tokens and calls per question (original set); every call gets the longer system prompt of Q0 / QG (qwen-3.8-27b server counts, `tokens_s12.txt`, `tokens_s13.txt`: Q0 +913, QG +1,158 tokens against the old prompt;
QG's addition is overstated since run B's guidance is already in its prompt); the fresh set is taken equal to the original (conservative: the qwen cells give 0.98 and 0.86 for Q0 input and output, 0.91 and 0.93 for QG).
List price is `arms.PRICE` (2 and 10 USD per Mtok, cache at the input price, as Amendment 15); the bill uses Amendment 15's prices and the cache shares of its S1E cells (the closest in calls per question): 93.4% read,
6.5% written. A route check: Amendment 15's S1 on this route used 1.01 times the input and 0.95 times the output of the old OpenRouter S1 on the same questions. **Per question: Q0 0.0577 USD at list (0.0130 billed), QG 0.0675 (0.0139).**
Per cell, at list / estimated billed (billed with the write share doubled in brackets): Q0 fresh 7.84 / 1.77 (1.89), Q0 original 8.24 / 1.86 (1.98), QG fresh 9.19 / 1.89 (2.02), QG original 9.66 / 1.98 (2.13); dev (44 each) Q0 2.54 / 0.57, QG 2.97 / 0.61.
**Total scored 34.93 at list, 7.51 billed (8.02); dev 5.51 at list, 1.18 billed.** A lower variant (run A's tokens scaled by qwen-3.8-27b's ratios between arms, Q0 over S2-orig and QG over Q0, `list_usd_low_variant`) gives 17.31 at
list for the scored cells; the estimate used for caps and the dev check is the higher one. The other session's guess (15 to 25 at list, 6 to 9 billed) lies between the two at list and brackets the billed figure. Reference: Sonnet's runs A and B cost 1.46 and 1.47 USD billed on OpenRouter.
**Caps** (`--max-usd`, tokens at list, 1.5 times the cell's estimate): Q0 fresh 12.0, Q0 original 12.5, QG fresh 14.0, QG original 14.5 (53.0 in all); dev Q0 4.0, QG 4.5 (8.5 in all). A cell that reaches its cap stops and is reported; a cap is not raised without reporting.
**Dev stop:** if a dev cell's estimated bill per question (`amend17.py --dev`) or its list cost per question is above twice the estimate above, the scored cells do not start and the coordinator is told.

**Order, concurrency, failures.** At most 4 clients on the API in all; this amendment uses two, on this Mac, in one turn of the shared heavy-job lock (`amend17_runs.py`: the S2 lanes need 14 to 16 GB each). Dev first (44 fresh dev
questions, both arms), the dev check, then `scored`; no prompt, guidance, rule or reading changes after dev. A cell stops after 5 LLM errors in a row and resumes at its first question without a record. Infrastructure failures (an `LLMError`: the model never saw the question)
are rerun once, `amend17_runs.py rerun`, in `-rerun` folders whose records replace the failed ones, and listed. A cell that cannot finish (key rejected, rate limits) is reported.

**Readings and predictions** (`amend17.py`; correct = within 1e-3 of gold, P7 within 1%, no answer is wrong; every interval is the 95% percentile of 10,000 template-bootstrap draws, the generator reseeded with 5 for each interval; exact McNemar on accuracy; paired by question).
1. **Carried over unchanged, registered for Qwen3.6-27B in Amendment 8, now on Sonnet 5.5 (fresh primary; the original set is printed as secondary): prediction 1** QG - Q0 declarative share: confirmed if the difference is >= +0.10 with the interval above 0, not shown if 0 < d < +0.10 or the interval touches 0, failed if d <= 0; **prediction 2** QG - Q0 accuracy: confirmed if d >= 0, tie if -0.02 < d < 0, failed if d <= -0.02, "shown" only if the interval excludes 0. Amendment 8's predictions 3 and 4 concern Qwen's original S2 and run B and are not carried over. **No new prediction is registered.** Disclosed risk: Sonnet's declarative share is already high in the old cells, so prediction 1 may well be "not shown", and prediction 2 may be a tie at the ceiling.
2. **Amendment 9's prediction 4, now testable on Sonnet:** S1E below Q0 and QG on P5-P7, fresh, point estimates (confirmed if below both, partly if below one, failed if below neither; Amendment 12's criteria), with Amendment 15's S1E; printed on the original set too.
3. **Paired comparisons within Sonnet, both sets** (added to Amendment 15's): S1E - Q0, S1E - QG, S1 - Q0, S1 - QG, S3 - Q0, S3 - QG and QG - Q0, each for accuracy (all levels, P4-P7, P5-P7, each level) and the verifiable share (all levels, P4-P7: SQL self-contained, Datalog and ProvSQL declarative; the checks differ). No prediction.
4. **Replicates, original set only, no prediction:** Q0 - original S2, Q0 - run A, QG - run B, QG - run D (15 questions), QG - run A: accuracy, declarative share, model calls, final-program lines. They differ in engine, guidance, route and chance.
5. **Exploratory, no prediction:** Sonnet 5.5 - qwen-3.8-27b on the same arms (Q0, QG, S1, S1E, S3; Amendments 12, 13, 14; original-set Datalog cells are Amendment 11's, a day apart).
6. **Also reported:** per cell and per level accuracy and declarative share, the forms (`classify_queries`), P7 (`EXPECT[COUNT]` use and the per-element sums of `amend13.per_element`), tool failures and calls, truncations, retries, errors, the questions whose answer is none, the spend per cell. Every reading, including those that go against the paper, is reported whichever way it comes out; an engine bug found is fixed at the root in a separate NeuroLang PR.

**Fixed now.** The model, route, build, prompts, guidance, harness, classifiers, scoring, caps, step cap, `max_tokens`, the questions and gold, the readings and the predictions above.

**Note, 2026-12-04, before any dev or scored call: the run moves to Margaret and is sharded.** The user moved Amendment 17's run from this Mac to Margaret (CPU nodes, the `normal` partition) and asked for as much parallelism as the Anthropic API allows. *Unchanged:* the arms (Q0, QG), the prompts (`results/prompts/`), the caps, the readings, the predictions, NeuroLang build `e3ff28833`, the route (`PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY`), `max_tokens`, the step cap, one run per question, and the frozen harness (`arms.py`, `datalog_agent.py`, `run.py`, `sql_agent.py`, the classifiers, `score.py`, `amend8.py`, `amend12.py`, `amend15*`, `results/prompts/`, questions and gold: no edit). *Changed:* (1) **the host**: Margaret instead of the Mac; (2) **the build**: the NeuroLang packages are a `git archive` of `e3ff28833` and the harness a `git archive` of this folder at commit `d8fee1808`, in `/scratch/dwasserm/nl_probquery/a17/` (its own uv environment, `SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+ge3ff28833` since the copy has no `.git`); the checks of `amend17_runs.py check` are redone by the new `amend17_margaret.py check` (the frozen files' sha256 against the manifest made from this folder, the prompts of Q0 and QG built from the Margaret build against `results/prompts/{q0,qg}_system_prompt.txt` byte for byte, the build's commit); `amend17_runs.py` itself is not edited; (3) **the clients are Slurm jobs** (`margaret/a17_client.sbatch`, 4 CPUs, 24 GB each, the key passed through the environment of the submitting shell, never written); (4) **the parallelism**: each cell is split into shards by question id, a deterministic round robin over the sorted ids of the split (`amend17_margaret.py ids`), one Slurm job per shard, each writing its own folder: shard 1 to `results/<tag>`, shards 2 to 4 to `<tag>-r`, `<tag>-r2`, `<tag>-r3`, the continuation names that `amend8.load_cell` already merges (so the analysis is unchanged); every scored id must appear exactly once per cell (`amend17_margaret.py coverage`, checked before the analysis). The cell's cap is split equally over its shards, and the cell's total is checked from the records. Start: 8 clients in all (2 per cell); raised to at most 16 (4 per cell) only if the rate limits read from the API's `anthropic-ratelimit-*` headers (and 429 behaviour) leave more than 1.5 times headroom at that load; the client's own retries on 429, 529 and 5xx are the back-off (a retry is not a rerun). This replaces "at most 4 clients on the API in all" and "two lanes" above; a run-time difference only: no cell's content depends on which shard ran a question (one run per question, temperature unset, each question independent). The order (dev, the dev check, then scored; `afterok` on the dev jobs) and the failure rules (a shard stops after 5 LLM errors in a row; infrastructure failures rerun once in `-rerun` folders, listed) are unchanged. **The heavy-job lock is not used** (nothing of this amendment runs on the Mac). The limits found are recorded in the log and in RESULTS.

## Amendment 18a, before any model call (2026-12-08): calibration of the hard templates H1-H20 on their dev questions (qwen-3.8-27b, ILAAS only)
**Why.** On the 25 templates of amendments 1 to 8 the strong model scores 94 to 100% on every arm, so that set cannot separate the arms any more, for two
reasons: its lineages are small enough to compute by hand, and the guidance and the syntax reference of the NeuroLang arms were written after the failures
seen on those very templates. This amendment builds templates nobody tuned anything to, aimed at what hand computation and partial reading get wrong, and
**selects among them on dev questions only**, by a rule fixed here. The scored amendment that follows (Amendment 18, written after the dev results and
after approval) uses only the kept templates. **ILAAS only: no Anthropic and no OpenRouter call in this amendment;** a Sonnet cell is a later amendment.
**Nothing about the arms changes:** no prompt, guidance, syntax reference, engine code or harness code. If an arm cannot answer a template, that is a result.

**What already exists, said before the runs.** No model call of this amendment has been made. Before it, with no model call (outputs in `results/`):
- **The candidates were written blind** by a subagent (`amend18/author_prompt.md`, `amend18/author_report.md`) that saw only `schema.txt`, `schema_mesh_E.txt`,
  the MeSH description of `build_mesh.py`, an extract of `gold.py` (its database class and event algebra), `hard_algebra.py`, the tables, and five existing
  question texts; it did not read the arm code, `results/`, the documentation or this file. *Said plainly:* the first author stopped without a report after a
  partial draft (its list of opened files is lost); a second author, in the same folder, finished from that draft and its report lists every file it
  opened (all inside the folder, plus the harness's own task-output folder, which held only its own command output). Every candidate uses at least one of
  seven levers (shared lineage, large lineage, recursion through `mesh_parent` only, negation and quantifier alternation, conditionals whose events overlap,
  comparison, paraphrase); each lever has at least three templates (`questions_hard.py`, `LEVER`; the table is `results/amend18_stop1.txt`, written by
  `stop1_hard.py`). *Said plainly:* the author redrew many templates as sets of genes drawn from one QTL dataset, because the drug-target versions had too
  few valid instances; the recursion templates therefore have small lineages.
- **Gold beyond 20 rows**, independent of NeuroLang, pySDD and ProvSQL: `hard_algebra.py` builds the event as a BDD with the pure-Python `dd` package and
  sums it by Shannon expansion (a new event node `at_least(k, ...)` is added for counts and comparisons). Checks in `results/amend18_gold_checks.txt`: on
  every instance of at most 20 rows the BDD, an enumeration of the possible worlds and (where no `at_least` is used) `gold.exact` agree to 1e-9; on every
  instance 10^7 sampled worlds (seed 5) lie within 3 standard errors.
- **Instances** (`draw_hard.py`, `questions_hard.json`, `gold_hard.json`): per template, the candidates are visited in the order of one permutation
  (`default_rng(5)`), an instance is kept when its whole lineage has 2 to 80 uncertain rows, its answer lies in [0.02, 0.98], and it lies more than 0.002 from
  the answers already kept for that template (a constant would otherwise be right for two instances); 12 per template, the first 6 scored and the last 6 dev.
  A candidate whose parameter dict equals one of `questions.json`, `questions_fresh.json` or `questions_mesh.json` is excluded. *A first draw of 9 per
  template (6 scored, 3 dev) was superseded before any model call, after an advisor review of the selection rule (below); it stays in the history
  (commit `66de90492`).* The question text has **no sentence about independence**: the system prompt of every arm states it once.
- **Readings** (`amend18/readings.md`): blind readers saw only the schema and the dev questions and wrote what each asks, in words, which was compared
  with the gold functions: no reading differed from its gold. A reader flagged H9 and H18 (whether reliability is required; the scope of the second count);
  both were reworded for explicitness, and a second reader found them clear; a flag on H11 (scope of "no reliable blood evidence") was reworded and the
  reader's preferred reading is the gold's. A third reader read the 120 dev questions of the final draw: no question has two readings.
- **Capability, reported and not used for selection** (`check_lifted_hard.py`, `check_provsql_hard.py`; outputs `results/amend18_check_lifted.txt`,
  `results/amend18_check_provsql.txt`): a hand-written Datalog query per template on the S2 build (lifted solvers only) and a hand-written ProvSQL query per
  template on the template database of condition E, against gold. No query returned a wrong answer. Some templates are refused by the lifted solvers, some
  statements time out in ProvSQL at 300 s, and the three comparison templates (H16 to H18, "strictly more") have no reference program on either engine; **no
  template is dropped because an engine refuses it, and a refusal is scored as no answer.** A bug in the first run of one ProvSQL query (my own alias) was
  fixed and that template rerun (shown in the file).
- **Advisors.** The selection rule below was reviewed by two independent model advisors (subagents) and adopted in the parts where they agreed. Their
  advice is a design input and carries no authority; it is recorded here because it shaped the rule.

**Arms, all on `qwen-3.8-27b`, ILAAS** (`https://devllm.ilaas.fr/v1`), `max_tokens` 8,000, temperature 0, step limit 25, one run per question, no seed: **S1**
(SQL, the default rules), **S1E** (`PQ_SQL_RULES=explicit`), **S3** (ProvSQL, the strict harness of amendment 10), **Q0** (NeuroLang, no guidance), **QG**
(`PQ_GUIDANCE=v3 PQ_INSPECT=1`); the NeuroLang build of amendments 11 to 16 (`e3ff28833`, `/private/tmp/nl-a16-engine`). **All five get the MeSH parent edges
(`PQ_MESH=E`, `PQ_SET=hard`)**: the SQL arms the table `mesh_parent(child, parent)`, Q0 and QG the ontology file (the registered asymmetry of amendment 16 stays: the
Datalog arms join through `rdfs:label`). **Frozen, and checked by `git diff`:** no harness, prompt or engine file differs from Amendment 16's commit `c8631dd66`
(`results/amend18a_frozen_check.txt`); the system prompts are written by `prompts_a18.py` to `results/prompts/a18/` and those of S1E, S3, Q0 and QG are
byte-identical to condition E of amendment 16 (the new tables of the hard set are the same `mesh_parent` lines). Only new files are added (questions, gold,
`amend18_runs.py`, `margaret/a18_*.sbatch`, `select_hard.py`).

**Dev runs.** The 6 dev questions of each of the 20 templates (120) on each of the 5 arms: 600 calls. S1, S1E, Q0, QG on this Mac under one turn of the
shared heavy-job lock (`amend18_runs.py dev`, three lanes), S3 on a Margaret CPU node (`margaret/a18_client.sbatch`, ARM=S3, DEV=1) on a new ProvSQL
template directory `/scratch/dwasserm/nl_provsql/agentdb_a18` (never an existing one; `margaret/a18_agentdb.sbatch`); four clients on ILAAS at once. The code
on Margaret is a `git archive` of the commit of this amendment (SHA in `a18/code/SHA`). The key reaches only the clients' environment. Results:
`results/qwen38-27b-ilaas-a18-{s1,s1e,s3,q0,qg}/dev/`. The dev gate is `a16_devcheck.py` (records missing, a harness or model exception, probabilities changed
for S3, or fewer than half answered fails it; accuracy is not looked at by it). **Reruns:** only a question lost to an infrastructure failure (network, server
timeout, HTTP 5xx), once, in a `-rerun` folder; never a wrong answer.

**The selection rule, fixed now** (`select_hard.py`; its output goes to `results/amend18_selection.txt`; the hashes of the files of this amendment are in
`results/amend18a_hashes.txt`). **It uses the dev answers only, and runs once, before any scored call.**
1. *Strata*, from the capability files only (no answers): **A** both engines answer (the lifted solvers answered at least one question of the template);
   **B** the lifted solvers refuse every question of it; **C** no reference program on either engine. Printed by `select_hard.py`.
2. *Pool:* per template, the 6 dev questions on the three contrast arms **S1E, S3 and QG** (18 answers). S1 and Q0 are run and printed, **never selected
   on** (they enter no planned contrast, and pooling every arm would let one arm alone make a template look mixed).
3. *Right* is |answer - gold| <= 1e-3. *Wrong* is any other answer; **no answer (out of steps, a refused or timed-out query) is wrong.** An infrastructure
   failure is rerun once, then counts as wrong.
4. *Keep* a template iff **at least 3 of the 18 are wrong and at least 3 are right**; else drop it (ceiling, fewer than 3 wrong; floor, fewer than 3 right).
5. *Stop:* if fewer than 8 templates are kept, or fewer than 3 in stratum A, the script exits non-zero, I report, and **the rule is not loosened**.
6. *No second pruning:* after the dev selection, no template is added or dropped on seeing scored data.

**What the selection changes, said before the runs.** Dropping templates where the arms tie shifts the estimand to "templates that pass the screen": it
makes arm differences look larger, so a difference such as QG - S1E is easier to find and a tie such as QG - S3 within +-0.05 harder to show. Amendment 18 will
therefore (i) report the contrasts per stratum and make the QG - S3 tie claim on stratum A only, because in stratum B the lifted solvers refuse the queries by
construction; (ii) report the contrasts on all 20 templates, kept and dropped, as a secondary analysis; (iii) say which interval carries each verdict
(a question bootstrap, as amendment 16) and register **"inconclusive" as an outcome**. **Known, not fixed:** some templates draw easier dev instances than
scored ones (or the reverse) by chance, and nothing is rebalanced by hand; instance-level repeats of the same constant answer were removed by the 0.002 gap;
the field `engine_refused` of `questions_hard.json` is False for every record, the strata (not that field) carry the engine's coverage.

**Not claimed whatever comes out:** that a dev result is a result (dev answers decide which templates are scored and nothing else; they are published for
every template, kept or dropped); that a template's hardness is a property of the arms (the templates were not tuned to any arm); that one model's dev answers
predict another's.

**After the dev runs: STOP 2.** I report the dev table (per template and arm), the kept and dropped templates, and this amendment's commit; and wait for
approval before writing Amendment 18 (the scored runs, its hypotheses and readings) and before any scored call.

## Amendment 18, before any scored model call: the hard set scored on all 20 templates, a strict SQL arm, Sonnet 5.5, and three runs on qwen-3.8-27b

**Why.** 18a built H1-H20 and chose among them on dev answers; its dev runs, gate and selection are finished (commit `74f4925f7`, `results/amend18_selection.txt`: 16 templates kept, H3, H6, H15, H20 dropped at the ceiling, 5 kept in stratum A). This amendment scores the hard set. Four things change relative to 18a's plan, each said before any scored call: (1) **the all-20-template reading is co-primary**, not secondary, because the screen conditions on arm outcomes; this revises 18a's sentence "uses only the kept templates" and its "(ii) secondary analysis", and 18a itself stays unchanged; (2) **a new live arm, S1X** (SQL whose answer is its re-run final query); (3) a **Sonnet 5.5 cell**; (4) **three runs per question on qwen-3.8-27b**. Nothing about S1, S1E, S3, Q0 or QG changes: no prompt, guidance, syntax reference, engine code or harness code.

**What already exists, said before the runs.** No scored call of this amendment has been made. Existing: the 18a dev results for five arms (all five dev gates OK; answered S1 118/120, S1E 118/120, S3 103/120, Q0 95/120, QG 69/120; QG's no-answers are "no final answer after 25 steps", mostly in strata B and C); the selection; the capability table (below, produced by `amend18_capability.py` from `results/amend18_check_lifted.txt` and `amend18_check_provsql.txt`). Said plainly about the dev runs: the NeuroLang build of Q0 and QG was wiped by a cleanup of `/private/tmp` after 70 and 65 of 120 dev records and rebuilt on the same commit (`e3ff28833`) with freshly resolved dependencies; the lock of the rebuild is committed (`results/amend18_engine_uv.lock`). **The scored Q0 and QG cells run on that rebuilt build; the dependencies are not those of amendments 11 to 17.** The wipe of an engine build is recorded in `RESULTS.md`.

**Arms and questions.** qwen-3.8-27b, ILAAS, `max_tokens` 8,000, temperature 0, step limit 25, MeSH condition E (`PQ_SET=hard PQ_MESH=E`) as 18a. Questions: the 120 scored questions (6 per template, split `scored`) of **all 20 templates**, kept or dropped. Arms: S1, S1E, S3, Q0, QG as 18a, and **S1X**: S1E (`PQ_SQL_RULES=explicit`) plus the strict harness of S3 ported to DuckDB. After the loop the harness re-runs the final query; the answer is the last numeric cell of a one-row result; the reply's number is ignored; no row, several rows, an error or 25 steps is no answer. Its answer text is S3's `ANSWER` text. S1X lives in new files only (`sql_strict_agent.py`, `amend18_strict_runs.py`); it imports `Database`, `TOOL` and `create_views` from `sql_agent.py` and edits no frozen file; `results/amend18_frozen_check.txt` (`git diff` against `c8631dd66`) is rerun after adding them. One S1X harness check on 20 dev questions (one per template) before the scored runs: a failure of the harness is fixed, a wrong answer is not looked at; the 20 are not used for selection. **Said plainly:** the paper's H1 re-reading (`amend11.py::h1`) requires one numeric cell, not the last numeric value of a one-row result; S1X takes the last, as the Datalog arm and S3 do; the paper's wording is changed to say so.

**Sonnet 5.5** (Anthropic API, as amendments 15 and 17; no temperature is sent, no seed): arms **S1E, S3 and QG** on the same 120 scored questions, one run, run on Margaret in shards. No Sonnet dev run and no selection on Sonnet: Sonnet is scored on all 20 templates, so the kept set is qwen's. S1, S1X and Q0 are not run on Sonnet in this amendment. Budget (estimates, scaled from amendment 17's per-question cost by x2 to x4 and from partial dev records, very uncertain): list 35 to 70 USD, billed 6 to 13 USD; per-cell cap at 1.5 times the upper estimate, `--max-usd` at list price (QG 45, S1E 36, S3 27 USD); a cell that reaches its cap stops and is reported. At most 16 clients; headroom re-measured with `a17_ratelimits.py` before the start; rate-limit rule of amendment 17 (6 attempts, a shard stops after 5 LLM errors in a row, infrastructure failures rerun once in `-rerun`).

**Three runs per question, on qwen only.** All six qwen arms on the 120 questions: run 1 (the registered one) and two more in `-r2` and `-r3` folders (three runs in all). **Every verdict uses run 1 only**; adding runs cannot change a verdict. Run noise is read as: per arm, the accuracy of each run and its spread; per question, the share whose right or wrong status differs between runs; per contrast, its three values.

**Where it runs.** S1, S1E, S1X, Q0, QG on this Mac under one turn of the shared heavy-job lock, at most four ILAAS clients with the one S3 client on Margaret; qwen runs 2 and 3 afterwards the same way; Sonnet on Margaret. The key reaches the clients' environment only.

**Capability, said before the runs and reported (table in `results/amend18_capability.txt`).** The lifted solvers answered 9 of 20 reference queries (stratum A), refused 8 (B: NonLiftable or NotUnate), 3 have no reference program on either engine (C: H16 to H18, strict "more than"). No reference answer was wrong against gold at 1e-3; ProvSQL answered 199 of 204 questions that have a program (5 timeouts at 300 s). Caveats printed with it: the references are written by the author, so "refused" means no liftable formulation was found; "no program" is not a proof that none exists; the strata are decided by the lifted solvers alone, although 18a says "both engines"; a hand-written ProvSQL query timing out says little about an agent's. The table is used for strata only. A refusal or a timeout scores as no answer; no template is dropped for it.

**Readings, registered now; none is a prediction.** Right is |answer - gold| <= 1e-3; no answer is wrong. Contrasts, paired by question: R1 QG - S1E, R2 QG - S3, R3 S3 - S1E, R4 S1X - S1E (the harness), R5 S1X - QG (harness parity), R6 S1X - S3 (the engine, same harness), R7 QG - Q0 (guidance, printed). Each is computed on the **kept templates and on all 20**, pooled and per stratum A, B, C. **A verdict is "confirmed" or "failed" only if both sets give it; if they disagree it is "inconclusive" and the disagreement is reported.** Inconclusive is an outcome. The interval that carries each verdict is the question bootstrap (questions resampled inside each template, 10,000 draws, seed 5, as amendment 16); a two-stage template bootstrap is printed beside it and **qualifies** a verdict (a verdict that holds under the question bootstrap but whose template interval touches 0 is reported as "holds for these templates, not shown across templates"); it never vetoes one. Exact McNemar beside both. **R2's tie is claimed on stratum A only**: equivalent iff the 90% interval of the paired difference lies in (-0.05, +0.05) on stratum A kept and on stratum A all; failed iff the point estimate lies outside and the 95% interval excludes 0 on either; else not shown. No tie claim in B (the lifted solvers refuse by construction) or C. Said plainly: a tie on the dropped templates is partly built in, so the all-A tie is weaker evidence than the kept-A tie; with six questions a template the interval is likely wider than 0.05 and "not shown" is the likely verdict. For R4 to R6: S1X within +-0.05 of QG on both sets would count against the paper's claim that the Datalog gain survives harness parity; S1X above QG with the interval excluding 0 likewise; S1X tying S1E would count against the reading that hidden answers explain S1E's gap. A contrast confirmed on run 1 with the opposite sign in a repeat run is reported as such. Secondary: the share of no answers by arm and cause; the share of S1E answers whose reply differs from its final query's value; the arms' time per question; M1 to M6 of the final programs as earlier amendments.

**What the selection changes, repeated.** The kept set makes arm gaps look larger; the all-20 set does not carry that effect, which is why both must agree for a verdict.

**Not done here, said plainly: the resampled templates.** Selecting on dev answers and scoring the same templates cannot say how the result moves for templates nobody wrote. A fresh set H21-H40, written blind by a new author on the same seven levers, with new instances (`default_rng(6)`), no dev selection and no dropping, is the proper confirmatory set; it needs authoring, gold checks and blind readings, and is the subject of **Amendment 19**, not of this one. Contrasts of Amendment 18 are therefore reported as: confirmed or failed on the 20 templates of H1-H20, and exploratory until Amendment 19 replicates them. Template resampling inside H1-H20 is the bootstrap above.

**Files (new only).** `sql_strict_agent.py`, `amend18_strict_runs.py`, `amend18_scored_runs.py` (the runner), `margaret/a18s_client.sbatch`, `amend18_capability.py`, `amend18.py` (reads only result files; writes `results/amend18_analysis.txt` and `results/amend18_macros.tex`), the hashes in `results/amend18_hashes.txt`, `PROTOCOL18.at`.

**Not claimed whatever comes out:** that a gap on the kept templates generalises; that run 1 is typical (the repeats say how far); that Sonnet's cell is comparable to qwen's beyond the same questions and arms; that an arm that cannot answer is wrong about the engine.

## Amendment 19, before any scored model call (2026-12-13): a difficulty sweep on frozen question families, qwen-3.8-27b and Sonnet 5.5

Approved by the user on 2026-12-13 (text, models qwen and Sonnet, F3 kept, grids as written; STOP B decisions on 2026-12-11). Every number below is read from a file named beside it; nothing is typed from memory.

### Question

Amendment 18 left the SQL arms near the ceiling for Sonnet (S1E, see the right
column of `results/amend19_audit_run1.txt`, "Accuracy vs lineage size") and left
the NeuroLang arms limited by two things that are not the engine: the step cap
and non-liftable queries. Amendment 19 asks: **as one difficulty knob grows on
frozen question families, where does each arm stop answering correctly, and why?**
The unit of evidence stays the question; the knob is the only thing that varies
inside a family.

### What already exists, said before the runs

From `results/amend19_audit_run1.txt` (script `audit_a18_run1.py`, no model call,
run-1 records of Amendment 18, read-only):

1. **How correct SQL answers were produced.** The audit classes every correct
   S1/S1E/S1X answer as closed form, enumeration in SQL, typed values copied from
   printed rows, outside the final query, or sampling. Its table by lineage bin
   shows the mix by bin. No correct answer uses in-SQL sampling and the SQL arms
   do not call ProvSQL (a ProvSQL call is an error there). ProvSQL is reached only
   by the S3 arm.
2. **Lineage is small and weakly tied to correctness inside a template.** The
   audit's per-template table and its right-vs-wrong lineage lines show it. The
   realized lineage of Amendment 18 is capped at 80 rows by `questions_hard.py`.
3. **The step cap decides most no-answers of the NeuroLang arms.** The audit
   section "No answer by step exhaustion" gives, per cell, the no-answers that hit
   `MAX_STEPS = 25` of `arms.py`.
4. **Heuristics.** The method classes are regexes plus re-execution of the final
   query; the audit writes the ids of every class so any class can be read by
   hand. A query that computes but does not reproduce the answer is reported as
   "outside (computing query)", not as a method.

### Design

#### Frozen question families (written before any dev run, hashed)

Each family is one question text with one integer knob. Gene sets are drawn, as
in `geneset_pool` of `questions_hard.py`, from the evidence of one QTL dataset for
a disease, so the genes share reliability rows (that sharing is what makes the
probability not a product).

| Family | Text (knob in braces) | Closed form exists in SQL? | Lifted NeuroLang |
|---|---|---|---|
| F1 | each of the {n} genes has evidence for D in a reliable QTL dataset (generalises H1) | no (shared datasets); enumeration or inclusion-exclusion | answered in A18 (H1) |
| F2 | at least ceil(n/2) of the {n} genes have evidence for D in a reliable QTL dataset (generalises H2/H5) | no | refused NonLiftable in A18 (H2, H5) |
| F3 (control, conditional) | the drug succeeds for at least one indication under a heading with {m} indicated headings below it (generalises H6) | yes, 1 - prod(1-p) | answered in A18 (H6) |

F3 is kept only if the dev feasibility script finds at least 6 admissible
instances for at least 4 grid values; otherwise it is dropped and the drop is
recorded in the dev file before any scored call. F2's k = ceil(n/2) is a fixed
function of the knob, so it stays one knob.

#### Knob grid (fixed before the dev run)

* F1: n in {2, 4, 8, 12, 16, 24}.
* F2: n in {3, 4, 6, 8, 12, 16}.
* F3: m in {2, 4, 8, 16, 32}.

Admissibility of an instance (script `draw_sweep.py`, no model call): exact
gold by BDD (as `hard_algebra.exact_bdd`), Monte Carlo cross-check within the
existing tolerance, answer in [0.02, 0.98], lineage at most 600 rows. The 80-row
cap of Amendment 18 is lifted for this sweep and the lifting is reported. A grid
cell with fewer than 6 admissible instances is dropped by the script before any
scored call, and the realized grid is written to
`results/amend19_realized_grid.txt`. The realized lineage and the number of
distinct datasets touched are recorded per instance and used as a second axis in
the analysis; the knob is the pre-registered axis.

6 instances per cell, drawn with a fixed seed, stratified over diseases as far as
the pools allow. D is part of the instance, not of the knob.

#### Arms and models (unchanged: arms never change inside an amendment)

Arms S1E, S3, Q0, QG, S1X as frozen in Amendment 18 (`results/amend18_hashes.txt`
and `amend18a_hashes.txt` checked by `git diff` on the harness). S1 (plain SQL) is
dropped from this sweep to save cost; its record stays in Amendment 18. Models:
qwen-3.8-27b on ILAAS for all arms; Sonnet 5.5 for S1E, S3 and QG (the cells run
in Amendment 18). The model set is both, as the user decided.

#### Refusals and no-answers are their own category

Every record gets one outcome: right, wrong value, no answer (step cap), no
answer (other error), refused by the solver (NeuroLang NonLiftable / NotUnate,
ProvSQL timeout), or not run. Accuracy is reported on three denominators, all
printed: all questions of the cell; questions the arm attempted to answer (not a
solver refusal); the common subset. A refusal that grows with the knob is reported
as a solver-coverage finding and never as an accuracy loss of the model.

#### Common-subset comparison

Contrasts between two arms use only the questions on which both arms produced
an outcome other than "not run" and, for the engine arms, not a solver refusal;
the number of questions excluded and their outcomes are printed beside each
contrast. A second reading keeps refusals as wrong. Both readings are printed;
neither vetoes the other, as in amendment 18.

#### Step limit

Primary reading: the frozen 25-step limit. Sensitivity reading: the same arm with
a 50-step limit on the questions where the 25-step run ended at the cap, run on
those questions only, reported separately. The sensitivity run is a separate
cell label, never merged into the primary numbers. It changes no prompt, no
guidance and no engine code; it changes the one constant `MAX_STEPS` through an
environment variable that the harness reads, and `git diff` of the harness is
checked and printed.

#### Readings (pre-registered, from files only)

Script `amend19.py` reads only result files and writes
`results/amend19_analysis.txt` and `results/amend19_macros.tex`.

* R1: accuracy per arm and cell with 95% question-bootstrap intervals, per family,
  against the knob (a table and a plot).
* R2: the knob value at which an arm's accuracy first falls below 0.5 of its
  accuracy at the lowest knob value (reported as "not reached" when it does not).
* R3: refusal and no-answer rates per cell by outcome category.
* R4: paired contrasts QG - S1E, QG - S3, S3 - S1E, on the common subset and with
  refusals kept as wrong, per family, with McNemar counts.
* R5: method audit of correct SQL answers per cell (the `audit_a18_run1.py`
  classes, now on this sweep) against the knob.
* R6: step-cap sensitivity (25 vs 50) on the QG and Q0 cells.

#### Predictions written before the runs (not verdicts)

P1: SQL enumeration (bitmask over datasets) stops working once the datasets
touched pass the point where `2^m` worlds exceed the query timeout, and the
accuracy of S1E falls there; closed-form families (F3) show no such fall.
P2: F2 shows NeuroLang refusals growing with n only through NonLiftable, not a
change with n; if the refusal rate depends on n, it is a coverage finding.
P3: ProvSQL (S3) stays exact while it answers; its failures are timeouts and
"rows, not one" format errors.
A prediction that fails is reported as failed.

#### Gates and STOPs

* Dev: the sweep draw is checked first (gold by BDD, Monte Carlo cross-check, the
  realized grid) with no model call. A dev run of the 10 dev questions per arm (drawn as dev split, never scored) checks
  that the harness runs and each arm can answer at the lowest knob value.
  Gate: every arm answers at least half of the lowest-knob dev questions
  without a harness error; otherwise STOP, no scored call.
* STOP A (done): the user approved the text and the model set.
* STOP B (done): realized grid, `results/amend19_realized_grid.txt`.
* STOP C: the dev results and the dev gate, before any scored call.
* Commit, `PROTOCOL19.at` timestamp, push, user's approval, then the scored jobs.
* Final report: what was done, files changed, commits, deviations and why.

#### Files (new only; earlier `results/` stay read-only)

`margaret/a19_client.sbatch`, `draw_sweep.py`,
`amend19_runs.py`, `amend19.py`, `audit_a18_run1.py` (already written),
`results/amend19_audit_run1.{txt,json}`, `results/amend19_realized_grid.txt`,
`results/amend19_analysis.txt`, `results/amend19_macros.tex`, a `RESULTS.md`
section. No edit to the paper draft is part of this amendment; any later edit is
marked visibly in the PDF.

#### Cost and resources

The per-question list-price cost of every cell is in the last section of
`results/amend19_audit_run1.txt`. The cost of the sweep is that mean times the
number of realized questions per cell, computed by `amend19_runs.py --plan`
before any scored call and written to `results/amend19_plan.txt`. Mac jobs take
the shared heavy lock (at most 4 workers, 4 ILAAS clients). S3 runs on Margaret
in one scratch dir for the task; ProvSQL at lineage up to 600 rows may exceed the
300 s timeout, which is an outcome, not a deviation. Margaret quota is tight: the
sweep writes only result JSONL there and nothing is deleted without asking.

### Risks named by Fable's review

1. The BDD gold must stay exact across the grid. The draw script fails closed:
   an instance whose BDD exceeds its node cap or whose Monte Carlo estimate
   disagrees with the BDD beyond 3 standard errors is dropped and listed.
2. If refusals grow with the knob, that is a solver-coverage finding (reported
   in R3), not a benchmark finding.


### Added after Fable's plan (coordinator summary)

* No third developer-authored hard set: the families above are generalisations of
  H1, H2/H5, H6, with one knob each. H1-H20 and the 25-template results stay as the
  small-scale regime.
* Option G ("data too large to print"): a variant of F1/F2 in which the evidence
  rows of the n genes exceed the row limit the SQL tool prints (`MAX_ROWS` of
  `sql_agent.py`), so the model cannot copy rows into the query or its head. It
  is the same families and grid; only the number of printed rows differs. Offered
  as an option, not chosen by the user and not included.
* Rejected, with reasons: tiny probabilities or a 1e-6 tolerance (looks tuned
  against Monte Carlo); a new domain (highest cost); outside-written templates
  (calendar time, kept as a later option).
* Course-change rules, fixed now: if Sonnet S1E stays exact (accuracy within the
  common subset not below its lowest-knob value minus its interval) at the largest
  realized lineage, the claim shifts to guarantees (exactness without model
  arithmetic, cost, variance, refusing instead of answering wrongly) and R3/R5 and
  cost per question become the headline readings. If the BDD gold or the
  admissible-instance pools run out before SQL degrades, the sweep has no usable
  range and is reported as such.

#### Said before the runs: what changed from the plan after the draw (all from files; no model call)

Source: `results/amend19_realized_grid.txt` (script `draw_sweep.py`), approved by
the user at STOP B (F3 kept as a small control; saturation of datasets accepted).

* Gold of F1 and F2 is an exact dynamic programme over the 2^n subsets of satisfied
  genes (independent datasets; each reliable dataset adds its genes independently),
  not the BDD: the BDD exhausted memory on shared datasets (the draft's named risk 1,
  met at n = 4). The BDD is kept as a cross-check where lineage is at most 35 rows;
  Monte Carlo checks every instance (3 standard errors); a failing instance is
  dropped and listed in the grid file. F3 gold is by BDD.
* Realized grid: the cells and their kept counts are in the grid file. F3 is kept
  for m in {2, 4, 8} only (the cells m = 16 and 32 were dropped by script: answers out
  of range). From n = 8 the instances touch 26-27 of the 28 reliability datasets, so
  beyond n = 8 the knob grows the number of evidence rows, not the number of shared
  datasets; realized lineage and datasets touched are the second axis (R1).
* 90 scored and 10 dev questions (dev: the extra instances of the lowest and highest
  cells of each family). The dev gate applies to the dev questions of the lowest cells.
* Step limit: the one harness change is `MAX_STEPS = int(os.environ.get("PQ_MAX_STEPS",
  "25"))` in `arms.py` (default unchanged); it is made, hashed and `git diff`-checked
  in the amendment's commit, never in a running worktree.
* Runner: `amend19_runs.py` (plan, dev, scored; refuses to run without
  `PROTOCOL19.at`). The plan file `results/amend19_plan.txt` has the cost per cell.
  Untested until the dev run.
* S3 (ProvSQL) on Margaret needs `margaret/a19_client.sbatch` (a copy of
  `a18_client.sbatch` with `PQ_SET=sweep`, the template `agentdb_a18`, and the
  sweep question files copied into one new scratch dir); written in the amendment's commit. Margaret quota is tight, so only the result files stay there.

### Amendment 19, note of 2026-12-13 (after the first dev launch, before any scored call): runner changes

The first dev launch of `amend19_runs.py` showed two runner faults, both outside the arms. (1) The committed runner did not start S1X: fixed, S1X now runs after S1E in its lane. (2) The NeuroLang engine can hang inside native code, where the SIGALRM query timeout of `datalog_agent.py` is not delivered: one QG dev question (F1-24-7) ran 55 minutes at full CPU and blocked its lane. The runner now has a **watchdog**: if a cell writes no new record for 900 s, its process group is killed and a stub record (answer null, error "wall-clock: no result after 900 s (runner watchdog)", `wall_clock_stub: true`, zero usage) is written for the first question without a record; the cell resumes. No arm, prompt, guidance, engine or harness file changes; the stub is its own outcome category (R3: "no answer, wall clock"), counted as no answer in accuracy. On the scored runs the same watchdog applies to every cell. Results: `results/amend19_dev.txt` (script `amend19_dev.py`). The hang is not deterministic (F1-24-7 hung once and answered "24 rows, not one" on its second run) and is reported as an engine finding.

Amendment 19, note of 2026-12-14 (before the scored runs; user's go "run it on lucha"): the runner passes `--max-usd` for the Sonnet cells at list price (QG 60, S1E 15 USD; `run.py`'s default of 40 would stop QG below its planned cost); Sonnet S3 on Margaret `CAP=15`. S3 dev results are in `results/amend19_dev.txt`: qwen S3 gate OK (10 of 10 dev records), Sonnet S3 gate OK on the records so far.

Amendment 19, note of 2026-12-16 (during the scored runs): (1) The engine copy `/private/tmp/nl-a16-engine` lost files twice at midnight (2026-12-14 and 2026-12-15), which crashed the first QG and Q0 starts before any record; it was restored from commit `e3ff28833` plus the biomedsql overlay of the probe branch (the recipe of Amendment 18) and its file dates are refreshed every 4 hours; no record of a crashed start exists, so no scored result is affected. (2) The runner gained `steps50` (the 50-step sensitivity on the questions whose 25-step QG or Q0 record ended at the cap); it ran with the same 900 s watchdog, so 50 steps rarely fit; results in the `-steps50` folders. (3) S3 jobs were resubmitted once (held by the scheduler before starting, no record lost): 1058716 (qwen) and 1058717 (Sonnet); they resume at their first question without a record after the 24 h limit. Readings: `amend19.py` writes `results/amend19_analysis.txt` and `results/amend19_macros.tex`; `amend19_partial.py` is the interim readout.

## Amendment 23, before any held-out score and any model call (2026-12-25): regions active with a probability, NeuroStore studies, qwen-3.8-27b

The Qwen runs (ILAAS, billed 0 USD) and the scoring of held-out studies are approved by the user. The Sonnet cells are
costed below and are NOT approved. Amendments 20 to 22 are drafts, not used here. Every count comes from the file named
beside it.

### Question

To say that a study activates a brain region, the count of App. N1 asks whether a reported focus falls on it. A focus is
an estimate of a location, so the region should be active with a probability. This amendment asks two things.

* **Part A, no language model.** When regions are active with a probability, does the support measured on earlier studies
  stay as well calibrated on later ones as the count does, for one region and for two together?
* **Part B, qwen-3.8-27b.** Does an agent state these questions correctly in NeuroLang, and in SQL where it must write
  the probability rules by hand?

What is not claimed: the regions are independent given the study and dependent through the choice of the study, so a
SQL query with hand-written rules reaches every reference answer, and one was written for each question
(`n3/check_gold_n3.py`, `results/amend23_gold_checks.txt`). The claim under test is that the program states the event
and the engine applies the rules.

### The model

The unit of evidence is the study: one training study is chosen uniformly. Region r is active in study s with probability
p(s, r), the share of the volume of r that a Gaussian centred on the foci of s covers, independently over regions given s.
The Gaussian has a width at half maximum of 10 mm, the empirical average over experiments of Eickhoff et al. (2009),
doi 10.1002/hbm.20718. Foci of one study combine by their maximum at each voxel, so close foci are not counted twice.
Three definitions of "covers", fixed before any score:

* `half` (main): the share of the voxels of r within 5 mm, half the width, of a focus;
* `integrated` (secondary, declared in advance): the mean over the voxels of r of the height of the nearest focus'
  Gaussian, 1 at the focus, cut at 3 standard deviations;
* `count` (comparison): 1 if a focus falls on a voxel of r, else 0, as in App. N1.

Atlases: Schaefer 400 (main) and Destrieux (secondary). Studies and concepts come from NeuroStore as in App. N1:
Cognitive Atlas concepts with at least 30 training studies, studies published from 2022 on held out. Counts and hashes:
`results/amend23_build_schaefer400.json`, `results/amend23_build_destrieux.json`.

### What already exists, said before the runs

1. The tables are built and checked voxel by voxel on a sample (`n3/test_n3.py`). The reference program of each of the
   eight question types equals the enumeration of possible worlds on small random tables and the closed form at full size
   (`results/amend23_engine_checks.txt`).
2. **A look at held-out values.** While the questions were listed, the 80 questions' values on the held-out studies were
   printed beside the training ones, before this text was committed. The three definitions, the width, the combination
   rule and the roles main and secondary were already fixed then. The margin of Part A was written in the code but not
   yet recorded elsewhere. No score of Part A has been computed on the held-out studies.
3. The scoring code of Part A was run on a random split of the training studies alone, to test it. On that split `half`
   met the reading below for one region and was not settled for two areas. No held-out study was read.
4. The analysis script of Part B was run on made-up records. No model has seen a question.

### Part A: held-out calibration (`n3/score_heldout.py`)

The support of an event is its probability for a training study about concept c. Each held-out study about c gives the
outcome, the probability of the same event in that study under the same definition. **This outcome is itself modelled:**
the test asks whether the support transfers to new studies, not whether the region was truly active.

Events: `one` (a region is active), `both` (two areas are active in the same study; pairs of regions for Destrieux),
`any` (at least one parcel of an area is active), `reverse` (the study is about c given that the area is active). Scores:
the ratio of mean support to mean outcome; the relative calibration error, the sum over ten equal-count bins of the
absolute difference between support and outcome, divided by the mean outcome (rare events make the absolute error small
whatever the quality); the paper's five-bin error; the Brier skill against the same event with no concept. Intervals are
95 %, from 2,000 draws of held-out studies, the same draws for every definition.

* **Primary, Schaefer 400:** relative error of `half` minus that of `count`, for `one` and for `both`. Below 0.05 at the
  upper end of the interval: as well calibrated as the count. Above 0.05 at the lower end: worse. Otherwise: not settled.
  The two events are read separately and both are reported.
* **Secondary:** the same for `integrated`, for `any` and `reverse`, and for Destrieux; the skill, whose interval must
  exclude 0 for the concept to carry information; `half` and `count` both scored on the count's outcome, where `half` is
  at a disadvantage by construction.

### Part B: the agents (`amend23_runs.py`, `amend23.py`)

* **Questions:** `questions_n3.json`, 80 questions in English, eight types with 8 scored and 2 development questions each,
  drawn with seed 23 by `n3/make_n3.py`; development and scored concepts are disjoint. The types: one parcel, any parcel
  of an area, two areas, one area without another, at least two parcels, expected number of parcels, one area given
  another, the concept given an area. Definition `half`, Schaefer 400, training studies only. Reference answers: closed
  form (`gold_n3.json`).
* **Arms, frozen:** S0, the model alone; S1E, SQL with every probability rule written in the query; QG, NeuroLang with
  the guidance of Amendment 17. Prompts, tools, guidance and the limit of 25 replies are unchanged. `n3_harness.py`
  replaces only the tables, their description, the paragraph on uncertainty and the relations loaded. NeuroLang runs with
  the two lifted solvers of the earlier amendments, at the version of `amend23/ENGINE`.
* **Not run:** ProvSQL and unguided NeuroLang. Nothing is therefore said about ProvSQL on these questions.
* **Runs:** the development questions once, then the 64 scored questions three times. Watchdog of Amendment 19.
* **Development gate:** the scored runs start when every arm has returned its records with no failure of the tables, the
  engine or the server. An error in our files may then be corrected, with a dated note here; the arms may not.
* **Right:** |answer - reference| <= min(max(5 % of the reference, 0.0001), 0.01). No answer is wrong.
* **Primary:** share right, NeuroLang minus SQL, mean of the three runs, 95 % interval over 10,000 draws of questions
  within types. Excluding 0: higher or lower; otherwise not settled. Since SQL reaches every answer, no advantage of
  NeuroLang is predicted.
* **Secondary:** each tool against the model alone; share right by type and wording; reasons for no answer; share of
  final programs that write a probability rule by hand (`measures_code.py`, M5); distance of the answers to the value on
  the held-out studies, for each arm and for the reference answers; time and tokens.

### Limits said now

One model and one atlas in Part B; questions from templates, two wordings per type; one width; independence between the
regions of a study is an assumption, and close regions share foci.

### Cost

`results/amend23_plan.txt`, from the mean price per question of the same arms in earlier amendments: qwen billed 0 USD;
the Sonnet cells need a separate approval and have no lane in the runner.

### Frozen files

`amend23/FROZEN.sha256` (questions, reference answers, descriptions, harness, scripts), `amend23/TABLES.sha256` (the
tables the agents see), `amend23/ENGINE` (NeuroLang version and lock file). The frozen arms are those of commit 56457d8e5.

## Amendment 24, before any model call of it (2026-12-25): the 64 region questions again, on NeuroLang's master

Asked for by the user after the result of Amendment 23, with the model (Sonnet 5.5), the key and the rule that stops the
runs. This is a **rerun on questions already used**: they were scored in Amendment 23 and their NeuroLang answers were
read. Its results stand beside those of Amendment 23 and replace none of them.

### Question

To state the event to an engine should cost the agent no accuracy against SQL that computes the probability, and should
give fewer silent wrong answers. Amendment 23 found the opposite for qwen-3.8-27b. Its engine is commit 9b261aecd, 22
commits before the master of the same evening, whose changes are to the language itself: one separator, clearer error
messages, and refusals. This amendment asks whether the result holds on that master, and what makes NeuroLang fail.

### What is run

* **Engine:** NeuroLang master, commit 05f4a6d09 (`amend24/ENGINE`), the two lifted solvers, as before.
* **Arm QG-master:** the guided NeuroLang arm of Amendment 23. One change, forced by the engine: the benchmark's guidance
  writes `EXPECT[f // event]` where it wrote `EXPECT[f | event]`, which master refuses (`a24_run.py`). The syntax reference
  and the error messages the agent reads are those of master, as they are part of the language under test.
* **Questions, answers, tolerance, limits:** those of Amendment 23, unchanged.
* **Order:** (1) qwen-3.8-27b, the 16 development questions, to find failures of our own files; (2) qwen-3.8-27b, run 1 on
  the 64 scored questions; (3) the reading below. Only if NeuroLang does not fail: (4) qwen runs 2 and 3; (5) Sonnet 5.5
  on NeuroLang, one run, read in the same way; (6) Sonnet 5.5 on SQL with its rules written by hand, one run, and on
  ProvSQL if the check below passes.
* **SQL with qwen-3.8-27b** is not run again: its engine and its prompt have not changed, and the three runs of Amendment
  23 are its result.
* **ProvSQL**, master c05680a60, is an arm only if queries that keep the random choice of the study and the condition, with
  no arithmetic on probabilities, return the reference on all 80 questions (`n3/provsql_n3.py`, no model). Otherwise it
  is left out and the reason reported.

### The rule that stops the runs

**NeuroLang fails** if its share right minus that of SQL is below 0 with its whole 95 % interval, over 10,000 draws of
questions within types; for qwen-3.8-27b, run 1 against the mean of the three SQL runs of Amendment 23. Then nothing else is
run, paid or not, and every wrong answer of the run is examined. The working hypothesis, stated by the user, is that a
failure is a fault of the language. It is checked case by case, on the stored record, into one of three causes:

* **engine:** a program of the record states the question's event and its condition, and the engine refuses it, crashes
  on it, or returns a number other than the reference. The reference is enumeration on a small table and the closed
  form at full size;
* **language:** the program says something else than the question, and the record or the instructions show what led to it:
  the syntax accepts it without a word where a reader would expect a refusal or another meaning, an error message points
  away from the right program, or the guidance omits or contradicts what the program needs. The text that led to it is quoted;
* **agent:** the program says something else, the language behaves as documented, and nothing it showed led there.

A case that fits two causes is counted under the first that applies and marked. Each cause is reported with the smallest
program that shows it. An engine fault is corrected in its own pull request, with a test against enumeration. A later run on
a corrected language needs its own amendment and new questions.

### Readings

* Primary: share right, NeuroLang minus SQL. Whole interval above 0: higher; below: lower; lower end above -0.05: as
  accurate; otherwise not settled.
* Silent wrong answers: the share of questions answered with a wrong number, same difference and interval.
* Secondary: QG-master against the QG of Amendment 23, the same questions; causes of the wrong answers, by type.
* Post hoc, no model: the stored programs of Amendment 23 run again on both engines (`amend23_replay.py`).

### Cost

`results/amend24_plan.txt`: qwen billed 0 USD; one Sonnet run at most 24 USD over all paid calls, at list price, the amount
the user has seen. The key is read from its environment variable only.

### Limits said now

The questions are no longer new to us, and the changes of master were not made for them, though both were written in the
same days by the same group. A single run of a cell. Assigning a cause is a reading by us, so each case is listed with
its record. If the stop rule applies, nothing is learnt about Sonnet 5.5.

## Amendment 25, before any model call of it (2026-12-26): the event, with guidance on the chosen element, on new questions

Approved by the user for qwen-3.8-27b, on the NeuroLang master of the evening. The Sonnet 5.5 step is described and costed but
**not approved**: it needs its own approval. No model has seen these questions.

### Question

To give the probability of an event in a study, a program must say which study is meant and what is known of it.
However, with qwen-3.8-27b, NeuroLang was right on 0.411 of the questions of Amendment 23 and SQL with hand-written rules on
0.750. In 56 of the 113 failures no study was chosen, and in 43 the program gave the probability of both facts instead of the
conditional one. The language accepted these programs without a message, and its reference named neither point. On a later
master, in Amendment 24, NeuroLang was again below SQL for the same two causes, in `results/amend24_analysis.txt`. Hence
this amendment asks whether two general rules and two warnings correct this on new questions, and whether NeuroLang then
answers as often as SQL. The figures are in `results/amend23_analysis.txt` and `results/amend23_posthoc.txt`.

### What changes in NeuroLang

- **Guidance**, NeuroLang pull request 1811, in the assistant's own syntax reference. First, a variable without the
  probabilistic choice means "some s", over all of them at once, so a question on a random s needs the choice. Second, what the
  question takes as given goes after `//` together with the choice; a count or an expected number repeats the choice after
  the last `//` under another variable.
- **Warnings**, NeuroLang pull request 1812. The engine warns of a condition with no probabilistic atom, which
  changes no probability, and of a variable that `EXPECT` sums and that its condition has too. The agent reads them with the
  result of its query. No answer changes.

The old engine is NeuroLang master, commit 031e847f5. The new engine is that commit with these two changes only, commit
bbf762080, and the same dependencies, in `amend25/ENGINES`. The effects of the guidance and of the warnings are not separated.

### What keeps the test fair

The rules were written after we read the 64 questions of Amendment 23 and their wrong programs. Four measures follow.

1. The rules hold for any probabilistic choice and contain no relation and no term of neuroscience. However, two of their
   examples, a count of at least two and an expected number, have the form of two of the known types.
2. All questions are new: concepts that Amendment 23 never used, new wordings, and networks as well as areas.
3. Four question types are new, and no example has their form: one area or the other, three areas together, an area
   given two others, and studies on two concepts at once. They are also read apart.
4. SQL receives the same advice, in arm S1E+. No arm changes after the development questions, unless this text is amended
   first.

The tables and eight of the types remain those of Amendment 23. This limit is stated with the result.

### Questions

`questions_n4.json` has 12 types, each with 8 scored and 2 development questions, that is, 96 and 24. They were drawn with seed
25 by `n4/make_n4.py`, on 46 concepts with at least 60 training studies each. Every reference answer is a closed
form that equals the answer of a reference NeuroLang program on the full tables, in `results/amend25_gold_checks.txt`, and on
both engines, without a warning, in `results/amend25_preflight.txt`. Both equal
the enumeration of the possible worlds on small tables, in `n4/check_engine_n4.py`. Tables, tolerance, limit of 25 replies and
time limits are those of Amendment 23.

### Arms

| Arm | What the agent writes | Guidance |
|---|---|---|
| S1E | SQL, with the probability rules written in the query | as in Amendment 23 |
| S1E+ | the same | and the paragraph below |
| QG | NeuroLang master, commit 031e847f5 | as in Amendment 24 |
| QG+ | NeuroLang, the same commit with the two changes | the two rules and the two warnings |

The prompts are in `amend25/prompts_old.txt` and `amend25/prompts_new.txt`. All arms already read that a question about "a study" is about the one chosen study. S1E+ adds:

> A question about "an s" or "a random s" is about the one s that the random choice picks, not about some s among all of them.
> What the question takes as given of that s ("an s with c", "among the s with c") restricts the choice: the answer is
> the probability that the chosen s has what is given and satisfies the event, divided by the probability that it has what is
> given. Without the division, the number is the probability of both. An expected number is divided in the same way.

ProvSQL is left out. To enter, its query had to keep the random choice and the condition, and return the reference
answer. On the 80 questions of Amendment 23 its current master did not, as `results/amend25_provsql.txt` shows. Dividing two
expected counts by hand gives all 80, but the agent would then write the very rule under test. No claim about ProvSQL follows.

### Runs

1. The 24 development questions, each arm once, qwen-3.8-27b.
2. The 96 scored questions, each arm three times, qwen-3.8-27b.
3. Sonnet 5.5, one run of QG+ and then one of S1E+, only if step 2 does not place QG+ below S1E+ and
   the user then approves the cost.

If step 2 places QG+ below S1E+, nothing else runs, and each failure is examined for a fault of the engine, of the language or
of the agent, as in Amendment 24.

### Readings

An answer a is right if |a - g| <= min(max(0.05 g, 0.0001), 0.01), where g is the reference answer; a missing answer is wrong.
Intervals are at 95 %, from 10,000 draws of questions within types, with the three runs of a question kept together.

- **Primary 1**, share right, QG+ minus QG. An interval wholly above 0 shows that the changes help.
- **Primary 2**, share right, QG+ minus S1E+. An interval wholly above 0 reads higher, wholly below 0 lower, and with its
  lower end above -0.05 as accurate. Anything else is not settled.
- **Secondary**: the same two differences on the eight known and on the four new types; the share of questions answered with a
  wrong number; S1E+ minus S1E; final programs with a hand-written probability rule; warnings shown, and programs
  corrected after one; causes of the wrong answers.

The readings are computed by `amend25.py`, frozen with this text. Both primary readings are reported whatever they are. From the spread of Amendment 23, the half-width of an interval
between NeuroLang and SQL would be about 0.074, given in `results/amend25_plan.txt`. Hence "as accurate" needs QG+ to be
somewhat above S1E+, and a small deficit will remain unsettled.

### Limits

One set of tables, templated questions and independence between the regions of a study are assumed. The rules, the questions
and the scoring come from the same group. Eight questions per type do not settle a single type. Questions written by
others, on other tables, would be needed to confirm the result.

### Cost

Qwen is billed 0 USD. Sonnet costs about 27.32 USD, capped at 35 USD, for one run of two arms. The estimates are in `results/amend25_plan.txt`,
written by `amend25_plan.py`.

### Change of 2026-12-26, before any scored call: guidance in two parts, checked for leaks

Asked for by the user after the development questions were run once and before any of the 96 scored questions. Where it differs, this section
replaces the text above.

**The issue.** To test the language, the guidance must teach the language and give away nothing of the questions. However,
the new reference had three examples with the form of a whole question type: a probability, a count of at least two and an
expected number, each for a chosen element of which something is known. The text above declared two of them. Hence the
three are removed, and with them the full forms that the warnings proposed.

**Two parts.** The guidance of arm QG+ is now in two parts.

1. *Language and engine*: the assistant's syntax reference, now without any example from neuroscience, and the general rules on
   `PROB` and `EXPECT` of the earlier amendments. The rule on the chosen element is said in words, with
   `PROB[a(s, x) // chosen(s)]` as its only example.
2. *Dataset*: the relations, what is uncertain in them, the names, and the form of the answer. It is the text of the SQL
   arms, with their words for tables replaced by those for relations.

**Leak check.** `amend25_leaks.py` reads the prompts and writes `results/amend25_leaks.txt`. It searches the language part for
the relations, concepts, areas and networks of the dataset, every part for five words in a row of a question and for reference answers, and
the examples for the form of a question type. It finds the three examples above in the first version. In the
present one it finds only the word "language", which is also the name of a concept that no question names. All arms also read two sample rows of each table; the questions that name one of their values are listed there.

**Engine.** Counts and expected numbers needed the last two of these examples because the engine refused the direct program. Hence the
new engine also has two corrections, made after reading the failures of the old questions: a count can share its
element with what is known, NeuroLang pull request 1836, and an event with the absence of another one is computed when a
certain relation restricts the element, NeuroLang pull request 1837, commit e0e08bf17. The engine of QG is unchanged. QG+ minus QG therefore
measures the guidance, the warnings and the two corrections together.

**Runs.** The development questions are run again for QG+ alone, arm `qgt`; the first version, arm `qgp`, is kept in
`results/` and is not scored. The scored runs, the readings and the stop rule are those above, with `qgt` as QG+.

**Limit.** The rule on the chosen element was written after reading failures on questions of eight of the twelve types. The check
finds text that gives a question away, not this choice of what to teach. Hence the four new types are read apart, as above.

## Amendment 26, before any model call of it (2026-12-26): the event, in a syntax where `//` always means "given", on new questions

The user adopted the syntax and asked for its results. The development questions run once this text is committed. The scored runs need the
user's approval of this text, recorded in `APPROVED26`. No model has seen these questions.

### Question

To check a conditional probability, a reader and an agent must see at once what is taken as given. In NeuroLang, `//` had two
readings: in `PROB[a // b]` it came before what is known, but in a count or an expected value the first `//` came before the
event. In Amendment 25, 38 of the 54 wrong NeuroLang programs were a count or an expected value with a single `//` and the
study after it, as `results/amend25_posthoc.txt` shows. That reading was post hoc. Hence this amendment asks, on new questions,
whether agents answer right more often once `//` always means "given".

### What changes

| Earlier syntax | New syntax |
|---|---|
| `PROB[COUNT(x) >= 2 // a // b]` | `PROB[COUNT(x; a) >= 2 // b]` |
| `EXPECT[f // a // b]` | `EXPECT[f; a // b]` |

The change is NeuroLang pull request 1839. The earlier forms are refused, with an error that gives the new one. The same engine
also has pull request 1810, an error message for a count in parentheses. The solvers are those of Amendment 25. The guidance is that of
Amendment 25, with the forms rewritten by `n5/given_syntax.py`; the two texts are in `amend26/prompts_earlier.txt` and
`amend26/prompts_given.txt`. The commits are in `amend26/ENGINES`. QG// minus QG+ therefore measures the syntax with its
error messages.

### Questions

`questions_n5.json` has the 12 types of Amendment 25, each with 8 scored and 2 development questions, that is, 96 and 24, drawn with
seed 26 by `n5/make_n5.py`. The wordings are new, two per type. The concept of each question was in no question of Amendments 23
and 25; since few of those left are common, a concept now needs 30 training studies instead of 60, and the second concept of
a question on two may be an earlier one. The reference answers are closed forms. They equal the reference programs on the full tables, without a warning,
and both equal the enumeration of the possible worlds on small tables, in `results/amend26_preflight.txt`. The leak check of
Amendment 25 finds in the new guidance no name of the dataset but the word "language", no wording of a question, no reference answer and no example with the form of a question, in
`results/amend26_leaks.txt`.

### Arms

| Arm | What the agent writes | Guidance |
|---|---|---|
| S1E+ | SQL, with the probability rules written in the query | as in Amendment 25, with the advice |
| QG+ | NeuroLang of Amendment 25, commit e0e08bf17 | as in Amendment 25, in two parts |
| QG// | NeuroLang with the new syntax, commit 7d391a862 | the same, in the new syntax |

Tables, tolerance, limit of 25 replies and time limits are those of Amendment 25.

### Runs

1. The 24 development questions, each arm once, qwen-3.8-27b. They check the files and are not a result.
2. The 96 scored questions, each arm three times, qwen-3.8-27b, after approval.

No arm changes after the development questions, unless this text is amended first. No other model runs in this amendment.

### Readings

An answer is right as in Amendment 25, and a missing answer is wrong. Intervals are at 95 %, from 10,000 draws of questions within types, with
the three runs of a question kept together.

- **Primary 1**, share right, QG// minus QG+. An interval wholly above 0 shows that the syntax helps; wholly below 0, that it harms.
- **Primary 2**, share right, QG// minus S1E+. An interval wholly above 0 reads higher, wholly below 0 lower, and with its lower end
  above -0.05 as accurate. Anything else is not settled.
- **Secondary**: both differences on the two types that need a count or an expected value, and on the ten others; QG+ minus S1E+;
  the share of questions answered with a wrong number; causes of the wrong answers; calls where the earlier form was refused.

The readings are computed by `amend26.py`, frozen with this text. Both primary readings are reported whatever they are.

### Limits

Counts and expected values are needed in two of the twelve types. From Amendment 25, the overall share can rise by about 0.10 at
most through them, and the half-width of the interval against SQL would be about 0.070, in `results/amend26_plan.txt`. Hence a real but small gain may
remain unsettled. The questions are templated, on the tables of Amendment 23, and come from the group that wrote the
language. One model is tested. Questions written by others, and a second model, would be needed to confirm the result.

### Cost

Qwen is billed 0 USD. The runs take about 1.2 hours with four clients, in `results/amend26_plan.txt`.

## Amendment 27, before any model call of it (2026-12-26): the new syntax with Sonnet 5.5, on new questions

This amendment has paid runs. No model call of it, development included, starts before the user approves this text, recorded in `APPROVED27`.
No model has seen these questions.

### Question

To trust that agents answer probabilistic questions more accurately in NeuroLang than in SQL, the result must hold for more than one
model. In Amendment 26, qwen-3.8-27b answered 0.906 of the questions right in NeuroLang and 0.778 in SQL with the advice. However, that is
one model, and the language had an error that the run brought to light. Hence this amendment asks the same comparison of a second model,
Sonnet 5.5, and once again of qwen-3.8-27b, on new questions and with the corrected engine.

### What changes in NeuroLang, and why

Two of the three corrections, 1842 and 1843, come from reading the wrong answers of Amendment 26. They are post hoc for that amendment. Hence the questions are new.

In `PROB[exists(r; active(s, r)), listed(r) // chosen(s)]`, the `r` inside `exists` and the `r` outside of it are two variables, but
they read as one. Of the 27 wrong answers of the new syntax, 11 reuse a name in this way. Moreover, in one of these forms the engine took
the two variables for one, so 5 answers were right by accident. With these counted as wrong, the share right in Amendment 26 is 0.889 instead of 0.906.

| Pull request | Change |
|---|---|
| 1841 | A variable can have the name of a function, such as `count` |
| 1842 | The variable of an `exists` and one of its name outside of it are told apart |
| 1843 | A program that uses one name for both is refused, with the form to write |

The engine is commit a051f90a6: the master branch, which has the syntax of Amendment 26, with these three pull requests and with
1810, 1811, 1812, 1836 and 1837, which the engine of Amendment 26 already had. The solvers and the guidance are those of Amendment 26, the guidance word for word,
in `amend26/prompts_given.txt`. It does not say that the form is refused, so an agent learns of it only from the error message. We ran the
final programs of Amendment 26 on the new engine. It refuses the 5 accidental answers and the 11 wrong ones, and every other answer that was right stays right, in `results/amend27_replay.txt`.

### Questions

`questions_n6.json` has the 12 types of Amendment 26, each with 8 scored questions and 1 for development, that is, 96 and 12,
drawn with seed 27 by `n6/make_n6.py`. The wordings are new, two per type. Few concepts are left that no earlier question used, so 92 of
the 96 scored questions are on a concept of an earlier amendment. None has the type, the concept and the first area of a question of Amendments 25 and 26.
The reference answers are closed forms. They equal the reference programs on the full tables, and both equal the enumeration of the possible worlds on small
tables, in `results/amend27_preflight.txt`. The leak check is that of Amendment 26, in `results/amend27_leaks.txt`.

### Arms

| Arm | What the agent writes | Models |
|---|---|---|
| S1E+ | SQL, with the probability rules written in the query, and the advice | Sonnet 5.5, qwen-3.8-27b |
| QG// | NeuroLang, where `//` always means "given" | Sonnet 5.5, qwen-3.8-27b |

Tables, tolerance, limit of 25 replies and time limits are those of Amendment 26.

### Runs

1. The 12 development questions, each arm and model once. They check the files and are not a result.
2. The 96 scored questions, each arm and model three times.

No arm changes after the development questions, unless this text is amended and approved again. A file of Sonnet 5.5 that reaches its cap stops, and it goes on only with a
new approval. The readings need every file complete.

### Readings

An answer is right as in Amendment 26, and a missing answer is wrong. A program that the engine refuses and the agent does not correct is a missing answer.
Intervals are at 95 %, from 10,000 draws of questions within types, with the three runs of a question kept together.

- **Primary 1**, share right, QG// minus S1E+, Sonnet 5.5. An interval wholly above 0 reads higher, wholly below 0 lower, and with its lower
  end above -0.05 as accurate. Anything else is not settled.
- **Primary 2**, the same with qwen-3.8-27b. It tells whether the result of Amendment 26 holds with the corrected engine.
- **Secondary**: both differences on the two types that need a count or an expected value, and on the ten others; Sonnet 5.5 minus
  qwen-3.8-27b in each arm; the share of questions answered with a wrong number; causes of the wrong answers; programs refused for a reused name.

The readings are computed by `amend27.py`, frozen with this text. Both primary readings are reported whatever they are, and neither stands for the other.

### Limits

If Sonnet 5.5 is right on nearly all questions in both arms, the difference cannot be large, and the reading may be "as accurate" at best. The half-width of the
interval would be about 0.059 with three runs, and 0.093 with one, from the spread of Amendment 26. The questions are templated, on the tables of Amendment 23,
and come from the group that wrote the language. Questions written by others would be needed to confirm the result.

### Cost

Sonnet 5.5 is expected to cost 19.53 USD for development and three runs of both arms, and 33.92 USD if it writes as much as qwen-3.8-27b does, at 2 USD per million
input tokens and 10 per million output tokens, in `results/amend27_plan.txt`. A single run would be expected to cost 7.03 USD. The runs stop at 36 USD in all: each scored file at 5.00 USD in SQL and 6.50 in
NeuroLang, and the development files at 0.60 and 0.90. A file can pass its cap by its last question. qwen-3.8-27b is billed 0 USD, and its runs take about 1.0 hour with
four clients.

## Amendment 27b, before any model call of Amendment 27 (2026-12-26): when NeuroLang fails, a stop rule, a corrected error, and runs side by side

The user approved the runs of Amendment 27 on 2026-12-26 at 14:03 UTC, on one condition: when NeuroLang fails, we find out whether the language is at
fault, and if it is, the experiment stops and an issue is opened. This text says how, before any model call. The questions, arms, guidance and
readings of Amendment 27 are unchanged.

### The stop rule

A **failure** is a NeuroLang record with an internal error of the engine in any of its calls, with a wrong number, or without an answer.
The language is **at fault** in three cases:

1. the engine ends in an internal error, that is, in an exception that is not one of its own refusals;
2. it accepts a program and gives a number other than the one of its possible worlds, as the documentation defines them;
3. it refuses a program that the documentation says it answers.

The language is not at fault when the program asks another question than the one in words, when the engine refuses what its documentation refuses, such as a
query that its lifted solvers do not solve, when the service of the model fails, or when a query passes its time limit.

An internal error stops all cells of both models at once, found by the guard of `amend27_runs.py` as each record is written.
Calls in flight are lost and paid. The other failures are read while the runs go on: after the development questions and, in the scored runs, as they come.
For case 2, the program is computed again by enumeration on small tables. If the language is at fault, `amend27/STOP` ends all cells.
Each failure that is read has a line in `amend27/ALARMS.md`, with the case or the reason why the language is not at fault. If an internal error
turns out not to come from the language, the runs resume on the same files, and nothing that was answered is asked again.

**After a stop.** An issue with a minimal program is opened on the repository of NeuroLang, and the user is told. The records up to the stop are kept
and reported as such. They give no reading, and they are never pooled with later ones. The runs continue only with a new dated amendment that the user approves, on the
corrected engine, with both arms and both models from zero, on new questions, and with its own cost.

**What the rule can bias.** Only the answers of NeuroLang are read during the runs, and a correction can only help NeuroLang. Hence a continuation uses new questions, and
the report gives every stop, with the shares right at that point.

### The corrected error

The records of Amendment 26 have one internal error, in several calls. A probabilistic atom beside `PROB[a // b]`, as in
`ans(p) :- chosen(s), PROB[a(s) // b(s)] = p`, ended in *'Constant' object has no attribute 'is_fresh'* instead of the message that says how to write the
program. It is issue 1846, corrected by pull request 1847. The program is still refused. The engine is now commit e8c166cac, that of Amendment 27 with this
correction. The checks of Amendment 27, computed again on it, are in `results/amend27b_preflight.txt` and `results/amend27b_replay.txt`.

### Runs side by side

The two models run at the same time. Sonnet 5.5 has one client per file, that is, 6 in the scored runs, and qwen-3.8-27b has 4 clients in all. The scored runs start once every
failure of the development questions is read. The total for Sonnet 5.5 stays at 36 USD. The caps are now 4.75 USD for a scored file in SQL
and 6.25 in NeuroLang, and 0.60 and 0.90 for development. They add up to 34.50 USD, which leaves 1.50 USD for the questions in flight when a file reaches its cap.
