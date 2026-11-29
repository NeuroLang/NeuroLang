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
