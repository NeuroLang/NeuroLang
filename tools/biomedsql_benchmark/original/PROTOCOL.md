# NeuroLang against SQL on the BiomedSQL authors' own test questions: protocol

Written on 2026-12-26, before any scored model call. Paths are relative to this folder (`original/`); `B/` is
`tools/biomedsql_benchmark/`. Every number below is copied from a file that a script of this folder wrote, named next to it.
**Not frozen**: the "does not lose" margin is still to be set by the user. The freeze is the commit of `PROTOCOL.at` and of
`FROZEN.sha256` after that, and `run.py --scored` refuses to start without both.

## Question

On questions written by others, the authors of BiomedSQL (Koretsky et al., arXiv:2505.20321v6, COLM 2026), does an LLM agent that
writes NeuroLang (Datalog) answer as often as the same agent writing SQL, by the authors' execution accuracy? Questions,
gold answers and metric are theirs. The agent, the tables and the two languages are ours.

## Questions

* **Source:** `benchmark_data/dev_sample.csv` of the Hugging Face dataset `NIH-CARD/BiomedSQL`, revision
  `a017d4efce2a24f1296fba730524e86115872780`, sha256 `ac1221d2e1cb7bce0aeb158c790ec24edb040f8bf9c51a3104b1baf13320a6d3`.
  This is the sample that the authors' code loads for their test (`run_llm_experiments.py`, `results.py` of
  github.com/NIH-CARD/biomedsql at `cfd9e9c52`). The file is data: it is downloaded into `data/` (git-ignored) by
  `fetch_questions.py`, and every script checks its hash.
* **Counts** (`results/questions.txt`): 546 questions from **38 templates**. Q26 and Q71, the two counting templates of
  BiomedSQL, are not in the sample. Two questions are among the 160 items of `B/items.json`, which earlier runs used:
  Q16.716 and Q23.1324, both development items. They are removed, so **544 questions** are scored. Their ids and templates
  are in `questions.json`. Of the 544, 104 have an empty gold result, 49 are `LIMIT 1` questions and 32 have a gold result
  cut by its `LIMIT` (as many rows as the LIMIT, 100 or 1,000). Per template, 1 to 16 questions.
* The templates are not new to us: all 40 were used in `B/PROTOCOL.md` and `B/strategies/`, and the guidance written then
  came from their failures. Neither arm here gets that guidance (see "Guidance").

## Tables

The five BiomedSQL tables that the 38 templates read, as parquet files of the same dataset (`db_data/`), with all their
columns and the authors' column names: `pd_gwas`, `ad_gwas`, `smr`, `drug`, `drug_indication`. Their sha256 are in
`results/tables.sha256`. Both arms read the same values (`tables.py`): missing text is the empty string, booleans are the text
'True' or 'False' (Datalog has no True and False constants), numbers are kept. The tables hold no NaN, and only
`drug_indication.usan_year` has missing numbers (NULL in DuckDB, NaN in NeuroLang; no gold query reads it). The authors
ran on ten BigQuery tables; here the agent sees only the five that the templates read.

## Arms

Both arms see the same schema text (`schema.txt`, written by `tables.py`: the five tables, their columns in order, one
description each and two sample rows). Both use the same model route, temperature, reply limit (8,000 tokens) and step
cap (25 model replies), the client of `B/probquery/arms.py`, and the same answer sentence, the authors' rule 7
(`handlers/react/react_sql_agent.py`) in words that fit both languages:

> Always include the UUID column of the rows in the result of your final query, except in questions that need counts per group.

Neither arm gets worked examples or any dataset guidance (see "Guidance"). The code is `agents.py`.

* **N (NeuroLang).** The repository's `ReactAgent`, unchanged, on an engine of the five tables only (`nl_engine.py`) with
  the string functions `lcase` and `str_contains`. Its tools are list_predicates, describe_predicate, search_values,
  check_query, run_query and final_answer. Its system prompt includes the syntax reference of the pinned NeuroLang. There
  is no verification round and no rule comments. It is arm S2 of `B/probquery/` without that arm's guidance.
* **S (SQL on DuckDB).** The loop of `B/probquery/sql_agent.py` (arm S1) on the five tables as DuckDB views, with its tool
  run_sql (at most 200 rows shown). Like N, it has a tool final_answer(query). The query is run; a failing query is
  rejected; an empty result must be confirmed by a second identical call, in the words of N's toolbox; an accepted query
  ends the run.
* **The answer** of both is the final query, run again in full and scored. No accepted final answer within 25 replies is no
  answer. N's out-of-steps fallback (its last query that gave rows) is recorded and not scored.
* **Known differences** that the harnesses keep: N has more tools and sees 10 rows of a result, while S sees 200; N's prompt is
  longer (its syntax reference and relation listing). The prompts are in `results/prompts/` (`dump_prompts.py`), with their
  hashes in `FROZEN.sha256`.
* **Cost of "the k first" in Datalog.** Written as the syntax reference writes it (count the rows before), it compares
  every pair of candidate rows. In the oracle the largest case (Q50.1293, 20,757 candidate rows) took 970 s
  (`results/oracle_nl.jsonl`) and the job peaked near 108 GB (`sacct -j 1088778`, MaxRSS, not written by a script). In the
  agent runs every query of either arm, and the final query, has 300 s (`QUERY_TIMEOUT` of `B/probquery/arms.py`); so the
  largest top-k questions may time out in N where DuckDB answers in a second. This is part of what is compared. The final
  query of N is run again inside the run process, with the time limit but no memory limit, and both arms share one job
  of 96 GB: a very large final query could stop both arms. **Open before the freeze:** one job per arm, or more memory.
* **No LIMIT instruction.** The authors' rule 8 ("default your queries to LIMIT 100") is not given to either arm. Datalog
  has no LIMIT, and a fixed default would favour SQL on the 32 questions whose gold result is cut. **Open for the user**
  together with the margin.

## Guidance

The user's rule: guidance must not leak, and it has two parts, one specific to the language and its engine, one to the
dataset. What each arm receives, exactly:

| | N (NeuroLang) | S (SQL) |
|---|---|---|
| Part 1: language and engine | the syntax reference of the pinned NeuroLang, `datalog_reference()` of `neurolang_apps/utils/llm/prompts.py` (`DATALOG_REFERENCE`), and the agent's own tool descriptions; in `results/prompts/N_syntax_reference.txt` | none (the model's own knowledge of DuckDB SQL; the role paragraph names the dialect and the tools) |
| Part 2: dataset | `schema.txt`, as the engine's description, and the relation listing the agent builds from the engine (names and columns) | `schema.txt` |
| Answer form | the sentence above | the same sentence |

(a) **Part 1, where it comes from.** The pinned master `031e847f5` does **not** contain NeuroLang PR 1811 (branch
`docs/guidance-chosen-element`, open on 2026-12-26), which turns the reference into "the language alone" and adds a test
that it names no dataset. The reference is therefore master's `DATALOG_REFERENCE`. Its deterministic sentences (rules,
negation, comparisons, the largest by a value, "only for the k largest ... rank by counting", aggregation) were already in
the file on 2026-10-21 (the package split, #980), before the BiomedSQL probe began on 2026-11-23, so they were not tuned on
BiomedSQL templates. Later changes to the file (#1328 to #1783, 2026-11-20 to 2026-12-25) concern the probabilistic
constructs and the assistant's checks; some followed failures on the probe's probabilistic questions over the BiomedSQL
tables (for example #1451, how to look at a probabilistic relation), none mentions the SQL templates, and none applies to
these deterministic questions. `leaks.py` checks the text (below).

(b) **Part 2, the dataset part,** is the schema text, identical in both arms. It was written once from column names, types
and the engine's table descriptions (`engines.yaml` of the probe branch, 2026-11-23), not from questions. N also reads its
relation listing, which repeats the names and columns of the schema.

(c) **Open choice for the user (not decided here):** whether arm N also receives the existing language guidance of the
`biomedsql` engine (`guidance.yaml` of the probe branch, or `B/guidance.txt`). **Leak risk, plainly:** that text was written
from failures on the 20 development templates of these same 40, by an author who had seen the gold SQL of one item of
every template, test templates included (`B/PROTOCOL.md`). Its sentences state conventions of the gold SQL: the SMR
threshold `p_SMR_multi < 2.95e-6`, drug names matched as substrings of name, trade names and synonyms, approval as
`max_phase_for_ind = 4.0`, the top SNP by smallest p with `p_HEIDI > 0.01`. The provenance table of `B/PROTOCOL.md` lists the
templates whose gold SQL shows each convention; most of them are in this sample. Giving that text to N alone would hand N
part of the answer key. If it is given,
S should get the same text and both results be reported as "with in-template guidance".

**Leak check, before the freeze** (`leaks.py`, the checks of `B/probquery/amend25_leaks.py` adapted to these questions; that
file is written for Amendment 25's questions): (1) the language part names no table or column of
the dataset; (2) no text an arm receives has five words in a row of one of the 546 questions, a reference answer or a gold
UUID; (3) no worked example; (4) the questions that name a value of the schema's sample rows. It runs in the oracle job on
the dumped prompts, and again on any guidance text an arm would receive. Result (`results/leaks.txt`):
the syntax reference names no table or column; no prompt of either arm shares five words in a row with a question, holds a
reference answer or a gold UUID, or has a worked example. The table and column names in N's system prompt are those of
its relation listing, and 'UUID' in S's is the answer sentence. 81 questions name a value that appears in the two sample
rows of `schema.txt`; the schema text is the same in both arms, so this touches both.

## Engine

NeuroLang master **`031e847f5bf46d013cf354dfded0e33a305cd7df`** (upstream tip on 2026-12-26; it is the merge of PR 1813),
unmodified. It contains no `biomedsql` engine folder; `nl_engine.py` builds the five relations itself. On Margaret: a `git
archive` of that commit, this folder laid over it (`margaret/setup.sh`), and a venv whose packages are listed in
`venv_freeze.txt` (Python 3.12.13; duckdb 2.0.1; sqlglot 30.41.0).

## Models

1. **qwen-3.8-27b** on ILAAS (`https://devllm.ilaas.fr/v1`, key `ILAAS_API_KEY`), first. Two clients, one per arm (ILAAS
   is shared: at most 2 concurrent clients). Billed 0 USD.
2. **Sonnet 5.5** (`claude-sonnet-5-5`) on the Anthropic API (`PQ_PROVIDER=anthropic`, key `ANTHROPIC_API_INRIA_KEY`),
   second, only after the qwen run, with prompt caching on (the client marks the system prompt and the conversation).
   **Hard cost cap 30 USD:** each arm stops when its records reach 14 USD, priced by `cost.py` at the list price (input 2,
   output 10, cache read 0.10, cache write 2.50 USD per million tokens).

One run per question, arm and model. Keys come from environment variables only, sourced in the subshell of the client or
passed to Margaret over ssh stdin; never printed, logged or written.

## Metric and scorer

**Primary: the authors' execution accuracy (EX).** `ex_score.py` transcribes `get_metrics` with
`uuid_finder=find_uuid_in_row`, the path of the authors' agents (`analyze_react_results`), from `utils/analysis_utils.py`
of github.com/NIH-CARD/biomedsql at `cfd9e9c52fa19d2b263d495309339c49e852a08c` (lines 16-38 and 119-160): the UUID of a
returned row is its first value with one of the authors' UUID prefixes; EX is 1 when the set of returned UUIDs equals the
set of gold UUIDs; when no returned row has a UUID, the sets of all values are compared; a query that did not run scores 0.
The integer comparison of Q26 and Q71 is kept, though neither template is in the sample. **JAC** (Jaccard of the same sets)
is secondary. `check_scorer.py` runs both functions on 3,276 cases (each of the 546 golds against itself, minus a row, plus
a row, without its UUID column, empty, and a failed query): EX identical in 3,276, JAC in 3,275; the one JAC difference
is in the no-UUID fallback, where pandas pads rows with NaN (`results/check_scorer.txt`).

## Oracles

Both oracles ran in one Margaret job (1088778, 2026-12-26, harness `f4bd4cd41`, engine `031e847f5`).

* **S, the gold SQL in DuckDB** (`oracle_sql.py`: the authors' BigQuery SQL with the table names replaced and transpiled
  by sqlglot, booleans compared as text): **EX 528/546 (96.7%)**, 526/544 scored, no error (`results/oracle_sql.txt`).
* **N, a gold Datalog program per question** (`oracle_nl.py`: one translation rule per construct of the 38 templates,
  "the k first" written by counting the rows before, as the syntax reference does): **EX 526/546 (96.3%)**, 524/544 scored,
  no error, no timeout; the slowest question took 970 s (`results/oracle_nl.txt`).

Neither reaches 100%. Every question that either oracle misses is one whose gold result is cut by its `LIMIT` where the
cut does not follow from the query (`ties.py`, `results/ties.txt`). Of the 32 cut golds, 12 (all Q50, ordered by p) are
fixed by the query. In 18 (templates Q1, Q4, Q5, Q6, Q7, Q34, ordered by a clinical phase), the rows at the cut are tied:
the gold holds the rows before the tie and an arbitrary part of the tied rows (for example Q6.1293: 1,545 rows, all tied,
gold keeps 100). In 2 (Q16.1316, Q80.342) the gold SQL has a `LIMIT` and no `ORDER BY`, so any subset of that size is
an answer and the gold is one of them. Both oracles miss the 18 tied questions. DuckDB returned the gold subset for
the 2 unordered ones, which another engine or version need not do, and the Datalog programs return every row
there (no rule for a LIMIT without order). Per template: SQL misses Q1 2/12, Q4 2/12, Q5 2/12, Q6 4/16, Q7 4/5,
Q34 4/16; Datalog misses the same and Q16 1/14, Q80 1/4. No question is removed or changed for this; it is reported
as is. On these 20 questions EX depends on the order in which an engine breaks ties, for either arm.

## Primary comparison

For each model: **EX of N minus EX of S**, paired by question, the mean over the 544 questions (as the authors' EX). 95%
interval: **open for the user, with the margin**: (a) a bootstrap over templates (the 38 templates resampled, their
questions kept together), or (b) a bootstrap over questions. The analysis script is
written and hashed before the freeze, once the choice is made.

**"NeuroLang does not lose"** for a model if the lower end of that interval is above minus the margin:

> **Margin: TO BE SET BY THE USER BEFORE THE FREEZE**

Power, beside it (`power.py`, `results/power.txt`; no model call). The records hold no SQL arm and no EX, so pairs of single
runs of NeuroLang conditions (Sonnet 5.5, judge-scored, `B/results`, `B/strategies/results`) stand in for the N - S pair,
on the 38 templates with their real sizes:

| Interval | half-width, median (max) | margin with 80% power when the arms are truly equal, median (max) |
|---|---|---|
| (a) bootstrap over templates, between conditions | 5.5 (11.5) points | **9.4** (17.7) points |
| (a) bootstrap over templates, two runs of one condition | 3.4 (5.1) | 5.1 (9.8) |
| (b) bootstrap over questions, between conditions | 2.2 (3.8) | **5.0** (8.7) |
| (b) bootstrap over questions, two runs of one condition | 1.7 (2.0) | 3.2 (4.6) |

The two candidate margins are therefore about **10 points** with (a) and about **5 points** with (b). The stand-ins are
probably optimistic: N and S differ in language, not only in prompt, and qwen-3.8-27b and EX will be less accurate than
Sonnet under the judge, so the two arms will disagree on more questions. (b) ignores that questions of a template are not
independent; that is why its 80%-power margin is more than twice its half-width.

Secondary: JAC; EX on the 512 questions whose gold is not cut by its LIMIT, on the 32 that are, and without the 20 whose cut is arbitrary; EX per template; the
share of questions with no accepted answer; steps, tokens and cost; the `B/scorer.py` judge on the Sonnet cells.

## Cost and time

`results/plan.txt` (`plan.py`, from the closest existing records on the same routes and harnesses; those questions were
probabilistic, so these are estimates):
* Sonnet: about 0.044 USD per question for S and 0.051 for N, **about 52 USD** for both arms on 544 questions, above the
  30 USD cap. At those prices the budget of 14 USD per arm ends near question 316 (S) and 274 (N). The questions are run in
  one fixed random order (seed 26), the same for both arms, so a stopped run leaves a random sample; the comparison is then
  on the questions both arms answered, reported as such. **Open for the user:** raise the cap or accept a partial Sonnet run.
* qwen: 0 USD; about 10.6 h (S) and 40.9 h (N) with one client per arm.

## Hashes and runs

`FROZEN.sha256` (written at the freeze) holds the sha256 of `questions.json`, `schema.txt`, `agents.py`, `ex_score.py`,
`run.py`, `nl_engine.py`, `tables.py`, `orig_common.py`, `cost.py`, `B/probquery/arms.py`, the two system prompts and this
file; `freeze_hashes.py --freeze` writes it and `run.py --scored` checks them. The hashes of the same files on
2026-12-26, before the freeze, are in `results/hashes_now.txt`. Runs: `margaret/agent.sbatch` (`MODE=scored MODEL=qwen`, then `MODEL=sonnet`), on
Margaret's `parietal` partition; records in `results/<model tag>/{N,S}.jsonl`.

## Smoke test (unscored)

To prove the harness end to end, before the freeze: `MODE=smoke MODEL=qwen` (job 1088779, 2026-12-26), qwen-3.8-27b on
ILAAS, both arms, on 5 development items of `B/items.json` that are not among the 546 (`make_smoke.py`, one per
template: Q42.1300, Q49.48, Q11.1900, Q2.1774, Q50.184). Both arms ran all 5 to an accepted final answer, the query was run
again and scored: S EX 2/5 (2 to 4 steps), N EX 2/5 (3 to 7 steps), the same two items right. No error. These are
unscored and are not part of the comparison; the records are in `results/smoke-unscored/qwen38-27b-ilaas/`.

## Limits said now

The templates were used before by us, and the schema text and the engine description come from the group that builds
NeuroLang. A single run per cell. 38 templates, so intervals over templates are wide. The authors' EX compares sets of
UUIDs and so counts a correct answer cut differently by its LIMIT as wrong; that affects both arms.
