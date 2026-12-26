# NeuroLang against SQL on the BiomedSQL authors' own test questions: protocol

Written on 2026-12-26, before any scored model call. Paths are relative to this folder (`original/`); `B/` is
`tools/biomedsql_benchmark/`. Every number below is copied from a file that a script of this folder wrote, named next to it.
The freeze is the commit of `PROTOCOL.at` and of `FROZEN.sha256` with this file, and `run.py --scored` refuses to start
without both.

## Choices of the user (2026-12-26)

1. **"Does not lose"**: the lower end of the 95% interval of NeuroLang minus SQL (EX, paired, bootstrap over templates) is
   above **-10 points**. The interval over questions is reported beside it. The power figures are in "Primary comparison".
2. **All 544 questions are scored as the authors do (primary).** The 20 questions whose gold answer is cut arbitrarily by
   a `LIMIT` (inside tied rows, or without `ORDER BY`; `results/ties.txt`) are kept in the primary score, and the score on
   the remaining 524 unambiguous questions is reported beside it.
3. **Guidance in two parts.** Dataset part: the schema text, identical in both arms. Language-and-engine part, arm N only:
   the `DATALOG_REFERENCE` text of NeuroLang pull request 1811 (`packages/neurolang_apps/neurolang_apps/utils/llm/prompts.py`).
   No examples, no dataset guidance, no advice text for SQL. The leak check runs on that reference against the 544 questions
   and their gold answers, and must be clean before the freeze.
4. **Models**: qwen-3.8-27b on ILAAS now, one run per arm. Sonnet 5.5 is **not** run in this stage: whether it runs is
   decided by the user after the qwen result (estimate about 52 USD for both arms, `results/plan.txt`; cap 55 USD if
   approved later).
5. **`//` always means "given"** (NeuroLang pull request 1839, accepted by the user). The engine and the reference text are
   pinned to one upstream NeuroLang commit that contains pull requests 1811 and 1839, so that they agree.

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
  every pair of candidate rows. In the oracle on the pinned engine the largest case (Q50.1293, 20,757 candidate rows) took
  156 s (`results/oracle_nl.jsonl`; 970 s on stage 1's engine) and the job peaked near 113 GB (`sacct -j 1089622`, MaxRSS,
  not written by a script). In the
  agent runs every query of either arm, and the final query, has 300 s (`QUERY_TIMEOUT` of `B/probquery/arms.py`); so the
  largest top-k questions may time out in N where DuckDB answers in a second. This is part of what is compared.
* **Memory.** Every query of N, the agent's and the final one run again, runs in a child process that is stopped at 300 s
  or at 60,000 MB (`QUERY_MEMORY_MB` of `agents.py`, also the agent's `query_memory_mb`); a final query stopped by either
  limit is no answer. DuckDB has a `memory_limit` of 24 GB; a query over it fails with an error, like any failing query.
  One Slurm job per arm (`margaret/agent.sbatch`): N with 2 clients and 160 GB, S with 1 client and 32 GB.
* **No LIMIT instruction.** The authors' rule 8 ("default your queries to LIMIT 100") is not given to either arm: it is
  advice text for SQL, which choice 3 excludes. Datalog has no LIMIT, and a fixed default would favour SQL on the 32
  questions whose gold result is cut.

## Guidance

The user's rule: guidance must not leak, and it has two parts, one specific to the language and its engine, one to the
dataset. What each arm receives, exactly:

| | N (NeuroLang) | S (SQL) |
|---|---|---|
| Part 1: language and engine | the syntax reference of the pinned NeuroLang, `datalog_reference()` of `neurolang_apps/utils/llm/prompts.py` (`DATALOG_REFERENCE`), and the agent's own tool descriptions; in `results/prompts/N_syntax_reference.txt` | none (the model's own knowledge of DuckDB SQL; the role paragraph names the dialect and the tools) |
| Part 2: dataset | `schema.txt`, as the engine's description, and the relation listing the agent builds from the engine (names and columns) | `schema.txt` |
| Answer form | the sentence above | the same sentence |

(a) **Part 1, where it comes from.** The `DATALOG_REFERENCE` of NeuroLang pull request 1811 (branch
`docs/guidance-chosen-element`, head `9b87045de`), as it stands in the pinned commit ("Engine"), which also holds the forms of
pull request 1839. Pull request 1811 makes the reference "the language alone": every example of the earlier text over
neuroimaging data (studies, terms, regions, parcels) is replaced by a neutral one (books, tags, cities), a paragraph on the
element that a probabilistic choice picks is added, and a test checks that it names no dataset. Its deterministic sentences
(rules, negation, comparisons, the largest by a value, "only for the k largest ... rank by counting", aggregation) say what
they said in master `031e847f5`, with the neutral examples; they were already in the file on 2026-10-21 (the package split,
#980), before the BiomedSQL probe began on 2026-11-23. The sentences that pull request 1839 changes are those of `PROB`,
`EXPECT` and `EXPECT_NORM` with a count or a condition. `leaks.py` checks the text (below).

(b) **Part 2, the dataset part,** is the schema text, identical in both arms. It was written once from column names, types
and the engine's table descriptions (`engines.yaml` of the probe branch, 2026-11-23), not from questions. N also reads its
relation listing, which repeats the names and columns of the schema.

(c) **No other guidance.** Arm N does not receive the language guidance of the `biomedsql` engine (`guidance.yaml` of the
probe branch, or `B/guidance.txt`): that text was written from failures on the development templates of these same 40, by
an author who had seen the gold SQL of one item of every template, and states conventions of the gold SQL (`B/PROTOCOL.md`).
Neither arm receives it (choice 3).

**The Datalog that the questions need.** All 38 templates are deterministic: lookups, joins, thresholds, the largest by a
value, the k first by a value, counts per group. None of the 546 gold Datalog programs of `oracle_nl.py`
(`results/oracle_nl.jsonl`) contains `//`, `PROB`, `EXPECT` or `COUNT(...)`; their counts are `AGGREGATE[...](... @ count(...))`,
which pull request 1839 does not change.

**Leak check, before the freeze** (`leaks.py`, the checks of `B/probquery/amend25_leaks.py` adapted to these questions; that
file is written for Amendment 25's questions): (1) the language part names no table or column of the dataset, as written and
in lower case word by word; (2) no text an arm receives has five words in a row of one of the 546 questions, a reference
answer, a gold UUID, or a decimal number that is a value of a gold result or of a reference answer; (3) no worked example;
(4) the questions that name a value of the schema's sample rows. It runs in the oracle job on the dumped prompts of the
pinned engine. Any finding in (1) to (3) stops the freeze. Result on the pinned engine (job 1089622, `results/leaks.txt`):
**clean**. The syntax reference (`results/prompts/N_syntax_reference.txt`, the `datalog_reference()` of `7d391a862`) names no
table or column, as written or in lower case, shares no five words in a row with a question, holds no reference answer,
gold UUID or decimal number of a gold result, and has no worked example. S's prompt names only 'UUID', from the answer
sentence; N's whole prompt names the tables and columns in its relation listing and in the schema text only; neither
prompt shares five words with a question or holds an answer, UUID or number of a gold result. 81 questions name a value
of the schema's sample rows, which both arms read. On the text of pull request 1811 (engine `e0e08bf17`, below; job 1089484,
`results/precheck-e0e08bf17/leaks.txt`): the syntax reference names no table or column (as written or in lower case), shares
no five words in a row with a question, holds no reference answer, gold UUID or decimal number of a gold result, and has
no worked example. S's prompt: only 'UUID', from the answer sentence. N's whole prompt: the table and column names of its
relation listing, and nine decimal numbers that are values of the schema's sample rows, which both arms read (that run
of `leaks.py` did not yet find the schema text where N's prompt puts it on one line; `leaks.py` now does). 81 questions name
a value of the sample rows.

## Engine

NeuroLang **`7d391a862a7f1e0f5cfa4ad0d434af9dcd0019a3`** (`ENGINE`), branch `pin/given-syntax` of NeuroLang/NeuroLang,
unmodified: master `031e847f5` with pull requests 1839, 1810, 1811, 1812, 1836 and 1837 merged into it (none of them merged
upstream on 2026-12-26; their heads then: 1839 `b306bd305`, 1810 `268a892f0`, 1811 `14416e19f`, 1812 `c6c229c1f`, 1836
`903e27737`, 1837 `dff74ce05`). The reference text that arm N receives is the `DATALOG_REFERENCE` of this same commit. This
engine differs from the one of stage 1 (master `031e847f5`, oracle job 1088778).

Checks before the pin ran on `e0e08bf17f484658d288ffe86613e622cae288f6`, the build of the Amendment 25 region-activation test
(`B/probquery/PROTOCOL.md`: master `031e847f5` with the heads of pull requests 1811 `9b87045de`, 1812 `1a612ed03`, 1836
`8e6267408` and 1837 `dff74ce05`): oracles, leak check and prompts in `results/precheck-e0e08bf17/` (job 1089484), smoke test
below. Between `e0e08bf17` and `7d391a862` the reference differs only in the sentences on `PROB`, `MARG`, `EXPECT` and
`EXPECT_NORM` (the forms of pull request 1839); its deterministic sentences are the same.

The engine contains no `biomedsql` engine folder; `nl_engine.py` builds the five relations itself. On Margaret: a `git
archive` of the engine commit, this folder laid over it (`margaret/setup.sh`), and a venv whose packages are listed in
`venv_freeze.txt` (the NeuroLang packages installed from the archive, three of them in place). Every job checks that
`code/SHA` equals `ENGINE`, and the oracle job that the installed packages are those of the archive.

**Oracles on the pinned engine.** Both oracles run again on it, as an sbatch job (`margaret/oracle.sbatch`), before the
freeze. The Datalog oracle must give 524/544 as on `031e847f5`; any difference is reported before going on.

## Models

**qwen-3.8-27b** on ILAAS (`https://devllm.ilaas.fr/v1`, key `ILAAS_API_KEY`), one run per question and arm. ILAAS is
shared with other work: at most 2 concurrent clients per arm (N 2, S 1). Billed 0 USD.

**Sonnet 5.5 is not run in this stage.** Whether it runs is decided by the user after the qwen result: about 52 USD for both
arms (`results/plan.txt`), cap 55 USD if approved. The harness keeps its budget option (`run.py --max-usd`); the Sonnet
route is not in `margaret/agent.sbatch`.

Keys come from environment variables only, sourced in the subshell of the client or passed to Margaret over ssh stdin;
never printed, logged or written.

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

**Outcomes** (`analysis.py`): a question is **right** when EX is 1; **no answer** when the arm gave no accepted final query
within 25 replies, or its final query, run again, gave no result (error, timeout, memory limit); **wrong** otherwise.
No answer is reported by kind: no accepted final query, final query over the time limit, over the memory limit, final
query gave no result, error of the model's endpoint.

## Oracles

Both oracles ran in one Margaret job (1088778, 2026-12-26, harness `f4bd4cd41`, engine `031e847f5`). They ran again on the
pinned engine `7d391a862` (job 1089622, harness `be7f27a6d`) with the same result for every question (EX per question
identical in both oracles); `results/oracle_*.{txt,jsonl}` are those of job 1089622 (log in `results/oracle-logs/`).

* **S, the gold SQL in DuckDB** (`oracle_sql.py`: the authors' BigQuery SQL with the table names replaced and transpiled
  by sqlglot, booleans compared as text): **EX 528/546 (96.7%)**, 526/544 scored, no error (`results/oracle_sql.txt`).
* **N, a gold Datalog program per question** (`oracle_nl.py`: one translation rule per construct of the 38 templates,
  "the k first" written by counting the rows before, as the syntax reference does): **EX 526/546 (96.3%)**, 524/544 scored,
  no error, no timeout; the slowest question took 156 s on the pinned engine (970 s on stage 1's) (`results/oracle_nl.jsonl`).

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

**EX of N minus EX of S**, paired by question, the mean over the 544 questions (as the authors' EX), in points. 95%
intervals by percentile bootstrap, 10,000 draws, seed 26 (`analysis.py`): (a) **over templates** (the 38 templates
resampled with all their questions, the ratio of the sums, as `power.py`), **the one the verdict uses**; (b) over
questions, reported beside it.

**"NeuroLang does not lose"** if the lower end of interval (a) is above **-10 points** (choice 1).

Power (`power.py`, `results/power.txt`; no model call). The records hold no SQL arm and no EX, so pairs of single runs of
NeuroLang conditions (Sonnet 5.5, judge-scored, `B/results`, `B/strategies/results`) stand in for the N - S pair, on the 38
templates with their real sizes:

| Interval | half-width, median (max) | margin with 80% power when the arms are truly equal, median (max) |
|---|---|---|
| (a) bootstrap over templates, between conditions | 5.5 (11.5) points | **9.4** (17.7) points |
| (a) bootstrap over templates, two runs of one condition | 3.4 (5.1) | 5.1 (9.8) |
| (b) bootstrap over questions, between conditions | 2.2 (3.8) | **5.0** (8.7) |
| (b) bootstrap over questions, two runs of one condition | 1.7 (2.0) | 3.2 (4.6) |

With interval (a) and truly equal arms, the median stand-in pair clears a margin of 9.4 points in 80% of sets, and the
worst pair needs 17.7. The stand-ins are probably optimistic: N and S differ in language, not only in prompt, and
qwen-3.8-27b and EX will be less accurate than Sonnet under the judge, so the two arms will disagree on more questions.
(b) ignores that questions of a template are not independent; that is why its 80%-power margin is more than twice its
half-width.

Beside the verdict: the same difference and both intervals on the **524 unambiguous questions** (the 544 without the 20 whose
gold is cut arbitrarily by its `LIMIT`, choice 2).

Secondary: JAC; EX on the 512 questions whose gold is not cut by its LIMIT and on the 32 that are; EX per template; right,
wrong and no answer per arm; steps, tokens, time and list-price cost per question. Outputs of `analysis.py`:
`results/qwen38-27b-ilaas/analysis.txt`, `analysis.json` and `analysis.tex` (LaTeX macros, prefix `\bo`).

## Cost and time

`results/plan.txt` (`plan.py`, from the closest existing records on the same routes and harnesses; those questions were
probabilistic, so these are estimates): qwen 0 USD; about 10.6 h (S) and 40.9 h (N) with one client, so about 20 h for N
with its two clients. Sonnet (not run here): about 0.044 USD per question for S and 0.051 for N, about 52 USD for both arms.

## Hashes and runs

`FROZEN.sha256`, written by `freeze_hashes.py --freeze` at the freeze and checked by `run.py --scored`, holds the sha256 of:
the items (`questions.json`, `schema.txt`), the prompts (`results/prompts/{N,S}_system_prompt.txt`), the guidance text
(`results/prompts/N_syntax_reference.txt`), the scorer (`ex_score.py`), the harness (`agents.py`, `run.py`, `nl_engine.py`,
`tables.py`, `orig_common.py`, `cost.py`, `oracle_nl.py`, `B/probquery/arms.py`, `margaret/agent.sbatch`), the leak check
(`leaks.py`), the analysis (`analysis.py`, `ties.py`, `results/ties.txt`), the engine commit (`ENGINE`) and this file.

**Runs.** One job per arm on Margaret's `parietal` partition, `MODE=scored ARM=N` and `ARM=S` of `margaret/agent.sbatch`;
records in `results/qwen38-27b-ilaas/` (`N.0.jsonl`, `N.1.jsonl`, `S.jsonl`). The 544 questions are taken in one fixed random
order (seed 26), N's two clients each taking every other one. **Each question is attempted once.** A stop that is not the
model's (node failure, job end, endpoint outage) may be resumed for the questions without a record only, by the same
command: `run.py` logs every start and end in `results/qwen38-27b-ilaas/runs.log`. A run stops after 5 errors of the
model's endpoint in a row (an outage); at the next start these trailing records, and only they, are moved to
`*.set_aside.jsonl`, listed in `runs.log`, and their questions attempted again. Any other record is final, an isolated
endpoint error included (no answer). Every resume is also listed in the results.

## Smoke test (unscored)

To prove the harness end to end, before the freeze: `MODE=smoke MODEL=qwen` (job 1088779, 2026-12-26), qwen-3.8-27b on
ILAAS, both arms, on 5 development items of `B/items.json` that are not among the 546 (`make_smoke.py`, one per
template: Q42.1300, Q49.48, Q11.1900, Q2.1774, Q50.184). Both arms ran all 5 to an accepted final answer, the query was run
again and scored: S EX 2/5 (2 to 4 steps), N EX 2/5 (3 to 7 steps), the same two items right. No error. These are
unscored and are not part of the comparison; the records are in `results/smoke-unscored/qwen38-27b-ilaas/`. The smoke test
ran again on the pinned engine and this harness (jobs 1089623 N, 1089624 S; tag `qwen38-27b-ilaas-7d391a862`): all 5
accepted and scored in both arms, no error; N EX 1/5 (2 to 5 steps), S EX 2/5 (2 to 4 steps). On engine `e0e08bf17` with this harness (jobs 1089485 N, 1089486 S): all 5 accepted and
scored in both arms, no error; N EX 3/5 (3 to 5 steps), S EX 2/5 (2 to 5 steps); N's two clients and the run log
worked (`results/smoke-unscored/qwen38-27b-ilaas-e0e08bf17/`).

## Limits said now

The templates were used before by us, and the schema text and the engine description come from the group that builds
NeuroLang. A single run per cell. 38 templates, so intervals over templates are wide. The authors' EX compares sets of
UUIDs and so counts a correct answer cut differently by its LIMIT as wrong; that affects both arms.
