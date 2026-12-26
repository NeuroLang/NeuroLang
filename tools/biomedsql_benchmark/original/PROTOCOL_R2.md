# Second freeze: the same protocol on engine e8c166cac, both arms from zero

Written on 2026-12-26, before any scored call of this run. This file amends `PROTOCOL.md`; it is a separate file because
`PROTOCOL.md` is among the files of `FROZEN.sha256`, and editing it would break the first freeze's hashes, which still check.
Everything `PROTOCOL.md` says holds unless this file says otherwise. The second freeze is the commit of `PROTOCOL_R2.at` and
`FROZEN_R2.sha256` with this file; `run_r2.py --scored` refuses to start without both.

## What happened before this freeze

* The first freeze is `PROTOCOL.at` (2026-12-26T10:37:27Z), commit `2434fc738`, engine `7d391a862` (`ENGINE`).
* The first scored run on qwen-3.8-27b (jobs 1089693, arm N, and 1089694, arm S) was stopped at 11:47 UTC after **209 records
  in arm N and 420 in arm S**. **Nothing was scored**: `analysis.py` was not run on these records, and no score, interval or
  verdict was computed from them (`RUN_LOG.md`).
* The engine was then changed. It was changed **after scored questions had been seen by the model** (the 209 and 420
  questions above) **and after an internal engine error on 5 questions of one template** in arm N. The article will say so.
* The records of the stopped run are kept, unchanged and unscored, on Margaret
  (`/scratch/dwasserm/nl_biomedsql_orig/code/tools/biomedsql_benchmark/original/results/qwen38-27b-ilaas/`). No analysis
  reads them. Their counts are reported.

**Decision of the owner (2026-12-26): "Yes start on the fixed engine".** Both arms restart from zero, on all 544 questions.

## What changes

**All settings of `PROTOCOL.md` are unchanged except the engine commit.** The questions, the tables, the schema text, the
prompts of both arms, the language-and-engine reference text, the model and its route, the temperature, the reply limit, the
step cap, the query time and memory limits, the scorer, `analysis.py`, the margin (10 points), the primary reading (interval
over templates, the interval over questions beside it; all 544 scored, the 524 unambiguous beside) are those of the first
freeze, byte for byte where they are files (`FROZEN_R2.sha256` holds the same hashes for them as `FROZEN.sha256`).

* **Engine:** NeuroLang **`e8c166cacfde1b331b4b7b47fe1b033373557606`** (`ENGINE_R2`), branch `pin/given-syntax-27` of
  NeuroLang/NeuroLang, unmodified. It is upstream master `b93ed8c82` (which holds pull request 1839) with open pull requests
  merged into it; the merge commits of the branch name them. Its `DATALOG_REFERENCE` (`neurolang_apps/utils/llm/prompts.py`)
  is the reference text that arm N receives; that file is the same in `7d391a862` and `e8c166cac`.
* **Prompts:** dumped again from the new engine (`dump_prompts.py`, oracle job below). The three files (`S_system_prompt.txt`,
  `N_system_prompt.txt`, `N_syntax_reference.txt`) are identical, byte for byte, to those of the first freeze
  (`results/r2-e8c166cac/compare.txt`).

Operational facts of this run, which change no prompt, model setting or limit:

* Records go to a new folder, **`results/qwen38-27b-ilaas-r2/`**. The run is started by `run_r2.py`, which runs `run.py`
  unchanged except that it checks `FROZEN_R2.sha256` and `PROTOCOL_R2.at` (`run.py` checks `FROZEN.sha256`, whose `ENGINE`
  names the first engine), and by `margaret/agent_r2.sbatch` (the code in `code_r2/`, the venv in `venv_r2/` of the same
  scratch directory, a check that `code_r2/SHA` equals `ENGINE_R2`).
* **Two clients per arm**, 4 ILAAS clients in all (the first run: N 2, S 1), so that both arms run under the same load (the
  owner's instruction to parallelize; ILAAS is shared with another experiment). Each client takes every other question of
  the same fixed order (seed 26). Job memory: N 160 GB, S 64 GB (each S client has DuckDB's limit of 24 GB).
* The ILAAS client retries HTTP 429 and 5xx answers by itself (`B/probquery/arms.py`). A record whose error is an error of the
  model's endpoint after those retries (`LLMError`: network, HTTP 5xx) is final in the primary reading, as `PROTOCOL.md` says
  (no answer). Such questions are run **once** more, by `run_r2.py --only`, into their own folder
  `results/qwen38-27b-ilaas-r2-rerun/`; those records are reported beside the primary reading and do not replace any record.
  A wrong answer is never run again.

## Checks on the new engine, before this freeze

* **The minimal cases** that the owner asked to check ran on a compute node with the new venv and give their rows; on the old
  venv the same script stops with an internal engine error.
* These checks first ran on `a051f90a6`, the branch's head an hour earlier; the owner then pinned its new head `e8c166cac`
  (`a051f90a6` and one more pull request), before any scored call, and every check below ran again on `e8c166cac`.
* **Oracles** (`margaret/oracle.sbatch` with `SUF=_r2 ENGINE_FILE=ENGINE_R2`, job 1090113): Datalog
  **524/544** scored (526/546), SQL **526/544** (528/546), no error (`results/r2-e8c166cac/oracle_{nl,sql}.txt`); EX of every question in both oracles compared with the first freeze's oracle files
  (`compare_r2.py`, `results/r2-e8c166cac/compare.txt`): **EX identical for every one of the 546 questions** in both oracles; the sha256 of the five tables are those of the first
  freeze (`results/r2-e8c166cac/tables.sha256`).
* **Leak check** (`leaks.py`, same job, `results/r2-e8c166cac/leaks.txt`): **clean**, the same findings as on the first freeze's engine: the syntax reference names no table or column, shares no
  five words in a row with a question, holds no reference answer, gold UUID or decimal number of a gold result, and has no
  worked example; S's prompt names only 'UUID'; 81 questions name a value of the schema's sample rows, which both arms read.
* **Smoke test, unscored** (`margaret/agent_r2.sbatch`, `MODE=smoke`, jobs 1090114 N and 1090115 S, 5 development items not among the 546,
  2 clients per arm): all 5 accepted and scored in
  both arms, no error; N EX 1/5, S EX 2/5. Records in `results/smoke-unscored/qwen38-27b-ilaas-r2-e8c166cac/`.

## Stop rule

The owner's condition: if NeuroLang fails, analyse whether it is due to an error of the language or engine, and if so stop
the experiment and report back with an issue to the repository.

1. **Reading.** Every record of arm N that is not right (EX 0, or no answer) is read while the files grow: after about the
   first 30 records, then regularly until the end, not only at the end. The whole trajectory is read (tool calls and their
   answers), not only the final error.
2. **Classes.** Each such record is put in one class:
   (a) the agent's program states another question, or looks up a wrong value;
   (b) the engine refuses the program with a correct message, or the query times out or reaches its memory limit;
   (c) an error of the language or the engine: an internal error or traceback; a wrong result for a program that states the
   question; a valid program refused with a misleading message; documented syntax rejected by the parser.
3. **On the first confirmed (c):** all jobs of this experiment are cancelled at once; no analysis is run; the stop is written
   into `RUN_LOG.md` with the record counts of each arm and the words "nothing scored", and committed. A minimal reproduction
   (few lines, tiny tables, run on a compute node) is built and reported to the owner with a proposed issue for the
   repository. The engine is not fixed by the runner.
4. **After a stop**, the run continues only on the owner's decision, in one of two ways:
   (i) resume as frozen, the questions without a record only (`run.py`'s resume), the error counting against NeuroLang
   (those questions are no answer); or
   (ii) the engine is fixed, a new freeze is written, and both arms restart from zero, with the change stated in the article.
   In both cases the records written before the stop are kept and reported.

## Hashes

`FROZEN_R2.sha256`, written by `freeze_hashes.py --r2 --freeze` and checked by `run_r2.py --scored`, holds the sha256 of the
files of `FROZEN.sha256` with `ENGINE_R2`, `margaret/agent_r2.sbatch`, `run_r2.py` and this file in place of `ENGINE` and
`margaret/agent.sbatch`: the items, the prompts, the guidance text, the scorer, the harness, the leak check, the analysis,
`PROTOCOL.md` and the engine commit.

## Analysis

`python analysis.py qwen38-27b-ilaas-r2`, as frozen, when each of the 544 questions has one record in each arm: outputs in
`results/qwen38-27b-ilaas-r2/analysis.{txt,json,tex}` (macros with prefix `\bo`). The partial records of the stopped run are
never analysed.
