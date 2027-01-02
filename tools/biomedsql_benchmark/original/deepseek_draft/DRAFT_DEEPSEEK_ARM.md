# DRAFT, NOT FROZEN: a DeepSeek arm for the BiomedSQL original questions

**Status: draft for the owner's decision. Nothing here is frozen, approved or started.** It changes no file of
`FROZEN.sha256` or `FROZEN_R2.sha256` and no entry of `RUN_LOG.md`. Written on 2027-01-02 with no model call of any
kind. Paths are relative to `original/`.

## Where this stands

* The experiment compares two arms on the 544 original BiomedSQL questions: **N** (Datalog, the engine's ReactAgent) and
  **S** (SQL on DuckDB). There are no other arms (`PROTOCOL.md`, "Arms").
* Its primary reading is qwen-3.8-27b on ILAAS under the second freeze (`PROTOCOL_R2.md`, engine `e8c166cac`).
  Qwen's scored calls have been made; its records are on the cluster and are not complete in arm N (`RUN_LOG.md`).
* This arm would be added **before any scored DeepSeek call, and before any score, interval or verdict has been
  computed for any model** (`RUN_LOG.md`: "No score, interval or verdict has been computed").

## The arm

* **Same as Qwen, byte for byte where they are files:** the 544 questions (`questions.json`), the five tables and
  `schema.txt`, the prompts of both arms (`results/prompts/`), the reference text of arm N, the tools, temperature 0,
  the step cap (25 model replies), the reply limit (8,000 tokens, `arms.MAX_TOKENS`), the query limits (300 s per query;
  60,000 MB per query of N, `agents.QUERY_MEMORY_MB`; DuckDB's 24 GB), the engine `e8c166cac`, the scorer
  (`ex_score.py`), the outcomes and `analysis.py`, run as frozen on the DeepSeek tag.
* **One run per question and arm**, in the same fixed order (seed 26), each question attempted once; resumes and the
  one rerun of endpoint errors as in `PROTOCOL_R2.md` (own folder, reported beside, never replacing a record).
* **Reading.** Qwen stays the primary reading. DeepSeek is a **pre-specified secondary reading**: the same contrast
  (N minus S, EX, paired), the same intervals (over templates, used for the verdict; over questions beside it), the
  same margin (10 points), all 544 scored and the 524 unambiguous beside. **It is reported in full whatever it shows**,
  with its replies cut, hosts, cost and stops. It is never pooled with Qwen, and the two DeepSeek models below are never
  pooled with each other.
* **Stop rule:** that of `PROTOCOL_R2.md` as the run log of 2026-12-30 leaves it, applied to the DeepSeek records too.

## Which model runs where

| | Shake-down (harness check) | Scored run |
|---|---|---|
| Model | DeepSeek V4 Flash, `deepseek-v4-flash-0731` | DeepSeek V4.1 Flash, `deepseek/deepseek-v4.1-flash-1214` |
| Service | Albert (free; 50 requests and 246,000 tokens per minute) | OpenRouter, **only after the owner's explicit yes** |
| Questions | development items only (below); never a scored question | the 544 |
| Result tag | `results/smoke-unscored/deepseekv4f-albert-orig/` | `results/deepseek41f-or-orig/` (rerun: `-rerun`) |
| Reading | none: it shows only that the harness runs end to end | secondary reading |

* **Host pin (OpenRouter):** every request carries `provider: {"order": ["deepinfra/fp8"], "allow_fallbacks": false}`.
  No other host may serve. If that host cannot serve (for example an account privacy setting), the run stops and the
  owner is told; fallbacks are not turned on. Price of that host: about $0.098 per million input tokens and $0.294 per
  million output tokens (list price of the model: $0.15 and $0.60).
* **Reasoning and reply length.** OpenRouter: reasoning fixed at `reasoning: {"effort": "medium"}`, seed 0, as in the
  sister experiment's DeepSeek arm. Albert: no reasoning field (the model's default, as Qwen on ILAAS). In both, the
  reply limit stays 8,000 tokens **with reasoning counted inside it**, as for Qwen.
* **Replies cut at 8,000 tokens** (`finish == "length"`) are counted per record (`usage.truncated`) and reported per
  arm and model. A cut reply is not asked again; the record stands as it ends.
* **Client header:** the generic name `benchmark-client` in place of the harness's default `X-Title`.
* **Keys** from the environment only (`OPENROUTER_API_KEY`, `ALBERT_API_KEY`), never printed, logged or written.

## Cost, ledger and hard stop

Figures are in `deepseek_draft/ds_estimate.txt`, written by `deepseek_draft/ds_estimate.py` (run with the earlier
probe results folder as its argument) from stored Qwen records; no DeepSeek record exists for these questions, and no
scored record of this experiment is on this machine. Scored run, both arms, 544 questions each:

* **A**, from the 40 smoke records of this harness (20 per arm: 5 distinct development items, 5 of the 38 templates,
  on 4 builds): about $2.4 at the pinned host, $3.8 at list price.
* **A2, the working estimate:** A times 1.17, the largest ratio, in earlier runs on 20 or 40 templates of these
  questions (another model and harness, used for the ratio only), of the mean input per question over all templates
  to the mean over the 5 smoke templates (ratios 0.92 to 1.17 in 8 files): about $2.8 at the pinned host, **$4.4 at
  list price**. The Qwen scored run's time per question (from `RUN_LOG.md`) is near the smoke records', far from the
  probabilistic records', which supports A2 over B.
* **B, conservative:** the larger per arm of the smoke records and of the probabilistic-benchmark records that
  `plan.py` uses: about $15 at the pinned host, $25 at list price. With twice the output (C): $19 and $32.
* **Proposed hard stop: $8** for the whole DeepSeek arm of this experiment on OpenRouter (both arms, any gate calls),
  1.8 times A2 at list price. Alternative if the owner prefers the conservative reading: **$40** (1.6 times B).
  Albert calls are free and not counted.
* **Ledger:** each OpenRouter call's cost, as the API returns it (or its tokens at list price when it returns none),
  is appended to a ledger file of this experiment under a file lock; before each call the ledger is summed, and at or
  past the stop the process ends with no record and no question starts again. This is the mechanism of the sister
  experiment (`probquery/hard2/deepseek_h4.py` on branch `hard2-qwen-prep`, commit `325a923a5`), with its own ledger
  file and its own stop, so that neither experiment's spend blocks the other.
* `cost.py`, `run.py --max-usd` and the `list_cost` field of the records price at Claude Sonnet's list price. They are
  **not** the stop; `analysis.py`'s USD column is a measure of volume only, and the report gives the ledger's figures.
* If the stop is reached, the arm is partial; the questions done are a random subset (the seed-26 order), reported as such.

## Where each arm can run

* **Arm N needs the cluster.** Its per-query limit is 60,000 MB and its job had 160 GB under Qwen; this Mac has 64 GB,
  shared with other experiments, so N cannot keep the same limits here. The 300 s limit also depends on the machine,
  so N should run on the same kind of node as Qwen's N (cluster partition of `margaret/agent_r2.sbatch`).
* **Arm S could run on this Mac** with one or two clients (DuckDB's limit of 24 GB each), only while the sister
  experiment's lanes are idle (their stated worst case is already 56 GB of the 64). It needs a venv of engine
  `e8c166cac` with the packages of `venv_freeze.txt` (DuckDB 2.0.1), the tables checked against
  `results/tables.sha256`, and `data/` fetched (`fetch_questions.py`, `make_smoke.py`); none of these is on this Mac now.
* **Recommended:** both arms on the cluster, as for Qwen (same machine type for both arms, one ledger). To check when
  the cluster is back: that its compute nodes reach OpenRouter (only the ILAAS endpoint is known to work from them). Running S here
  and N there would differ from Qwen's setup and would need the stop split between two ledgers.
* The shake-down (5 development items, small queries) can run on this Mac for S, and for N as a harness check only.

## Development questions

The protocol defines **no development split among the 544**: every one of them is scored. It does define development
items outside them: the 80 `dev` items of `items.json` (the earlier 160-item benchmark), of which 78 are not among the
546, over 20 templates. Qwen's unscored smoke test used 5 of them, one per template, drawn with seed 0 by
`make_smoke.py`: Q42.1300, Q49.48, Q11.1900, Q2.1774, Q50.184.

**Proposal:** the Albert shake-down uses the same 5 items, so that it is comparable with Qwen's smoke and sends no
scored question to any model. They share their templates with scored questions (same wording, other values), as
Qwen's smoke items did. If more harness coverage is wanted, up to 20 items (one per development template) can be drawn
the same way; still no scored question.

## What the runner needs (not implemented; new files only)

1. **`deepseek_draft/` → a non-draft module with the model settings** (about 100 lines): the OpenRouter client change
   of `probquery/hard2/deepseek_h4.py` (`apply()`: host pin, reasoning, seed, header, ledger and stop) with its own
   `CAP_USD` and `LEDGER`, and the Albert change of `probquery/hard2/albert_h4.py`. Those files are not on this branch:
   copy them with their source commit named, or merge the sister branch (owner's choice).
2. **A wrapper `run_ds.py`**, modelled on `run_r2.py` (which is frozen and stays as is): it checks `FROZEN_R2.sha256`
   and `PROTOCOL_R2.at` as `run_r2.py` does, calls `apply()` **before** `run.main()`, so before `agents.py` line 38
   imports `openrouter_client` from `arms` (the import is done inside `run.main`, `run.py` lines 142 and 145), and
   allows only the DeepSeek tags.
   * The shake-down cannot use `run.py --smoke`: lines 123-126 refuse any model other than qwen-3.8-27b. The wrapper
     gives the development items through `run.questions` (as `run_r2.py --only` does) and writes to
     `results/smoke-unscored/deepseekv4f-albert-orig/`; those records carry `"smoke": false`, so the folder is what
     marks them as development.
   * `arms.py` line 276 sets `provider: {"order": ["Anthropic"]}` on OpenRouter and line 331 sets `X-Title`; `apply()`
     replaces both on the payload and the header, as the sister's does.
3. **A new cluster job** `margaret/agent_ds.sbatch`, a copy of `margaret/agent_r2.sbatch` with line 25 (model,
   endpoint, key variable) set for OpenRouter, lines 27-29 (the allowed tags) for the DeepSeek tags, `run_ds.py` in
   place of `run_r2.py`, and the ledger path on the cluster's scratch space.
4. **A test with a mock API** (no paid call), adapted from `probquery/hard2/test_deepseek_h4.py`: the payload carries
   the pin, reasoning and seed; the header is the generic one; each call is written to the ledger; at the stop the
   process ends and writes no record.
5. **A secondary-reading note** at the freeze: `analysis.py deepseek41f-or-orig`, as frozen, plus the ledger summary.
   `analysis.py` (line 242) writes the same macro prefix `\bo` for every tag: the DeepSeek `analysis.tex` lands in its
   own folder, but its macros must be renamed (by a new script) before both are used in one document.
6. **Before any scored call:** a short protocol file, its `.at` and a hash list for the new files, as for the first two
   freezes.

**Time:** wiring 2 to 3 hours; the no-model test about 30 minutes; a venv of `e8c166cac` and `data/` on this Mac for a
local shake-down, about 45 minutes more.

## Open choices for the owner

1. Yes or no to the scored OpenRouter run, and the hard stop: $8 (from the working estimate A2) or $40 (from the
   conservative B).
2. Own ledger and stop for this experiment (proposed), or one shared with the sister experiment's $10.
3. Both arms on the cluster (proposed), or S on this Mac.
4. Reasoning at `effort: medium` (as the sister experiment) or the model's default with no field (as Qwen).
5. Shake-down on the 5 smoke items (proposed) or up to 20 development items.
6. Reuse of the sister's code: a copy with its commit named (proposed) or a merge of its branch.
7. Clients per arm on OpenRouter: 2, as Qwen.
