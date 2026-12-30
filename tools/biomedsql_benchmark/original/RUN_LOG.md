# Run log of the frozen protocol

This file records events after the freeze (`PROTOCOL.at`, 2026-12-26T10:37:27Z).
It is not among the frozen files and changes none of them.

## 2026-12-26, first scored run on Qwen: stopped, nothing scored

- Jobs 1089693 (NeuroLang arm) and 1089694 (SQL arm) started after the freeze.
- Both were cancelled at 11:47 UTC under the stop rule of the runner: a
  NeuroLang failure that looks like a language error stops the other runs,
  and is reported before anything continues.
- The failure: 5 questions of template Q58 raised an internal engine error
  in the NeuroLang arm.
- Records written at cancellation: 209 in the NeuroLang arm, 420 in the SQL arm.
- The analysis script was not run. No score, interval or verdict was computed
  from these records.
- The decision to resume, or to freeze again and rerun, is the owner's and is
  recorded below when taken.

## 2026-12-26, owner's decision: second freeze on a new engine

- Decision of the owner: "Yes start on the fixed engine". Both arms restart
  from zero on all 544 questions, on engine e8c166cac (`ENGINE_R2`), under
  the second freeze (`PROTOCOL_R2.md`, `PROTOCOL_R2.at`, `FROZEN_R2.sha256`).
- The 209 and 420 records of the stopped run stay on Margaret, unscored and
  unanalysed.

## 2026-12-26, second scored run on Qwen (second freeze): stopped, nothing scored

- Jobs 1090122 (NeuroLang arm, 2 clients) and 1090123 (SQL arm, 2 clients)
  started at 15:02:58 UTC on engine e8c166cac, after the second freeze
  (`PROTOCOL_R2.at`, 2026-12-26T15:01:42Z).
- The SQL arm ended at 15:36:16 UTC with all 544 records.
- Job 1090122 was cancelled at 16:08:39 UTC under the stop rule of
  `PROTOCOL_R2.md`: the reading of the NeuroLang records found an error of
  the language or engine (class c) in one record of the NeuroLang arm.
- Records at cancellation: 266 in the NeuroLang arm (130 and 136 in its two
  files), 544 in the SQL arm. They are kept, unchanged, in
  `results/qwen38-27b-ilaas-r2/` on Margaret.
- The analysis script was not run. No score, interval or verdict was computed
  from these records.
- How the run continues is the owner's decision, one of the two ways of
  `PROTOCOL_R2.md` (resume as frozen, or fix, freeze again and restart from
  zero); it is recorded below when taken.

## 2026-12-30, owner's decision: resume the second run as frozen, NeuroLang arm only

- Decision of the owner (2026-12-30), the first of the two ways of
  `PROTOCOL_R2.md` ("resume as frozen, the questions without a record
  only"): the owner approved running the missing experiments on
  qwen-3.8-27b through ILAAS.
- Unchanged: the engine (e8c166cac, `ENGINE_R2`), the questions, the
  prompts of both arms, the reference text, the model and its route, every
  setting and limit, the scorer and `analysis.py`; `FROZEN_R2.sha256` still
  checks (`run_r2.py --scored` refuses to start otherwise).
- Remaining: the 278 questions of the NeuroLang arm without a record (544
  less the 266 records written before the stop). The SQL arm is complete
  (544 records) and is not run again. The command is the frozen one
  (`margaret/agent_r2.sbatch`, `MODE=scored ARM=N`, 2 clients), whose
  resume skips every question that already has a record. The 266 records
  written before the stop are kept unchanged and, as `PROTOCOL_R2.md`
  item 4(i) provides, count with the new ones in the one analysis.
- Stop rule: unchanged, except that the two engine issues already known and
  reported in the public NeuroLang repository (NeuroLang/NeuroLang#1851 and
  #1852) no longer stop the run; their occurrences are counted and
  reported. Any other record of class (c) stops the run as before.
- No score, interval or verdict has been computed before this entry.
