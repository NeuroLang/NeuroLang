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
