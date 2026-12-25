# Amendment 24, notes of 2026-12-26

* The stop rule applied after run 1 (`amend24_analysis.txt`): no other arm of this amendment was or will be run.
* The report part of `amend23_replay.py` was edited after its hash was written in `amend24/FROZEN.sha256`; `translate` and
  `run`, which the arm uses, did not change (commit 236750112).
* ProvSQL is left out: queries that keep the random choice did not return the reference on all 80 questions
  (`amend25_provsql.txt`).
