# Checking programs in SQL, ProvSQL and NeuroLang

`PROTOCOL_H2.md` is the protocol, written by `protocol.py` from the files below. `FROZEN.json` holds the hashes and the time.
`checkers.py run` refuses to start without a file `APPROVED` with the hash of the protocol.

| Step | Command | Writes |
|---|---|---|
| Stored programs of the agents | `items.py` | `stored_items.json` |
| Databases | `altered.py` | one directory of parquet files per database |
| Labels | `label.py LANG ITEMS DB OUT` | the values in `labels/` (gzip); `gold` is the enumeration of the possible worlds |
| Which stored programs are right | `summary.py LABELS` | `faithful.json`, `right_by_luck.json` |
| Right programs | `select_right.py` | `bases.json` |
| Planted errors | `build.py programs` | `test_items.json` |
| NeuroLang in the present syntax | `given.py`, called by `build.py` | |
| Real NeuroLang errors, to be run again | `build.py reals STORED` | `real_items.json` |
| The items that the runs confirm | `build.py items TEST STORED` | `items.json`, `build.json` |
| Power, tokens, protocol | `power.py`, `checkers.py count`, `protocol.py` | `power.json`, `cost.json`, `PROTOCOL_H2.md` |
| Results | `analyse.py` | `results.json` |
| Post hoc: databases for the disputed labels | `tangled.py` | db81 to db100, values in `labels/tangled.jsonl.gz` |
| Post hoc: the fixed analysis with corrected labels | `posthoc.py` | `results_posthoc.json` |
| Post hoc: right answers from wrong programs, counted again | `recount.py` | `right_by_luck_posthoc.json`, from `labels/stored_tangled.jsonl.gz` |
| Results in words | `report.py` | `RESULTS_H2.md`, `h2_macros.tex` |

`LABELS`, `TEST` and `STORED` are directories with `gold_*.jsonl` and the values of the programs: unpack `labels/gold.jsonl.gz`
as `gold_all.jsonl` beside `stored.jsonl` or `test.jsonl`.

`readings_first_syntax/` holds one round on programs in the older syntax. It checked that the answers were valid, and it enters no analysis.
