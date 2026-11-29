# Scaling of exact probabilistic query answering: NeuroLang, ProbLog, Scallop (protocol: `PROTOCOL.md`, written 2026-11-29T22:03Z before the timed runs)

## Setup
- **Question.** For safe queries, does NeuroLang's lifted inference scale polynomially while ProbLog and Scallop grow faster or fail? Eight queries (6 safe S1 to S6, 2 unsafe U1, U2), nine sizes from 10^2 to 10^6 `test_evidence` rows (up to 7 million uncertain tuples for U1), 3 repeats, one process per run. Queries, data and rules are in `PROTOCOL.md`, `queries.py`, `gen_data.py`.
- **Versions.** NeuroLang monorepo `upstream/master` `2658dd89d3d79b448137a1a6e57837da387fb42b`; ProbLog 2.3.0 with SDD compilation (`pysdd` 1.0.7; every run records `SDD`); Scallop `scallopy` 0.2.5 built from `scallop-lang/scallop` `668bfb6d45ce302fd4ffa7f29916baf3c7ce36ef` (rustc nightly 1.102.0 of 2026-11-28; the PyPI wheel is macOS arm64 cp39 only); Python 3.12.13, numpy 2.5.5, pandas 3.1.1, AlmaLinux 10.2.
- **Scallop modes.** Exact: `topkproofs` with `k = 10^9` (source read: DNF of proofs plus SDD model counting; nothing is dropped when k exceeds the number of proofs; checked against possible worlds). Approximate: `topkproofs`, k = 3, the default; **its answers are wrong** (below) and it is plotted dashed.
- **Node.** Slurm `normal`, Intel Xeon E5-2695 v3 @ 2.30 GHz, 56 logical CPUs, 503 GB, nodes marg002 (2 chains), marg004 (25), marg005 (5); `-c 1`, `--mem 40G`, 32 GiB address-space cap per run, 30 min limit, 1 thread per library. Up to 8 chains ran at once on a node, so timings carry neighbour noise.
- **Code.** This folder at commit `0b504b471a65` for the timed path (`run_one.py`, `driver.py`, `queries.py`, `gen_data.py`: unchanged since) and the branch head for the analysis scripts; data regenerated from `gen_data.py` (seed 1000 + index; micro seeds 1 to 12) and `degrees.json`; raw runs in `results/runs/`.
- **Deviations from the protocol.** (1) `driver.py` did not recognise pysdd's C message `calloc failed` as out-of-memory; those runs were labelled `error` and `summarize.py` relabels them `oom` (same runs, stderr kept in `runs/`). (2) The "tail" slope (three largest finished sizes) is post hoc and exploratory. (3) `check.py`'s summary line and a small `compare` bug were fixed after the runs; the timed path (`run_one.py`, `driver.py`) is unchanged.

## What the figure shows
`results/scaling_time.{png,pdf}`: time (load + infer, in process, imports excluded) against uncertain tuples loaded. `results/scaling_memory.{png,pdf}`: peak resident set.

1. **NeuroLang's lifted plans answered all six safe queries at every size up to 10^6 rows, with the lifted solver (`dalvi_suciu_lift`) answering each; none was refused.** Time at 10^6 rows (about 1.0 to 1.1 million uncertain tuples): 7.8 s (S3, S4) to 9.4 s (S5), and 600 to 640 MB. The tail slope is 0.61 to 0.78 (sub-linear: a fixed 0.5 to 1.5 s planning cost, which is why the slope over all sizes from 1000 is 0.25 to 0.37, is still a large part of the time at 10^5); growth from 10^5 to 10^6 is a factor 4 to 6 for a factor 10 in data.
2. **ProbLog is linear on the shapes where each answer's formula is easy, and fails on the others.** On S1 and S4 (plain existence over rows and a union with a shared table) ProbLog's slope is 1.0 and it reaches 10^6 rows, in 340 s and 600 s against NeuroLang's 7.9 s and 7.8 s, 40 to 75 times slower; the time goes to grounding (130 and 160 s), SDD compilation (75 and 290 s) and loading the 10^6 facts (120 s). **On these two shapes ProbLog matches NeuroLang's growth rate, not its constant.** On the join (S2) it reaches 10^5 rows (190 s) and times out at 3.2 x 10^5; on the shared-variable conjunction (S3) its slope is about 1.9 and it reaches 31623 rows (960 s), timing out at 10^5; on the conditional (S5) it runs out of memory at 1000 rows (49 s at 316); on the many-answers shape (S6) it runs out of memory at 10^4 rows (30 GB, one SDD manager for 3000 answers). NeuroLang is faster than ProbLog beyond roughly 1000 tuples on S3, S5, S6, 3000 on S1, S2 and S4; below that ProbLog is faster (its fixed cost is 0.04 to 0.1 s against 0.5 to 1.5 s).
3. **Scallop's exact mode fails earliest.** It finishes S1 and S6 at 1000 rows (S1 takes 490 s: the DNF of 1000 proofs), S2 at 3162, and runs out of memory at 100 rows on S3, S4, S5, U1, U2 (a single 2 GB allocation already at k = 30 on S3 at n = 100; k = 10 is fine, a side test on the login node). It never beat NeuroLang or ProbLog at any size where it finished, except below 300 tuples where everything takes under a second.
4. **Scallop's approximate top-3 mode is fast and wrong.** It is linear (slope 0.9 to 1.05), 17 to 27 s at 10^6 rows, faster than NeuroLang below 10^5 rows, about equal at 10^5 and 2 to 3 times slower at 10^6. Its answers differ from the exact ones by 6% (S5) and 58% to 100% (S1 to S4, relative error) at the sizes where it can be compared, and by 1% to 21% on S6 (a sum of per-gene answers, each of constant lineage). The panel is to be read as the cost of an approximation, not as an exact competitor.
5. **Unsafe queries (U1, U2): no system scales exactly, and NeuroLang's fallback is not better than ProbLog's.** NeuroLang's default stack falls to model counting (`weighted_model_counting`; the lifted solvers refuse): U1 runs out of memory at n = 100 (668 uncertain tuples; pysdd `calloc failed` after 10 min, 30 GB), U2 finishes at 100 and 316 (14 s, 1 s) and times out at 1000. ProbLog finishes U1 at 100 and 316 (1.4 s, 0.9 s) and U2 at 100 and 316 (0.2 s), and runs out of memory at 1000 rows on both. Scallop exact fails at 100. A side probe (`wmc_minimize_probe.py`, nothing in NeuroLang modified) forcing SDD minimisation in NeuroLang's manager did not rescue U1 at n = 100 (probe results below). So the claim "ProbLog grows faster than NeuroLang" is **not** supported for #P-hard queries; there NeuroLang's model counter is the weaker of the two on U1 and comparable on U2. This is a property of the model-counting fallback, not of lifting, and not a wrong answer.

## What the figure does not show
- Not every safe query is a win: on S1 and S4 ProbLog is linear too, and it is faster than NeuroLang below a few thousand tuples (fixed planning cost).
- One synthetic family: tuple-independent tables drawn from the real histograms, probabilities scaled by `min(1, 10/rows)` so that answers stay inside (0, 1); the fan-outs are the real ones, but the data are not real, and `dataset_reliable` has 28 rows at every size. U1 and U2 are hard in theory; the instances have low treewidth parts, so a failure at n = 1000 is about these instances.
- Timeouts and OOM are single observations (early stop) at a 30 min / 32 GiB cap. Different caps move the failure sizes, not the order.
- ProbLog and Scallop are run in the documented default and in a Python-driven way; a tuned ProbLog (other compilation, per-answer compilation for S6, evidence-aware grounding) or hand-written Scallop programs could do better on S5 and S6. No system was tuned. Scallop's S5 uses a ratio of two relations because it has no conditioning; ProbLog's and Scallop's S6 sum the per-answer probabilities in Python.
- The slopes of 1000 or more rows mix the fixed cost and the growth: read the table, not only the number. The slope over wall time (imports included) is in the slope table; it is lower for NeuroLang (a 2 s start and imports) and 0.9 to 1.8 for ProbLog.
- Timings share nodes with other chains and other users' jobs.

## Correctness
- **Possible worlds, 12 micro instances x 8 queries** (at most 18 uncertain rows per query, 2^m worlds, semantics in plain Python, `results/correctness_micro.json`): NeuroLang, ProbLog and Scallop exact equal the enumeration to within 7e-14 on every non-degenerate case (S1 12/12, S2 12/12, S3 11/11, S4 12/12, S5 10/10, S6 12/12, U1 12/12, U2 11/11; 4 degenerate cases excluded: P(B) = 0 in 2 of S5, no answer in 1 of S3 and 1 of U2). Scallop top-3 is exact in only 4, 8, 3, 4, 2, 10, 5, 4 of those cases, in the order above.
- **Closed forms and between systems at every size** (`results/agree.json`, 69 (query, size) cells): 101 comparisons of an exact system with the closed form of S1 to S6 and 59 pairwise comparisons between exact systems; largest difference 9.0e-12 absolute (1.5e-11 relative, accumulation over 10^6 terms), tolerance 1e-9. **No disagreement among the three exact modes anywhere; no NeuroLang answer was wrong, so no engine bug was found and no NeuroLang pull request was opened.**
- ProbLog and Scallop answers matched NeuroLang wherever they finished. For U1, U2 there is no closed form; the systems agree at the sizes where two finish (100, 316) and with the enumeration at micro size.

## Results
### Time, load + infer (s), median of 3; T/O timeout, OOM out of memory, · not run (early stop)

**S1** (uncertain tuples loaded: 100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 0.55 | 0.57 | 0.54 | 0.57 | 0.70 | 0.82 | 1.32 | 2.91 | 7.90 |
| ProbLog | 0.04 | 0.11 | 0.29 | 0.90 | 3.06 | 9.72 | 32 | 109 | 338 |
| Scallop exact | 0.03 | 0.90 | 481 | OOM | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.02 | 0.03 | 0.03 | 0.06 | 0.14 | 0.40 | 1.33 | 4.18 | 14 |

**S2** (uncertain tuples loaded: 100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 0.68 | 0.67 | 0.74 | 0.77 | 0.80 | 1.00 | 1.53 | 3.20 | 8.38 |
| ProbLog | 0.06 | 0.11 | 0.30 | 1.12 | 3.70 | 22 | 193 | T/O | · |
| Scallop exact | 0.04 | 0.05 | 1.79 | 175 | OOM | · | · | · | · |
| Scallop top-3 (approx.) | 0.04 | 0.04 | 0.05 | 0.08 | 0.18 | 0.54 | 1.87 | 6.36 | 21 |

**S3** (uncertain tuples loaded: 128, 344, 1028, 3190, 10028, 31651, 100028, 316256, 1000028)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 0.67 | 0.69 | 0.75 | 0.76 | 0.80 | 0.96 | 1.40 | 2.92 | 7.82 |
| ProbLog | 0.10 | 0.22 | 1.24 | 9.24 | 87 | 879 | T/O | · | · |
| Scallop exact | OOM | · | · | · | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.03 | 0.03 | 0.04 | 0.07 | 0.16 | 0.49 | 1.61 | 5.09 | 17 |

**S4** (uncertain tuples loaded: 128, 344, 1028, 3190, 10028, 31651, 100028, 316256, 1000028)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 1.03 | 1.02 | 0.98 | 1.03 | 1.06 | 1.18 | 1.66 | 3.09 | 7.82 |
| ProbLog | 0.08 | 0.18 | 0.39 | 1.27 | 4.01 | 14 | 52 | 178 | 602 |
| Scallop exact | OOM | · | · | · | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.06 | 0.06 | 0.06 | 0.08 | 0.17 | 0.48 | 1.55 | 4.95 | 17 |

**S5** (uncertain tuples loaded: 128, 344, 1028, 3190, 10028, 31651, 100028, 316256, 1000028)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 1.48 | 1.52 | 1.49 | 1.49 | 1.53 | 1.60 | 2.30 | 4.08 | 9.38 |
| ProbLog | 0.10 | 49 | OOM | · | · | · | · | · | · |
| Scallop exact | OOM | · | · | · | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.05 | 0.05 | 0.06 | 0.09 | 0.19 | 0.53 | 1.73 | 5.55 | 19 |

**S6** (uncertain tuples loaded: 128, 344, 1028, 3190, 10028, 31651, 100028, 316256, 1000028)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 0.65 | 0.66 | 0.64 | 0.73 | 0.78 | 0.95 | 1.36 | 2.95 | 7.92 |
| ProbLog | 0.06 | 0.26 | 5.17 | 135 | OOM | · | · | · | · |
| Scallop exact | 0.03 | 316 | 458 | OOM | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.03 | 0.04 | 0.05 | 0.09 | 0.22 | 0.66 | 2.12 | 7.03 | 23 |

**U1** (uncertain tuples loaded: 668, 1856, 6703, 21185, 67223, 213477, 675333, 2135287, 6752880)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | OOM | · | · | · | · | · | · | · | · |
| ProbLog | 1.44 | 0.91 | OOM | · | · | · | · | · | · |
| Scallop exact | OOM | · | · | · | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.06 | 0.07 | 1.68 | 17 | 200 | OOM | · | · | · |

**U2** (uncertain tuples loaded: 504, 1361, 4923, 15528, 49219, 156613, 495661, 1567684, 4958627)

| System | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 |
|---|---|---|---|---|---|---|---|---|---|
| NeuroLang | 14 | 1.00 | T/O | · | · | · | · | · | · |
| ProbLog | 0.18 | 0.25 | OOM | · | · | · | · | · | · |
| Scallop exact | OOM | · | · | · | · | · | · | · | · |
| Scallop top-3 (approx.) | 0.06 | 0.06 | 0.12 | 0.28 | 0.89 | 3.07 | 10 | 32 | 115 |

### Largest n finished (all 3 repeats) and what ended the chain

| Query | NeuroLang | ProbLog | Scallop exact | Scallop top-3 (approx.) |
|---|---|---|---|---|
| S1 | 1000000 (all sizes) | 1000000 (all sizes) | 1000 (oom at 3162) | 1000000 (all sizes) |
| S2 | 1000000 (all sizes) | 100000 (timeout at 316228) | 3162 (oom at 10000) | 1000000 (all sizes) |
| S3 | 1000000 (all sizes) | 31623 (timeout at 100000) | none (oom at 100) | 1000000 (all sizes) |
| S4 | 1000000 (all sizes) | 1000000 (all sizes) | none (oom at 100) | 1000000 (all sizes) |
| S5 | 1000000 (all sizes) | 316 (oom at 1000) | none (oom at 100) | 1000000 (all sizes) |
| S6 | 1000000 (all sizes) | 3162 (oom at 10000) | 1000 (oom at 3162) | 1000000 (all sizes) |
| U1 | none (oom at 100) | 316 (oom at 1000) | none (oom at 100) | 10000 (oom at 31623) |
| U2 | 316 (timeout at 1000) | 316 (oom at 1000) | none (oom at 100) | 1000000 (all sizes) |

### Slopes (log-log, load + infer; all = sizes n >= 1000, tail = three largest ok sizes)

| Query | System | points | slope (all) | slope (tail, post hoc) | slope of process wall (all) |
|---|---|---|---|---|---|
| S1 | NeuroLang | 7 | 0.37 | 0.78 | 0.18 |
| S2 | NeuroLang | 7 | 0.33 | 0.74 | 0.17 |
| S3 | NeuroLang | 7 | 0.32 | 0.75 | 0.16 |
| S4 | NeuroLang | 7 | 0.28 | 0.67 | 0.15 |
| S5 | NeuroLang | 7 | 0.25 | 0.61 | 0.15 |
| S6 | NeuroLang | 7 | 0.34 | 0.76 | 0.17 |
| S1 | ProbLog | 7 | 1.03 | 1.02 | 0.86 |
| S2 | ProbLog | 5 | 1.38 | 1.72 | 1.10 |
| S3 | ProbLog | 4 | 1.92 | 1.99 | 1.80 |
| S4 | ProbLog | 7 | 1.07 | 1.06 | 0.95 |
| S1 | Scallop top-3 (approx.) | 7 | 0.90 | 1.02 | 0.42 |
| S2 | Scallop top-3 (approx.) | 7 | 0.91 | 1.06 | 0.48 |
| S3 | Scallop top-3 (approx.) | 7 | 0.90 | 1.03 | 0.46 |
| S4 | Scallop top-3 (approx.) | 7 | 0.86 | 1.04 | 0.45 |
| S5 | Scallop top-3 (approx.) | 7 | 0.87 | 1.05 | 0.47 |
| S6 | Scallop top-3 (approx.) | 7 | 0.92 | 1.04 | 0.50 |
| U1 | Scallop top-3 (approx.) | 3 | 2.07 | 2.07 | 1.92 |
| U2 | Scallop top-3 (approx.) | 7 | 1.01 | 1.05 | 0.73 |

### Peak memory at the largest size finished (MB)

| Query | NeuroLang | ProbLog | Scallop exact | Scallop top-3 |
|---|---|---|---|---|
| S1 | 617 (n=1000000) | 8252 (n=1000000) | 20906 (n=1000) | 1519 (n=1000000) |
| S2 | 639 (n=1000000) | 708 (n=100000) | 10168 (n=3162) | 2306 (n=1000000) |
| S3 | 617 (n=1000000) | 29178 (n=31623) | · | 1916 (n=1000000) |
| S4 | 619 (n=1000000) | 26227 (n=1000000) | · | 1894 (n=1000000) |
| S5 | 616 (n=1000000) | 2695 (n=316) | · | 1933 (n=1000000) |
| S6 | 616 (n=1000000) | 8734 (n=3162) | 15496 (n=1000) | 2163 (n=1000000) |
| U1 | · | 144 (n=316) | · | 14412 (n=10000) |
| U2 | 388 (n=316) | 229 (n=316) | · | 11002 (n=1000000) |

## Side probe: SDD minimisation in NeuroLang's model counting (not part of the benchmark)
`wmc_minimize_probe.py` (job 994867, nothing in NeuroLang modified on disk) ran NeuroLang on U1 with `auto_gc_and_minimize=True` in the SDD manager: at n = 100 it failed the same way (`calloc failed in resize_sdd_node_hash` after about 10 min); larger n and U2 were cancelled. So minimisation alone does not explain why NeuroLang's model counter runs out of memory where ProbLog's does not (possibly ProbLog's grounding and variable order differ; not checked); the cause was not investigated further. This is a performance limit of the fallback, noted for the maintainers; it is not a wrong answer and was not changed for the benchmark.

## Reproduce
`build_degrees.py` (once), `gen_data.py OUT`, `sbatch run_all.sbatch`-style array over (system, query) running `driver.py`, `summarize.py`, `check.py micro|agree`, `plot.py`. The Slurm scripts used are in `slurm/`.
