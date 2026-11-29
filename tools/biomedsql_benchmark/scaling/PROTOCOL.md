# Scaling of exact probabilistic query answering: NeuroLang lifted inference against ProbLog and Scallop (written before any timed run; timestamp in `PROTOCOL.at`)

**Claim under test.** For safe (liftable) probabilistic queries NeuroLang computes exact probabilities with lifted plans whose cost is polynomial
in the data. ProbLog (grounding, then knowledge compilation) and Scallop (provenance semirings) grow faster or fail as the data grows. For unsafe
(#P-hard) queries no system is expected to scale exactly. Anything that contradicts the claim is reported as such.

Before this protocol was written: the systems were installed, the generator and the harness were debugged on micro instances (at most 20
uncertain rows) and on `n = 100` and `n = 1000` of a throw-away data set, to check that each system parses and answers each query. No timing was
used to choose queries, sizes or data. The throw-away data is deleted.

## Systems and modes (Margaret, Python 3.12.13, one venv)
| System | Version | Exact mode | How data is loaded |
|---|---|---|---|
| NeuroLang | monorepo `upstream/master` at `2658dd89d3d79b448137a1a6e57837da387fb42b` (`0.0.0+g2658dd8`) | lifted: `small_dichotomy_theorem_based_solver`, then `dalvi_suciu_lift`, no model counting (a refusal is an error, which would refute the claim for that query). Unsafe queries: the default stack, lifted then `weighted_model_counting` (SDD through `pysdd` 1.0.7). The solver that answered is recorded | `add_probabilistic_facts_from_tuples` / `add_tuple_set` from the CSV read with pandas |
| ProbLog | 2.3.0 (pip) | grounding then SDD compilation (`pysdd` 1.0.7; `get_evaluatable()` returns the SDD evaluator, recorded in every run) then evaluation, the default of the `problog` command | the program text `p::r("a","b").` read from a file written beforehand, parsed by `PrologString`, `DefaultEngine.prepare` |
| Scallop, exact | `scallopy` 0.2.5, built from `scallop-lang/scallop` at `668bfb6d45ce302fd4ffa7f29916baf3c7ce36ef` with rustc nightly 1.102.0 (2026-11-28) and maturin 1.16; the PyPI wheel exists only for macOS arm64, cp39 | `topkproofs` with `k = 10^9`: the source (`core/src/runtime/provenance/probabilistic/top_k_proofs.rs`, `common/dnf_context.rs`, `common/as_boolean_formula.rs`) keeps a DNF of proofs, truncated to the k most probable, and recovers the probability by weighted model counting on an SDD. With k at least the number of proofs nothing is dropped, so the result is exact. Verified on a micro instance with shared facts against hand computation (k = 3 gives 0.7322, k = 10^9 gives 0.75692, the exact value), and on all micro instances against possible worlds. `addmultprob` and `minmaxprob` are not exact on shared facts | `ScallopContext.add_relation` / `add_facts` from the pandas CSV (deterministic relations `non_probabilistic=True`) |
| Scallop, top-k | the same | `topkproofs`, `k = 3`, Scallop's default top-k proofs mode. **Approximate; labelled so everywhere** | the same |

Hardware: Slurm partition `normal`, nodes `marg002`–`marg012` (Intel Xeon E5-2695 v3 @ 2.30 GHz, 56 logical CPUs, 503 GB, AlmaLinux 10.2); one run
= one process, 1 CPU (`-c 1`), `--mem 40G` for the job, 32 GiB cap per run inside it (`RLIMIT_AS`). The nodes are shared with other users and the
chains below run concurrently (at most 8 at once), so timings carry neighbour noise; 3 repeats show it. `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `RAYON_NUM_THREADS` = 1 for every system. Code: this folder at the commit recorded in `RESULTS.md`.

## Data (`gen_data.py`, `degrees.json`, fixed seeds, same files for every system)
Tuple-independent tables with the schema of `../probquery`, drawn from the histograms of the real tables (`build_degrees.py` writes `degrees.json`;
the generator does not need the real data). Scale parameter `n` = rows of `test_evidence`; the sizes are
**n = 100, 316, 1000, 3162, 10^4, 31623, 10^5, 316228, 10^6** (seed 1000 + index; the `snp_causal` table has about 3.96 n rows).
- `test_evidence(dataset, gene, disease, prob)`: rows per gene, (dataset, disease) pairs and probability bins (0.0874, 0.8172, 1.0) as in the real table.
- `dataset_reliable(dataset, prob)`, `dataset_organ(dataset, organ)`: the real 28 rows, at every size.
- `snp_causal(snp, gene, disease, prob)`: rows per gene, diseases (AD, PD), bins (0.1, 0.5), and snp sharing between genes as in the real table.
- `drug_target(drug, gene)`: drugs = 0.346 genes, targets per drug and target popularity as in the real table, targets among the genes of `test_evidence` (in the real data only 4% of target genes have an evidence row, so a join would be nearly empty).
- `snp_flag(snp, prob)`, `gene_marker(gene, prob)`: unary tables of the classic #P-hard query, probability 0.5, one row per snp / per gene of `snp_causal`.
- **Probabilities of `test_evidence` and `snp_causal` are multiplied by `min(1, 10 / rows)`** so that the expected number of true rows stays about 3 at every size and the answers stay inside (0, 1); unscaled, any existence query over 10^5 rows is 1.0 in floating point and an agreement test would be vacuous. The scaling is the same for all systems.
- Micro instances (`micro1` … `micro12`): 8 `test_evidence` rows over 4 datasets (2 brain, 1 blood, 1 liver), AD and PD only, 5 or 6 `snp_causal` rows, real bins (no scaling), at most 18 uncertain rows per query.

The x axis of every plot is the number of **uncertain tuples the query loads** (rows of its uncertain tables; the deterministic tables load too).

## Queries (fixed; each in the three languages in `queries.py`)
Constants: `'AD'`, `'PD'`, `'brain'`. Atoms: `te` = `test_evidence`, `R` = `dataset_reliable`, `O` = `dataset_organ`, `T` = `drug_target`, `C` = `snp_causal`.

| Id | Shape (probquery level) | Query | Tables |
|---|---|---|---|
| S1 | existence over rows (P2), 6 answers | `ans(s) :- te(d, g, s)`: probability that a disease has some evidence row | te |
| S2 | existence through a join with a deterministic table (P3) | `ans :- T(x, g), te(d, g, 'AD')` | te, T |
| S3 | shared variable (P4) | `ans :- R(d), te(d, g1, 'AD'), te(d, g2, 'PD')` | te, R |
| S4 | union sharing tuples (P5) | `ans :- te(d, g, 'AD'), O(d, 'brain')` ∨ `ans :- te(d, g, 'AD'), R(d)` | te, R, O |
| S5 | conditional (P6) | P( ∃ te(d,g,'AD') ∧ R(d) \| ∃ te(d2,g2,'AD') ∧ O(d2,'brain') ). NeuroLang `//`; ProbLog `evidence`; Scallop has no conditioning: `a_and_b = a(), b()` and the ratio of two relations | te, R, O |
| S6 | expected count (P7) | Σ over genes g of P(∃d te(d,g,'AD') ∧ R(d)): per-gene probabilities, summed. NeuroLang `AGGREGATE sum`; ProbLog and Scallop return the per-gene answers and the sum is taken in Python (neither has a probabilistic sum in its exact mode) | te, R |
| U1 | **unsafe**: `R(x), S(x,y), T(y)` | `ans :- snp_flag(s), C(s, g, 'AD'), gene_marker(g)` | snp_flag, C, gene_marker |
| U2 | **unsafe**: non-hierarchical (the atoms of `d` are {R, te}, those of `g` {te, C}: neither contains the other) | `ans :- R(d), te(d, g, 'AD'), C(s, g, 'AD')` | R, te, C |

S1–S6 are safe (hierarchical, or unions and conditionals of them that the lifted solvers answer; the micro runs check that NeuroLang's lifted
solvers answer them). The lineage of every answer of S2–S5 grows with `n` (a Boolean query over the whole table), which is what separates lifted plans
from grounding; S1 has 6 answers with lineage growing in `n`; S6 has about `n/3.5` answers each of constant-size lineage (a many-small-answers shape,
where grounding is expected to be linear too). The probquery point queries (constants for every variable) are not used: their lineage does not grow with
the data.

## Measurement
- **One process per run** (`run_one.py`, started by `driver.py`), 3 repeats of every (system, query, size), in increasing size.
- **Time.** Process wall time (interpreter start and imports included), and inside the process, `time.perf_counter` for the phases, library imports excluded:
  `load` (data into the system, as in the table above) and `infer` (everything after it; for ProbLog split into `ground`, `compile`, `evaluate`).
  **The primary time is `load + infer`**; the median of the repeats is plotted. Process wall time is reported next to it.
- **Memory.** Peak resident set of the process (`wait4`'s `ru_maxrss`).
- **Limits.** 30 min wall per run (killed: `timeout`), 32 GiB address space (`MemoryError`, allocation failure or kill: `oom`); any other failure is `error` with the tail of stderr (a `RecursionError` is an error, not a timeout). A timeout, out-of-memory or error is a data point.
- **Early stop.** When the first repeat of a size is not `ok`, the other repeats and all larger sizes of that (system, query) are **not run**, and the plot marks the cell with the status. Timeouts are therefore single observations.
- **Slopes.** Least-squares slope of log(time) on log(uncertain tuples loaded), over the sizes with `n >= 1000` where all repeats are `ok`, on the median of `load + infer`; reported only with at least 3 such points. (Below `n = 1000` the time is a floor of start-up costs.) The slope of the process wall time is reported as well. A slope near 1 is linear.

## Correctness
1. **Possible worlds, micro instances.** For each of the 12 micro instances and each query, all 2^m possible worlds of the m ≤ 20 uncertain rows the query reads are enumerated and the query's semantics evaluated in plain Python on each world (`queries.py`, `check.py`, independent of every system). The three exact modes must equal it to 1e-9 (absolute or relative); Scallop top-k is compared and reported. Instances where the brute-force answer is 0 or undefined (P(B) = 0 in S5) are reported as degenerate, not counted.
2. **Closed forms at every size.** S1–S6 are read-once or independent across datasets/genes; their closed forms (numpy) are computed at every size and compared with every system that finished. (`check.py agree`.)
3. **Between systems.** At every size where two or more exact modes finish, their answers must agree to 1e-9 (absolute or relative). U1 and U2 have no closed form; the systems are compared with each other and with the enumeration at micro size.
4. **A disagreement is a finding.** If NeuroLang is wrong it is an engine bug, fixed at the root with a brute-force test in a separate pull request on master; it is not hidden. If ProbLog or Scallop is wrong, it is reported with the instance.

## Output
`plot.py`: one panel per query, `load + infer` against uncertain tuples loaded, log-log, a line per system, timeouts/ooms/errors marked, slopes in the legend; a memory figure; PNG and PDF in `results/`. `RESULTS.md`: setup, versions, node, tables of times, slopes, largest size finished, correctness, and what the figure does and does not show, saying plainly where ProbLog or Scallop matches NeuroLang.
