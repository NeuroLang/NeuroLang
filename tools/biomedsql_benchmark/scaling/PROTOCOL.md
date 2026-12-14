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


---

# Amendment 1 (written before any new timed run; timestamp in `PROTOCOL.amend1.at`)

**Why.** The first run (kept in `RESULTS.md`, section "Superseded: first run") had seven problems: up to 8 runs shared a node, so timings were
noisy; a timeout or out-of-memory was a single observation; ProbLog and Scallop were not tuned; the "three largest sizes" slope was chosen after
seeing the data; the deterministic tables did not grow with `n` (`dataset_reliable` stayed at 28 rows), so S3 to S6 saw a fixed number of
datasets; the figure printed slope labels over the curves; Scallop top-3's error was reported only in the text. This amendment fixes the repairs
before the new runs. Everything not mentioned here is as in the protocol above. Nothing in this amendment was chosen after a timing of the new
generator or the new harness; the harness, generator and micro instances were smoke-tested for "parses and answers" and for the closed forms
being inside (0, 1), with no timing used.

## (a) Node use
Every timed run, including the dev runs of (c), is a Slurm array task with `--exclusive --mem=0`, so one run (one chain) has a node alone. Node
type: **Intel Xeon E5-2695 v3 @ 2.30 GHz, 56 logical CPUs, 503 GB, AlmaLinux 10.2**: the nodes `marg002`–`marg012` and `marg021` of partition
`normal` (the most available type, 12 nodes; the other nodes have 128 to 257 GB). The array limit is `%12`, not more than the nodes. The node name,
its CPU model, its 1-minute load before each run, the Slurm job and the versions are recorded in every run file. A run is one process, 1 thread
per library. **Statistic: the median of 3 repeats of `load + infer`, with the min and max shown.** The 3 repeats of a chain are consecutive on the
same node; different chains can run on different nodes of the type (node-to-node differences are not controlled, only reported).

## (b) Failure repeats and double-cap runs
Standard caps: 30 min wall, 32 GiB address space (unchanged). A size where the first repeat is not `ok` is the **failing size** of the chain:
the 3 repeats are completed there (so a timeout or out-of-memory is 3 observations; a cell with some `ok` repeats and some failures is `mixed` and
is drawn as a failure), then **one run at double the caps (2 h wall, 64 GiB address space)** is made at that size and reported separately
(`_cap2` files, a separate column, never mixed with the standard-cap cell), then the chain stops (larger sizes are not run, as before).
`calloc failed` / `malloc failed` (pysdd) are `oom` in the driver (they were relabelled after the first run).

## (c) Tuning menu, the same rule for every system, fixed now
**Option sets (the menu).** The first of each list is the default.
- **ProbLog 2.3.0**: knowledge compiler `sdd` (default; `get_evaluatable()` returns it), `fsdd` (forward SDD) and `ddnnf` (the `dsharp` binary
  shipped in `problog/bin/linux`); **S5** also with evidence propagation (`ground_all(propagate_evidence=True)`), crossed with the compilers;
  **S1 and S6** (the queries with several answers) also with one query per answer (ground, compile and evaluate `ans(c)` separately for every
  candidate answer `c`, the candidates being the values of the answer column of the data, read in `load`), crossed with the compilers.
- **Scallop exact (`topkproofs`)**: `k` in 10, 30, 100, 300, 1000, 3000, 10000 and 10^9 (the default). The **smallest k that stays exact** is
  sought (below).
- **Scallop top-3**: not tuned. `k = 3` is its definition (Scallop's default approximate mode); it is exact only by chance and is always labelled
  approximate.
- **NeuroLang**: the settings documented in `doc/performance.rst` or `config.ini` that can change speed: `[RAS] backend` (`pandas`, the default,
  or `polars`, the documented optional backend; `polars` 2.2.0 is installed in the venv, the only package added, the freeze diff is
  `results/freeze.diff`), and `[PROBABILISTIC_SOLVER] contractions` (`True` default, `False`). `check_unate` is a soundness switch, not a
  performance setting: excluded. `[CHASE]` and `[MAGIC_SETS]` settings do not apply to these queries (no recursion). The solver stack of the
  benchmark (small dichotomy, then Dalvi-Suciu lifting; for U1, U2 then model counting) is the benchmark's definition, not a menu item.
  NeuroLang gets no tuning beyond these, and the menu gives it fewer options than ProbLog.

**Eligibility.** A ProbLog or NeuroLang option set is eligible only if it equals the possible-worlds enumeration to 1e-9 on every non-degenerate
micro instance (12 instances x 8 queries; `check.py micro` runs the whole menu) and does not fail to run there. A finite Scallop `k` is not
expected to pass that check; its exactness is checked as below.

**Dev subset and rule.** Sizes **n = 10^3 and 10^4 for every query** (U1 and U2 as well; most options will fail there, and the fallback below
applies), **one run each** at the standard caps on an exclusive node, 10^4 skipped if 10^3 failed. The dev sizes are also grid sizes (the
tuning data are not held out; the choice depends on two sizes only). A dev run counts when it is `ok` and its answers agree to 1e-9 (absolute or
relative) with the closed form (S1 to S6) or, for U1 and U2 (no closed form), with the finished default run of the dev set. An option's score is
the number of dev sizes it finishes in order (0, 1 or 2) and then its `load + infer` at the largest of them.
- ProbLog, NeuroLang: best = highest count, then lowest time. **The best replaces the default only if its count is higher, or its time at the
  largest common size is at least 10% lower**; otherwise the default is the best.
- Scallop exact: the **smallest `k` with the highest count** (finished and exact at the dev sizes).
- **Fallback (every system): if no option finishes at a dev size, the default is the best.**
`tune.py select` applies this mechanically and writes `results/tuning.json` and `results/tuning.md`, committed **before the grid starts**; "best"
is never changed after the grid is seen. **Both the default and the best are run on the whole grid and both are reported** (one chain if they
coincide). Because a finite `k` exact at 10^4 can drop proofs at 10^5, **every cell of a finite-k chain is checked at every size against the closed
form / agreed exact answer to 1e-9; a cell that is not exact is `inexact`, is not counted as finished and is not drawn as an exact point.**
Deviations from the menu or the rule are reported as deviations.

## (d) Slopes: two ranges, fixed now
Least-squares slope of log(median `load + infer`) on log(uncertain tuples loaded), over (i) **all sizes with n >= 10^3**, and (ii) **all sizes with
n >= 10^5** (10^5, 316228, 10^6; three points), using the sizes where all 3 repeats are `ok` (and exact), only with at least 3 points. The slope
of the process wall time and the standard error of the slope are reported. No other range (the "three largest" slope of the first run is
dropped). Slopes are printed in `results/slopes.md` / `results/slopes.tex` and in the captions, not in the panels.

## (e) Data: the deterministic tables grow too, plus real anchors
The generator changes (`gen_data.py`): `dataset_reliable` and `dataset_organ` get one row per dataset, and the number of datasets grows with `n`
at the real ratio (28 datasets per 5979 evidence rows: `round(28 n / 5979)`), at least **4** (the micro instances' count; below `n = 1000` the
floor applies, and the evidence rows can then be fewer than `n`, because a gene has each (dataset, disease) at most once). A dataset is a copy of
one of the real 28 (a fixed shuffled order, so that the first four cover brain, blood and liver), with that dataset's reliability, organ and
(dataset, disease) frequencies. `drug_target`, `snp_flag`, `gene_marker` already scaled with the genes / snps. The probability scaling
`min(1, 10 / rows)` and all fixed seeds are as before. Before the dev runs the closed forms of S1 to S6 were computed (untimed) at every size
to check that no answer is 0, 1 or undefined (S3, S4, S5 included); the answers of S3 shrink with `n` (about 1/n) and stay positive.

**Real anchors** (`real/`, `realscaled/`, `gen_data.py --real`): the real tables of `../probquery/data` (`test_evidence` 5979 rows,
`dataset_reliable` 28, `dataset_organ` 28, `drug_target` 1951, `snp_causal` 23671), exported to CSV (sha256 in `RESULTS.md`), as one extra size
per query after the sweep, 3 repeats at the standard caps, no double-cap run. `real` is unmodified; **it contains 805 rows of probability 1.0 and
the existence answers saturate at 1**, so agreement and top-3 error there are weak checks and the time is the only informative measure.
`realscaled` multiplies the probabilities of `test_evidence` and `snp_causal` by `min(1, 10 / rows)` as in the synthetic sizes, so its answers
are inside (0, 1). The real data have no `snp_flag` / `gene_marker`: U1's unary tables are constructed (one row per snp / gene of the real
`snp_causal`, probability 0.5). S2's real join `drug_target` x `test_evidence` is nearly empty (4% of the target genes have an evidence row).
An anchor is run only if its number of uncertain tuples is at most that of the chain's failing size (otherwise it would run past a failure);
else it is `not run`. The real anchor is one point, not a trend.

## (f) Correctness: as before, extended to the menu
1. Possible worlds on the 12 micro instances for every menu option (the eligibility test above) and for the chosen `k`.
2. Closed forms of S1 to S6 at every size for every run that finished (default and best chains, anchors).
3. Agreement of all exact runs to 1e-9 at every (query, size); a disagreement of a non-finite-k run is a finding (engine bug => fixed at the root
   in a separate NeuroLang pull request with a brute-force test).
4. **Scallop top-3 relative error** `|approx - exact| / |exact|` against the agreed exact answer (NeuroLang's default, which agrees with the
   closed form and with ProbLog / Scallop exact where they finish) at every (query, size) where top-3 finishes: for multi-answer queries (S1 per
   disease, S6 per gene against NeuroLang's per-gene relation, cross-checked with the closed form), the median and the maximum over the answers;
   undefined where no exact system finished (U1, U2 at all but tiny sizes). Computed by `approx_error.py` from untimed in-process re-runs of
   top-3 while the data exist (the re-run answers are checked equal to the timed run's), saved in `results/approx_error.json`.

## Fairness and what favours NeuroLang
Stated in advance, repeated in `RESULTS.md`: NeuroLang answers S5 (conditioning) and S6 (sum) natively whereas ProbLog and Scallop need Python
post-processing; the safe queries are chosen to be liftable, the data scale their hierarchical structure; the safe queries have lineage that
grows with `n`, which is the case for grounding systems; NeuroLang has the smallest tuning menu. Anything that favours ProbLog or Scallop (the
fixed 0.5 to 1.5 s planning cost of NeuroLang, which dominates below 10^4 rows) is shown by the same plots.

## Figures and tables (output)
`plot.py` (vector PDF + PNG at 300 dpi, serif font, Okabe-Ito colours, exact = solid and filled, approximate = dashed and open, min-max error bars,
failures as markers on the cap line explained in a shared legend, real anchor as a distinct marker, no slope text in the panels):
Figure 1 six safe queries (double column), Figure 2 top-3 relative error (single column), Figure 3 U1 and U2 (single column), a memory figure,
`results/slopes.md`, `results/slopes.tex`, `results/captions.md`.


---

# Amendment 2: NeuroLang rerun on master `f212ec64b` (written before any timed run of it; timestamp in `PROTOCOL.amend2.at`)

**Why.** The grid of Amendment 1 ran NeuroLang at `2658dd89d`. Master is now `f212ec64bb4af514d4232fbb9c463ecce272c69f`. Between the two:
#1454 (engine fixes: a comparison in a negated existential, facts submitted one at a time, negating an empty untyped relation), #1455
(keywords from the grammar), #1448 (`EXPECT[COUNT]`), #1456 (`EXPECT` projects `_`), #1449 (`REL_RISK`), #1450 (nullary atoms in the standard
syntax), #1451, #1458 (assistant and viewer), and #1467, which caches the compiled Lark grammar of the Datalog parser in a file of the user's cache
directory (`[PARSER] grammar_cache`, default on), removing about 0.3 s from the first program a fresh process parses. Every run of this benchmark
is a fresh process, so #1467 lowers NeuroLang's fixed cost, which Amendment 1 reported as what favours ProbLog below about 10^3 tuples. This
amendment reruns NeuroLang only. Nothing in it was chosen after a timing on `f212ec64b`.

## (a) What is rerun, what is reused
- **Rerun: every NeuroLang cell.** The ten NeuroLang chains of Amendment 1 (S1 to S6, U1, U2 with the default options, and S4, S5 with the tuned
  `contractions=False`), every size 10^2 to 10^6, then the two real anchors (`real`, `realscaled`), with the same settings: the tuned choices
  of Amendment 1 (`results/tuning.json`, **not re-tuned**), the same Slurm protocol (`--exclusive --mem=0` on the same node type, one chain per
  node, array limit `%12`), the median of 3 repeats of `load + infer`, the same caps, failure repeats and one double-cap run at a failing size,
  the same early stop and the same anchor rule.
- **Reused unchanged: every ProbLog and Scallop cell** (exact, tuned and top-3), including their double-cap runs. Their versions (ProbLog 2.3.0,
  pysdd 1.0.7, scallopy 0.2.5 at `668bfb6d`) and their data are fixed; nothing they run changed.
- **Superseded, kept:** the NeuroLang runs at `2658dd89d` move to `results/runs_2658dd8/` with their own summary, and their curve is drawn in
  the figures as superseded (thin, dotted) next to the new one.

## (b) Environment
A new copy of master `f212ec64b` (`git archive`, no `.git`, `SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+gf212ec64b`) with its own venv built as the
one of Amendment 1: `uv sync` on the `uv.lock` of the first copy, then the same extra packages at the versions of `freeze_after.txt`
(polars 2.2.0, problog, pysdd). Its `pip freeze` is compared with the old one; **only the editable NeuroLang paths may differ** (scallopy is
not installed: NeuroLang runs do not import it). Any other difference is reported as a deviation.

## (c) Grammar cache: warm, as a user's would be
A user runs queries with the cache of #1467 already written by their first query. Each chain task therefore uses a **fresh cache directory on
the node's local disk** (`XDG_CACHE_HOME=/tmp/nl_grammar_<job>_<task>`, so the file is `.../neurolang/datalog_grammar.lark`, created by
NeuroLang with mode 0700; a directory others can write would switch the cache off silently, so the task checks the file exists before the timed
runs and aborts otherwise), then:
1. **one cold-cache run**: the first process of the task, the chain's query at n = 10^2, one repeat, which compiles the grammar and writes the
   file. It is timed like any run and written to `results/runs_cold/`, apart from the grid (it is not a fourth repeat and enters no median or
   slope). Done for the eight default chains, one per query; the two tuned chains get an untimed warm-up process instead;
2. the grid of the chain, every run loading the file written in 1 (warm).
Every run file records `grammar_cache` = `cold` or `warm`. **The effect of #1467 is read from cold against warm at n = 10^2 on the same node**
(same task), not from old against new runs, which differ in node and day.

## (d) Data
Regenerated with `gen_data.py` (same seeds, same `degrees.json`, same real CSVs) **with the venv of Amendment 1** (numpy 2.5.5, pandas 3.1.1),
so that the generator's environment is the one that made the grid's data. Checks: the row counts per table and size equal those logged by the
generation job of Amendment 1 (`logs/gen_994980.out`), and so do the sha256 prefixes of the real CSVs printed there. Full sha256 of every
generated file are recorded this time (`results/data_sha256.txt`). The synthetic files of Amendment 1 were deleted and their hashes were not
recorded, so byte identity cannot be proven directly; the indirect proof is (e) 2: the reused ProbLog and Scallop answers must equal the closed
forms recomputed on the new data, to 1e-9, at every cell.

## (e) Correctness, as in Amendment 1 (f)
1. Possible worlds on the 12 micro instances for the NeuroLang menu (default, `backend=polars`, `contractions=False`) at `f212ec64b`, **run
   before the grid is submitted** (`check.py micro DATA OUT neurolang`).
2. `check.py agree` on all runs (new NeuroLang, reused ProbLog and Scallop) and the regenerated data: closed forms of S1 to S6 at every size,
   pairwise agreement of the exact runs to 1e-9.
3. **New against old, per cell**: status, answers (to 1e-9) and the solver that answered (`info.solver`), for every NeuroLang cell of the
   two grids. A NeuroLang answer that changes, or a cell that fails now and finished before (or a different solver), is an engine regression of
   the merged stack: it is fixed at the root, with a brute-force test, in a separate pull request on master, and reported.
4. Top-3 error (`approx_error.json`): its reference is NeuroLang's default answer. If 3 shows every new NeuroLang answer equal to the old one
   to 1e-9, the file is reused; otherwise it is recomputed.

## (f) Reported
New NeuroLang times, slopes (the two ranges of Amendment 1 (d)), largest size finished, memory; the **floor**, defined now as the median
`load + infer` of a chain at n <= 10^3 (the three sizes 10^2, 316, 10^3), before (`2658dd89d`) and after (`f212ec64b`), and the cold-cache
time at 10^2; per query, the largest size at which default ProbLog is faster than NeuroLang (from the tables), before and after. Figures and
tables regenerated with the conventions of `plot.py`; Figure 2's y range set to the data (presentation only); a table of every double-cap run
in `tables.md`.


---

# Amendment 3: ProvSQL, a probabilistic SQL, on the same grid (written before any timed run of it; timestamp in `PROTOCOL.amend3.at`)

**Why.** The article argues that NeuroLang's advantage at scale comes from lifted inference. ProvSQL
(<https://github.com/PierreSenellart/provsql>) is a maintained probabilistic SQL, a PostgreSQL extension that records each answer's
provenance as a circuit and computes its probability. Reviewers will ask for it. This amendment adds it as a fifth system; nothing of
Amendments 1 and 2 is rerun or changed (their runs, tables and figures stay as they are; ProvSQL's results go to `results/provsql/`).

**The premise, checked against the version built.** The request that led to this amendment describes ProvSQL from its authors' ICDE 2026
paper (Sen, Maniu, Senellart, arXiv:2504.12058, Sec. V-D and VI-E): read-once or tree-decomposition (width <= 10) evaluation in linear
time, otherwise an external knowledge compiler (d4), and **no safe (lifted) plans**. The documentation of the release built here (1.14.0,
2026-11-17; `doc/source/user/probabilities.rst`, section "When is exact evaluation tractable?", and `CHANGELOG.md` 1.6.0 to 1.14.0) says
otherwise for this version: (i) an *inversion-free* certifier (Jha & Suciu, ICDT 2011) for hierarchical UCQs over tuple-independent tables,
self-joins allowed, **on by default** (`provsql.inversion_free`), whose route the default chooser takes in linear time; (ii) a *safe-query
rewriter* for self-join-free hierarchical CQs (Dalvi & Suciu), FD-aware, behind the provenance class `provsql.provenance = 'boolean'`
(default `'semiring'`), with a *Möbius-inversion* route for safe UCQs and a *joint-width* compiler that evaluates some #P-hard UCQs exactly
(e.g. `R(x), S(x, y), T(y)`) when the data have low joint treewidth; (iii) splitting a lineage into independent parts (`provsql.idp_fold`,
default `auto`) and a cache of compiled d-DNNFs. So the system benchmarked is **not** the one the paper describes: it implements safe
plans, partly by default. We build the latest release anyway (an older one would be chosen to make the prediction hold) and record it.

## (a) System and versions (Margaret, user space, from source; no root, no container)
- **PostgreSQL 18.7** (`postgresql-18.7.tar.bz2`, sha256 `441dfae4...0411bfd`, the latest 18.x; ProvSQL's CI tests 11 to 18), configured
  `--without-icu --without-readline --with-uuid=e2fs`, contrib `uuid-ossp`; GCC 15.2.0.
- **ProvSQL 1.14.0**, tag `v1.14.0`, commit `d69107ceae0a40a3070d80447461a9102cecaf92`, built with PGXS against Boost 1.90.0 (the
  cluster's module; `boost_serialization`).
- **d4** from `github.com/crillab/d4` (the compiler ProvSQL's Dockerfile builds and names `d4`), commit `333370cc1e843dd0749c1efe88516e72b5239174`
  (2023-05-17; the repository has no tag or version string), with GMP 6.3.0 built in user space (the nodes have no GMP headers); on the
  server's tool search path (`provsql.tool_search_path`).
- Client: Python 3.12.13, psycopg 3.3.9 (binary), numpy 2.5.5, pandas 3.1.1, venv `/scratch/dwasserm/nl_provsql/venv`.
- Build script `provsql/build.sbatch` (log in `results/provsql/`); every run records `version()` and `provsql.build_id()`.

**Function names, verified in the 1.14.0 documentation** (`tutorial.rst`, `probabilities.rst`, `conditioning.rst`, `configuration.rst`):
`add_provenance(regclass)` (adds the `provsql` token column), `provenance()` (the token of the current output row), `set_prob(token,
p)`, `get_prob(token)`, `probability_evaluate(token[, method[, arguments]])` (methods include `'independent'`, `'inversion-free'`,
`'tree-decomposition'`, `'compilation'` with tool `'d4'`, `'possible-worlds'`, `'monte-carlo'`; no method = the exact guarantee and the
cost-based chooser), `expected(aggregate[, condition])` for `COUNT`, `SUM`, `MIN`, `MAX`, `AVG` (exact for `AVG` over tuple-independent
rows and for aggregates of at most 20 tuples, otherwise Monte Carlo at `provsql.rv_mc_samples`, which, set to 0, raises an error
instead), the conditioning operator `a | b` / `cond(a, b)`, negation `!a`, and the GUC `provsql.last_eval_method`, which lists the
methods `probability_evaluate` used in the session.

**Done before this amendment** (disclosed): the build; the possible-worlds check of the three options on the 12 micro instances, as a harness
test (all pass; it is rerun after this commit as the eligibility test); one untimed-for-choice smoke run of every query and option at
n = 10^3 on a shared node, to see that each parses and answers (its phase times were printed and seen; they choose nothing, and the
choices below were written from the documentation before it); a check that `expected(COUNT(*))` is exact beyond 20 tuples (below); the
database of the agent arm (`../probquery`, Amendment 10). The smoke run finished S1 and S2 for the three options (methods `independent` by default,
`mobius` / `sq-rewrite` with `provenance=boolean`, `compilation:d4` forced) then S3 with the default (`d-tree`, `fold`, 78 s) and with `provenance=boolean`
(`sq-rewrite`), and was cancelled while S3 with d4 forced had run for more than an hour (seen; S4 to U2 not reached at 10^3; all pass on
the micro instances). The prediction below is the request's, not revised on it.

## (b) Database and loading (`provsql_server.py`, `run_one.run_provsql`)
- **One server per run**: `run_one.py` runs `initdb` into a fresh directory on the node's local disk (`/tmp`, never the NFS scratch), then
  starts `postgres` as its own child process, so the run's `RLIMIT_AS` (32 GiB) applies to the postmaster and **to each backend and
  knowledge-compiler process separately** (a per-process, not a total, cap: disclosed; the peak below is the largest single process).
  After the run the driver kills any process left in that directory (backends call `setsid`, so a process-group kill does not reach
  them) and deletes it; the killed pids are recorded. Server start and stop are not timed.
- **Settings** (all else default): `shared_preload_libraries = 'provsql'`; Unix socket only; `max_parallel_workers_per_gather = 0` and
  `max_parallel_maintenance_workers = 0` (one CPU); `fsync`, `synchronous_commit`, `full_page_writes` off (a throw-away database reloaded at
  every run, like the in-memory systems); `provsql.rv_mc_samples = 0` in the session (an expectation is exact or an error, never sampled).
- **Load** (timed, `load`): per table of the query, `CREATE TABLE` (text columns, `prob` double precision), server-side `COPY` of the same
  CSV files as the other systems; for the uncertain tables `add_provenance` then `set_prob(provenance(), prob)` on every row; `ANALYZE`.
  No index. The deterministic tables get no provenance.
- **Queries** (`queries.py`, key `provsql`), two timed statements: **`provenance`**, a query returning each answer's provenance token
  (`provenance()` over a `GROUP BY` or `SELECT DISTINCT`: the disjunction of its derivations; a Boolean query as one row), and
  **`probability`**, `probability_evaluate` on those tokens (passed back as a `uuid[]`); `infer` = their sum, **primary time
  `load + infer`** as for every system. `provsql.last_eval_method` is emptied before `probability` and read after it: **the methods that
  answered** are recorded in every run file (for a multi-answer query, the set over its answers).
  - **S5** is the ratio of two `probability_evaluate` calls in one SQL statement, P(A ∧ B) / P(B), the tokens of A ∧ B and of B built by
    the provenance query (A ∧ B is the Boolean query over the product of the two existence subqueries). ProvSQL 1.14 also has a native
    conditioning operator (`probability_evaluate(a | b)`, documented as Pr(A ∧ B)/Pr(B)); the ratio is used as requested, and the native
    form is the one the agent arm of `../probquery` is told about.
  - **S6** is **ProvSQL's expected value of COUNT**, `SELECT expected(COUNT(*)) FROM (SELECT DISTINCT gene FROM ... WHERE disease = 'AD') g`:
    no post-processing (ProbLog and Scallop sum per-answer probabilities in Python). The documentation says `expected` is exact for at most 20
    input tuples and otherwise sampled; with `rv_mc_samples = 0` it would then raise an error, so every S6 answer is exact or an error; in the
    pre-run check (n = 10^3, 1013 tuples, untimed) it returned the closed form to 5e-16 without error. It is one statement, so S6's
    `provenance` phase is 0 and its whole time is `probability`. `expected` takes no method argument, so S6 has **no d4-forced option**
    (the menu below has two options for S6).
  - S1 to S4, U1, U2: `probability_evaluate` per answer, no post-processing.

## (c) Modes, menu and tuning (Amendment 1 (c), applied to ProvSQL)
The menu, fixed now (`menu.PROVSQL`; for S6 the first two), every option exact:
1. **default**: `probability_evaluate(token)`, the exact guarantee, ProvSQL's cost-based chooser (inversion-free on, `'semiring'` class);
2. **`provenance=boolean`**: `SET provsql.provenance = 'boolean'`, the documented switch of the safe-query rewriter (and the joint-width and
   Möbius routes), "an opt-in shortcut, never a different result" (added by us: it is ProvSQL's documented speed setting, and leaving it
   out would under-tune ProvSQL, which Amendment 1 was written to avoid);
3. **`method=compilation`**: `probability_evaluate(token, 'compilation', 'd4')`, knowledge compilation with d4 forced (the configuration
   requested, the grounding-and-compilation pipeline of the paper's description).

Eligibility: equal to the possible-worlds enumeration to 1e-9 on every non-degenerate micro instance (`check.py micro DATA OUT provsql`),
before any dev run. Dev runs at n = 10^3 and 10^4, one each, exclusive node; **Amendment 1's rule** (`tune.py select ... provsql`, best =
most dev sizes finished and exact, then lowest time; replaces the default only if it finishes more or is >= 10% faster) names the
**tuned** option set, written to `results/provsql/tuning.json` and committed before the grid. No other choice uses a timing. **All the
option sets (three, two for S6) are then run on the whole grid** (so the tuning only names which one is ProvSQL's entry in the summary tables; d4-forced is
run whatever the rule says, as requested); the tuned one is the dark curve, the others light.

**Recorded after the eligibility check, before any dev or timed run (2026-12-02).** The registered possible-worlds check
(`results/provsql/correctness_micro_run1.json`) found **`provenance=boolean` wrong on one non-degenerate instance**: S1 on `micro12`
gave P(PD) = 0 instead of 0.9695047 (method `mobius`); default and d4-forced were right on all 92 non-degenerate pairs. The check also
stopped on the degenerate S5 of `micro5` (P(B) = 0: an empty existence query gave no token row); the harness now treats an empty
existence query as an impossible event (commit after `70bb1bee5`), and the check was run again on the whole menu
(`correctness_micro.json`): all pass, `boolean` included. Run alone 60 times, S1 on `micro12` with `boolean` gave P(PD) = 0 in 10 runs and
the right value in 50 (default: right in 60 of 60): **the Möbius route of ProvSQL 1.14.0 is nondeterministically wrong** on this
instance. By the eligibility rule `boolean` is **not eligible**: the tuning rule cannot choose it (`menu.INELIGIBLE`). It is still run on
the whole grid, for the record, every cell checked against the closed form (and `inexact` if wrong), and reported apart, never as
ProvSQL's entry. The prediction is judged on the default, as registered.

## (d) Grid, caps, measurement: as Amendments 1 and 2
Sizes n = 10^2 ... 10^6 and the anchors `real`, `realscaled` (same anchor rule); 3 repeats; 30 min wall, 32 GiB `RLIMIT_AS` (per process,
above); failing size completed and one double-cap run; 1 CPU, `--exclusive --mem=0`, the node type and partition of Amendment 1, array
limit `%12`, one chain per node. Memory: the run's peak resident set from `wait4` (the server is the run's child and is reaped, so its
backends' and compiler's peaks reach it), and the backend's own `VmHWM`. Failure classes as before; a backend's "out of memory" or
`bad_alloc` in the server log (printed to stderr on failure) is `oom`.
**Data**: regenerated with `gen_data.py` and the venv of Amendment 1 (read only), into `/scratch/dwasserm/nl_provsql/data`; the sha256 of
every file must equal `results/data_sha256.txt` (Amendment 2), else the amendment stops.

## (e) Correctness
1. Possible worlds on the 12 micro instances, the three option sets (eligibility, above).
2. `check.py agree` with the closed forms (S1 to S6) at every size, and **against NeuroLang's exact answer** of Amendment 2 at every size
   (all queries; for U1, U2 where NeuroLang finished), to 1e-9 absolute or relative. A ProvSQL disagreement is reported with the instance.

## (f) Prediction (registered as requested) and what counts
**Prediction, as given in the request:** "like the grounding systems on S2–S5, linear on S6." Operationalised now, per query and per
option set, on ProvSQL's slope (Amendment 1 (d), n >= 10^3) and its largest size finished:
- S2, S3, S4, S5, *like the grounding systems* (ProbLog: slopes 1.23 to 1.83, largest finished 10^4 to 10^5): **held** if the chain fails
  before 10^6 or its slope is >= 1.2; **failed** if it finishes 10^6 with a slope < 1.0; otherwise **partly** (finishes 10^6 with a slope
  in [1.0, 1.2)).
- S6, *linear*: **held** if it finishes 10^6 with a slope in [0.8, 1.2]; **failed** otherwise (which way is reported).
- S1, U1, U2: no prediction; reported.
The prediction is judged on the **default** option set (primary) and reported for the other two.

**Risk, stated before any run.** By the documentation above, the default chooser's inversion-free route should certify S2 (a join with a
deterministic table), S3 (a self-join with distinct constants) and possibly S4, and `provenance=boolean` adds the safe-query rewriter and
the Möbius route for unions; if so, ProvSQL computes these probabilities in linear time and the prediction fails for them. The conditional
S5 is evaluated from tokens built by subqueries, and S6 through `expected`, where certification is less likely. U1 might be answered exactly by
the joint-width route if the generated data have low joint treewidth. A ProvSQL that scales like NeuroLang on the safe queries would mean
that the advantage this benchmark shows is that of lifted inference, not of NeuroLang alone; it is reported as such in `RESULTS.md`,
`SUMMARY.md` and `ARTICLE.md`.

## (g) Output
`results/provsql/`: runs (`runs/`, dev `dev/`), `tuning.json/.md`, `correctness_micro.json`, `agree.json`, `summary.json` (with the other
systems' cells, so that one figure shows all), `tables.md`, `slopes.md`, `table4_provsql.md` (ProvSQL's column group: completed, time,
fails at), `curves.csv` (the effective-time curves of every system), `fig_a3_safe_time` (PDF, PNG), and a section "Amendment 3: ProvSQL"
in `RESULTS.md`: per query whether the prediction held, the methods that answered each run (`provsql.last_eval_method`), slopes above 10^3,
correctness. **MayBMS** (which implements safe plans, a PostgreSQL 8.3 fork) is tried only if a working VM image runs within a day;
otherwise `RESULTS.md` says it was not run and why.
