# Scaling of exact probabilistic query answering: NeuroLang, ProbLog, Scallop (protocol `PROTOCOL.md` + Amendment 1, `PROTOCOL.amend1.at` 2026-11-30T00:59:31Z, + Amendment 2, `PROTOCOL.amend2.at` 2026-11-30T09:33:04Z, + Amendment 3 (ProvSQL), `PROTOCOL.amend3.at`, each written before the timed runs it describes)

Figures: `results/fig1_safe_time`, `fig2_topk_error`, `fig3_unsafe_time`, `fig_memory_safe` (`.pdf` vector and `.png` 300 dpi); tables `results/slopes.md`, `slopes.tex`, `tables.md` (all times); `results/captions.md`. Raw runs: `results/runs/` (one JSON per run, with node, load, versions), `results/dev/` (tuning), `results/tuning.json`, `agree.json`, `approx_error.json`, `correctness_micro.json`, `summary.json`. The first run is kept below as superseded. **The NeuroLang numbers of the figures and tables are those of Amendment 2 (master `f212ec64b`, next section)**; the Amendment 1 section keeps the NeuroLang numbers of `2658dd89d` as they were written, superseded (raw runs `results/runs_2658dd8/`, summary `results/superseded_2658dd8/`).

## Amendment 3: ProvSQL (PostgreSQL 18.7 + ProvSQL 1.14.0, `PROTOCOL.amend3.at` 2026-12-02)
Results in `results/provsql/`: `table4_provsql.md` (ProvSQL's column group: completed, time, fails at), `tables.md` (every system, all
sizes), `slopes.md`, `methods.md` (the methods that answered each cell, `provsql.last_eval_method`), `prediction.md`, `curves.csv` (the
effective-time curves of every system), `fig_a3_safe_time`, `fig_a3_unsafe_time`, `fig_a3_memory_safe` (PDF, PNG), `agree.json`,
`summary.json` (every system's cells: the non-ProvSQL cells equal `results/summary.json` field by field, so nothing earlier moved), raw runs
`runs/`, dev runs `dev/`, `tuning.json`, `correctness_micro*.json`, `mobius_repro.txt`, `build.log`.

**Setup.** Built from source in user space on Margaret, no container (`provsql/build.sbatch`): PostgreSQL 18.7, ProvSQL `v1.14.0`
(`d69107ce`), d4 `crillab/d4` `333370cc` (C++17, GMP 6.3.0 built alongside), Boost 1.90.0; client psycopg 3.3.9. Data regenerated with
the venv of Amendment 1: **all 160 files byte-identical** to Amendment 2's (`results/data_sha256.txt`). Grid job 1004362 (23 chains: the
default, d4 forced and `provenance=boolean` on every query, S6 without d4; exclusive nodes of the type of Amendment 1), dev job 1004156,
code at the commits recorded in every run file.

**The premise did not hold for this version.** ProvSQL 1.14.0 implements safe plans (an inversion-free certifier on by default; a
safe-query rewriter, Möbius and joint-width routes behind `provsql.provenance = 'boolean'`), unlike the version its ICDE 2026 paper
describes; Amendment 3 states it before the runs.

**Correctness.**
- Possible worlds, 12 micro instances: default and d4 forced equal the enumeration on all 92 non-degenerate pairs (largest difference
  ~1e-15). **`provenance=boolean` gave P(PD) = 0 instead of 0.9695 on S1 / `micro12`** in the registered check; run alone 60 times it was
  wrong 10 times (`mobius_repro.txt`): the Möbius route is nondeterministically wrong. It was declared not eligible before any dev run,
  run on the grid for the record, and was wrong again on the grid (S1 at n = 100, all 3 repeats: P = 0 for one disease, `mobius`).
- Grid (`check.py agree`, every repeat of a ProvSQL cell checked): 159 ProvSQL cells; 147 checked against the closed forms, all exact to
  1.8e-11 except that `boolean` S1 cell; 201 comparisons with NeuroLang's exact answer (every query and size both finished, U2 at 100
  included), all agree to 2.3e-11 except the same cell. U1 and U2 agree with ProbLog and NeuroLang where they finished.

**Results (median `load + infer`, s; `table4_provsql.md`).**

| Query | ProvSQL default: largest n, time | slope n ≥ 10³ / n ≥ 10⁵ | methods (default) | d4 forced: largest n, then | `boolean` (not eligible) | NeuroLang at 10^6 |
|---|---|---|---|---|---|---|
| S1 | 10^6, 79 s | 0.92 / 1.01 | independent | 10^4 (259 s), d4 crash (signal 11) at 31623 | 10^6, 508 s (wrong at 100) | 6.08 |
| S2 | 10^6, 74 s | 0.91 / 0.99 | independent | 31623 (473 s), timeout at 10^5 | 10^6, 74 s (`sq-rewrite`) | 6.66 |
| S3 | 10^3, 80 s; **timeout at 3162** (also at double caps) | · | d-tree, fold | 100 (295 s), d4 error at 316 (32 GB) | 10^6, 77 s (`sq-rewrite`) | 5.66 |
| S4 | 10^6, 90 s | 0.89 / 0.92 | fold, tree-decomposition (some from the d-DNNF cache), d-tree | 3162 (17 s), timeout at 10^4 | 10^6, 86 s | 5.69 |
| S5 | 10^6, 144 s | 0.93 / 0.98 | independent, tree-decomposition | 316 (0.86 s), mixed at 1000 | 10^6, 82 s | 7.87 |
| S6 | 10^6, 156 s (`expected(COUNT(*))`) | 0.93 / 0.95 | independent, sieve, possible-worlds | (no method argument) | 10^6, 175 s | 5.57 |
| U1 | 316 (10 s), out of memory at 1000 (6,639 tuples) | · | d-tree, fold, sieve | 100: mixed | as default | out of memory at 100 |
| U2 | 1000 (14 s), timeout at 3162 | · | d-tree | 100 (2.5 s), out of memory at 316 | as default | 2.13 s at 100, timeout at 316 |

1. **Prediction (registered: "like the grounding systems on S2–S5, linear on S6"), judged on the default: S2 failed, S3 held, S4
   failed, S5 failed, S6 held.** On S2, S4 and S5 the default finishes 10^6 with slopes 0.89 to 0.93 (all points n ≥ 10^3), linear, where
   ProbLog stops at 10^3 to 10^5 with slopes 1.23 to 1.83. On S3 (the self-join through `dataset_reliable`) the default chooser takes the
   d-tree and times out at 3162 rows, like ProbLog's grounding (ProbLog reached 10^5); with the (ineligible) safe-query rewriter S3 is
   linear to 10^6. S6 is linear (0.93). With d4 forced every safe query fails between 316 and 10^5 rows with slopes above 2, which is what
   the prediction describes: it describes ProvSQL's knowledge-compilation path, not its default.
2. **ProvSQL scales like NeuroLang in shape on five of the six safe queries, not in constant.** Both are polynomial; NeuroLang's
   slopes are lower (0.27 to 0.54 for n ≥ 10^3, its fixed planning cost weighing) and its times at 10^6 are 11 to 28 times smaller (5.6
   to 7.9 s against 74 to 156 s). Most of ProvSQL's time at 10^6 is loading: `load` (CSV `COPY`, `add_provenance`, `set_prob` on every row,
   `ANALYZE`) is 66 to 70 s on every query; `infer` (provenance plus probability) is 4.1 s (S2), 11 s (S1), 24 s (S4), 78 s (S5) and 86 s
   (S6). NeuroLang's `load + infer` at 10^6 is still below ProvSQL's `infer` alone on S1, S4, S5 and S6; on S2 ProvSQL's `infer` (4.1 s) is below it (6.66 s).
3. **Memory** at 10^6 (largest process): 0.3 to 0.7 GB, S5 4.0 GB (NeuroLang about 0.62 GB). For a timed-out run the backend is killed
   before it is reaped, so its peak is not in the record (the reported 0.12 GB is the client's).
4. **Unsafe queries.** ProvSQL goes further than every other exact system: U1 to 316 rows (2,103 tuples; ProbLog 100, NeuroLang none), U2
   to 1000 rows (4,761 tuples; ProbLog 316, NeuroLang 100), by d-tree and splitting into independent parts, then fails (out of memory,
   timeout) at the next size.
5. **What this changes.** The article's claim that the advantage at scale comes from lifted inference holds against grounding systems
   (ProbLog, Scallop, ProvSQL with d4), but a current probabilistic SQL with safe-query and tractable-circuit routes also scales
   polynomially on these safe queries; NeuroLang's measured advantage over it is the constant (11 to 28 times at 10^6, most of it ProvSQL's loading) and S3, which
   ProvSQL's default does not lift. The d4 path's failures, not ProvSQL's default, are the "grounding" behaviour.
6. **MayBMS was not run.** Its only packaged release is a 2009 32-bit Linux installer of version 2.1-beta (a PostgreSQL 8.3 fork);
   no VM or container image exists on its site or SourceForge page, and the git master must be built like PostgreSQL 8.3 (with a 2026
   compiler). Not attempted within the time allowed.

**Paper files to regenerate from these** (the paper directory `papers/icml_units_of_evidence/` is not on this machine): Table 4's
ProvSQL column group from `results/provsql/table4_provsql.md`; the effective-time figure (`scripts/plot_effective_time.py`) from
`results/provsql/curves.csv` (or use `fig_a3_safe_time.pdf`).

## Amendment 2: NeuroLang on master `f212ec64b` (current numbers)
Every NeuroLang cell was rerun on master `f212ec64bb4af514d4232fbb9c463ecce272c69f` (the stack #1448 to #1458 and the grammar cache #1467), with the protocol,
tuned choices, caps, repeats and anchors of Amendment 1; ProbLog and Scallop cells are reused unchanged. Tables `results/compare_a2.md` (old
against new, per cell), `results/tables.md` (the superseded NeuroLang rows next to the new ones), `results/slopes.md`.

**Setup.**
- Code `30a7288c8` (amendment and harness, committed before the runs). Slurm job 996015 (10 chains, exclusive nodes of the type of Amendment 1;
  every chain ran on marg012, one after the other, the only node of the type that came free). Venv: the `uv.lock` of the first copy, then the
  extra packages of `freeze_after.txt`; `pip freeze` equals the old one except the editable paths and scallopy (not installed): **no other
  package changed**.
- Grammar cache warm: each chain task wrote a fresh cache on the node's disk (`XDG_CACHE_HOME=/tmp/nl_grammar_<job>_<task>`, mode 0700, checked
  present before the timed runs); its first process, for the eight default chains, was the cold-cache run at n = 100 (`results/runs_cold/`, not
  in any median); the two tuned chains had an untimed warm-up. Every run file records `grammar_cache`.
- Data regenerated with the venv of Amendment 1 (job 995793): the row counts of every table and size and the sha256 prefixes of the real CSVs
  equal those of the generation log of Amendment 1; full sha256 in `results/data_sha256.txt`. Byte identity of the synthetic files cannot be
  checked directly (their hashes were not recorded), but `check.py agree` run on **all the runs of Amendment 1** with the new data reproduces
  Amendment 1's `agree.json` exactly (`results/agree_a1_runs_on_a2_data.json`): same 84 cells, same flags, identical differences to the closed forms.
- Possible worlds at `f212ec64b` (job 995794, before the grid): NeuroLang's three option sets equal the enumeration on all 92 non-degenerate
  (instance, query) pairs each, largest difference 7.1e-14 (`results/correctness_micro_f212.json`; the 4 degenerate cases as before).

**Results** (median `load + infer`, s; `compare_a2.md`).

| Query | at 10^6, 2658dd8 | at 10^6, f212ec64b | floor (n <= 10^3), old | floor, new | slope n >= 10^3, old / new | slope n >= 10^5, old / new | real / realscaled, new |
|---|---|---|---|---|---|---|---|
| S1 `default` | 6.70 | 6.08 | 0.53 | 0.15 | 0.35 / 0.54 | 0.74 / 0.86 | 0.18 / 0.18 |
| S2 `default` | 7.40 | 6.66 | 0.66 | 0.37 | 0.32 / 0.46 | 0.71 / 0.81 | 0.39 / 0.30 |
| S3 `default` | 6.36 | 5.66 | 0.64 | 0.29 | 0.30 / 0.42 | 0.68 / 0.77 | 0.30 / 0.30 |
| S4 `default` | 6.51 | 5.69 | 0.94 | 0.49 | 0.26 / 0.34 | 0.59 / 0.68 | 0.53 / 0.53 |
| S4 `contractions=False` | 6.32 | 6.43 | 0.96 | 0.52 | 0.25 / 0.36 | 0.57 / 0.70 | 0.55 / 0.56 |
| S5 `default` | 7.83 | 7.87 | 1.42 | 1.03 | 0.22 / 0.27 | 0.55 / 0.63 | 1.02 / 1.10 |
| S5 `contractions=False` | 8.10 | 7.50 | 1.48 | 0.99 | 0.21 / 0.26 | 0.57 / 0.63 | 1.04 / 1.16 |
| S6 `default` | 6.78 | 5.57 | 0.63 | 0.24 | 0.32 / 0.45 | 0.68 / 0.77 | 0.26 / 0.26 |

1. **The floor fell by 0.29 to 0.49 s on every safe chain**: NeuroLang's time at n <= 10^3 is now 0.15 (S1) to 1.03 s (S5), against 0.53 to
   1.48 s at `2658dd8`. The cold-cache run at n = 100, one run per query and the first process of its task on the
   same node as the warm runs, is 0.30 to 0.51 s slower than the warm median on S1 to S4 and S6 (S1: 0.62 against 0.15 s), consistent with
   the 0.3 to 0.5 s of grammar compilation that #1467 documents (`doc/performance.rst`); it is one run, and also carries any first-process
   effect, so it is not a measurement of #1467. On S5 the two are equal (1.39 s): S5's warm repeats at n = 100 range from 1.03 to 1.38 s (its
   median over n <= 10^3 is 0.99 to 1.03 s). The floor medians, over 9 runs per chain, are the measure to rely on. What remains of the floor (program construction, parsing with the cached tables, lifted planning) is not split here.
2. **At 10^6 the times are within the old min-max or a little lower**: 5.6 to 7.9 s (old 6.3 to 8.1 s), memory 618 to 651 MB, as before.
   Node and day differ between the two grids, so we do not attribute the differences at 10^6 to the engine.
3. **Slopes rose because the floor fell**: 0.26 to 0.54 for n >= 10^3 (old 0.21 to 0.35) and 0.63 to 0.86 for n >= 10^5 (old 0.55 to 0.74).
   The growth is still sub-linear; with a smaller constant, more of the measured time is the part that grows with the data.
4. **Where default ProbLog is faster now**: at n = 100 and 316 on S1, S2 and S6 (up to 243 to 247 tuples; before, also at 1000, up to 929 to
   934), at n = 100 only on S3 (104 tuples; before also 316), and unchanged at n <= 1000 on S4 and S5 (up to 934 tuples), where NeuroLang's floor
   is highest (0.5 and 1.0 s). From 3162 rows on NeuroLang is faster on every safe query, as before.
5. **Unsafe queries**: as before. U1 runs out of memory at n = 100 (647 tuples) in all 3 repeats (`calloc failed` in pysdd, 30 GB) and at
   double caps (60 GB, 1643 s); U2 finishes at n = 100 (2.13 s; the cold run 2.44 s), times out at n = 316 (1444 tuples) in all 3 repeats and runs out of memory
   at double caps (64 GB, after 3720 s), as before; neither anchor is run (more tuples than the failing size)
6. **Real anchors**: 0.18 to 1.16 s (old 0.6 to 1.6 s). On the real tables ProbLog takes 1.18 to 2.08 s on S1, S2 and S4, 39 s on S3, and
   5.89 to 6.00 s per answer on S6 (out of memory by default): NeuroLang is faster on every query both ran, now by a factor 3 to 8 on S1, S2 and
   S4 (1.6 to 2.5 before).
7. **No regression.** All 91 NeuroLang cells of the two grids have the same status and the same solver (`dalvi_suciu_lift` on the safe queries,
   `weighted_model_counting` on U2), and every answer is identical, largest difference 0 (`compare_a2.md`): the merged stack (#1448 to #1467)
   changed no answer and broke no query of this benchmark, so no engine pull request was needed. `approx_error.json` is therefore reused (its
   reference answers are unchanged). `agree.json` on the new runs: 84 cells, 153 comparisons of exact runs with the closed forms (largest
   9.8e-12 absolute, 1.9e-11 relative), 119 pairwise comparisons (largest 4.8e-12), no disagreement; the 14 inexact cells of finite-k Scallop
   as before.

**Reproduce (Amendment 2).** `slurm/gen_a2.sbatch`, `slurm/micro_a2.sbatch`, `slurm/grid_a2.sbatch` (chains: the `neurolang` lines of
`make_chains.py results/tuning.json`), the two `check.py agree` of `slurm/analyse_a2.sbatch` (run as separate jobs, 996160 on the old runs and
998324 on the new ones), then `summarize.py`, `compare_a2.py`, `plot.py`, `report_tables.py`. The superseded summary is `summarize.py` on
`results/runs_2658dd8` with the old `agree.json` (`results/superseded_2658dd8/`).


## Setup (Amendment 1)
- **Node.** Every timed run (dev and grid) is a Slurm array task with `--exclusive --mem=0` on the type **Intel Xeon E5-2695 v3 @ 2.30 GHz, 56 logical CPUs, 503 GB, AlmaLinux 10.2** (nodes marg002 to marg012, marg021; 12 nodes, array limit `%12`). One process, 1 thread per library. Median of 3 repeats of `load + infer`, min-max shown. Python 3.12.13, numpy 2.5.5, pandas 3.1.1, polars 2.2.0 (installed for the menu, nothing else changed: `results/freeze.diff`), ProbLog 2.3.0 + pysdd 1.0.7, scallopy 0.2.5 (source `668bfb6d`), **NeuroLang monorepo `upstream/master` `2658dd89d3d79b448137a1a6e57837da387fb42b`, unchanged (the deployed copy was not rebuilt)**. Code commits: harness `ebd8cd3ef` (amendment), `bfa4857cd` (tuning frozen, grid run on it). Neighbour load before each run is in the run files.
- **Caps.** 30 min and 32 GiB address space; at each failing size the 3 repeats are completed and one run at 2 h and 64 GiB is added.
- **Data.** New generator: the deterministic tables grow with n at the real ratio (datasets = round(28 n / 5979), at least 4); sizes 10^2 to 10^6, plus the real BiomedSQL tables (`real`: unmodified, 805 rows of probability 1; `realscaled`: probabilities of `test_evidence`, `snp_causal` times min(1, 10/rows)). Note that below n = 1000 the 4-dataset floor caps `test_evidence` at fewer than n rows (243 at n = 316, 929 at n = 1000); the x axis is the uncertain tuples actually loaded.
- **Tuning** (`results/tuning.md`, menu and rule in the amendment). Choices (the rule applied mechanically by `tune.py select`; one dev run per option at 10^3 and 10^4):

| System | Query | Chosen | Dev evidence |
|---|---|---|---|
| NeuroLang | S4 | `contractions=False` | 0.97 s against the default's 1.45 s at 10^4 (single dev runs; in the grid the two are within noise: 6.3 against 6.5 s at 10^6) |
| NeuroLang | S5 | `contractions=False` | 1.53 against 1.95 s at the largest dev size (grid: 8.1 and 7.8 s at 10^6; no difference) |
| NeuroLang | S1, S2, S3, S6, U1, U2 | default | no option at least 10% faster, or none finished (U1, U2) |
| ProbLog | S6 | `per_answer=True` (one query per answer, SDD) | finishes 10^3 and 10^4 (11.5 s at 10^4); default and `fsdd` run out of memory at 10^4 |
| ProbLog | S1, S2, S3, S4, S5, U1, U2 | default (`sdd`, joint) | `fsdd` and `ddnnf` never at least 10% faster; `ddnnf` errors or is slower (S1 10^4: error, S2 10^4: error after 154 s); evidence propagation for S5 gives the same dev result (1 of 2 sizes) |
| Scallop exact | S1 | `k=1000` | smallest k exact at 10^3 (k <= 300 inexact); all k >= 1000 run out of memory at 10^4 |
| Scallop exact | S2 | `k=300` | exact at 10^3 only |
| Scallop exact | S6 | `k=10` | exact at 10^3; inexact at 10^4 (larger k out of memory) |
| Scallop exact | S3, S4, S5, U1, U2 | default (k = 10^9) | no k finishes and is exact at 10^3 (fallback) |

  Every ProbLog and NeuroLang option set equals the possible-worlds enumeration on the micro instances (all 746 non-degenerate runs of all menu options). **NeuroLang's `backend=polars` is documented but errors at 10^3 on S2, S4, S5, U1, U2 on the pinned commit** (`TypeError: object of type '_AggRowProxy' has no len()` in `polars.py` `aggregate`, called from the lifted solver with a multi-column `len` aggregate): a NeuroLang bug, **not fixed here** (no NeuroLang pull request was opened; it only removes an option from NeuroLang's own menu, so it does not favour NeuroLang's numbers). One deviation: `tune.py` first counted a run with no reference answer as exact; I corrected it to follow the amendment text (no reference, not counted) before the choice was frozen, which moved Scallop U1, U2 from `k=10` back to the default.
- Because the finite k is exact only where verified, every cell is checked at its size: Scallop `k=300` (S2) and `k=10` (S6) are **inexact at every size from 3162 on** and are shown as `inexact` (not drawn as exact points); `k=1000` (S1) never reaches 3162 (out of memory), so "best" never beat the default in size reached.

## Results
*NeuroLang numbers in this section are at `2658dd89d`, superseded by Amendment 2 above; ProbLog and Scallop numbers stand.*

Full tables of every size, option set, anchor and double-cap run: `results/tables.md`. Summary (median seconds of load + infer):

| Query | NeuroLang at 10^6 | ProbLog | Scallop exact | Scallop top-3 at 10^6 (approx.) |
|---|---|---|---|---|
| S1 | 6.7 s | 279 s at 10^6 (linear) | 46 s at 1000, OOM at 3162 (k=1000 or default) | 12 s |
| S2 | 7.4 s | 193 s at 10^5, T/O at 316228 (double cap: finishes in 2933 s) | 153 s at 3162, OOM at 10^4 (k=300: inexact from 3162) | 20 s |
| S3 | 6.4 s | 699 s at 10^5, OOM at 316228 (also at 64 GiB) | OOM at 100 | 16 s |
| S4 | 6.3 s (tuned) / 6.5 s | 23 s at 10^4, OOM at 31623 (also at 64 GiB) | OOM at 100 | 15 s |
| S5 | 8.1 s (tuned) / 7.8 s | 0.35 s at 1000, OOM at 3162 (also at 64 GiB) | OOM at 100 | 16 s |
| S6 | 6.8 s | default: 2.9 s at 3162, OOM at 10^4; tuned (per answer): 357 s at 10^5, T/O at 316228 (double cap: finishes in 3862 s) | default 8 s at 3162, OOM at 10^4; k=10 inexact from 3162 | 20 s |
| U1 | OOM at 100 (647 tuples) | 0.39 s at 100, OOM at 316 | OOM at 100 | 118 s at 10^4, OOM at 31623 |
| U2 | 2.5 s at 100, T/O at 316 (double cap: OOM after 66 min) | 2.5 s at 316, OOM at 1000 | OOM at 100 | 25 s at 10^5, OOM at 316228 (double cap: finishes in 237 s) |

1. **NeuroLang answered all six safe queries at every size up to 10^6 rows (about 1.0 million uncertain tuples) with lifted plans, in 6.3 to 8.1 s and about 620 MB.** Slopes of log time on log tuples: **0.21 to 0.35 for n >= 10^3** and **0.55 to 0.74 for n >= 10^5** (`results/slopes.md`; the fixed planning cost of 0.5 to 1.5 s still weighs at 10^5, which is why the second range is steeper; the growth is sub-linear in both).
2. **ProbLog (SDD) is linear on S1 only (slope 0.97 for n >= 10^3, 0.99 for n >= 10^5), reaching 10^6 in 279 s against NeuroLang's 6.7 s (42 times slower): on that shape it matches NeuroLang's growth rate and not its constant.** With the deterministic tables growing, it is **no longer linear on S4** (the first run, with 28 datasets at every size, reached 10^6 in 600 s; now it runs out of memory at 31623 tuples): a part of the first run's ProbLog result on S4 depended on the fixed number of datasets. On S2, S3, S4 and S6 its slope is 1.2 to 1.8 (n >= 10^3, 3 to 5 points) and it fails between 10^4 and 3 x 10^5 tuples; on S5 at 3162. Tuning helped only on S6 (one query per answer: from 3162 to 10^5; slope 1.29). NeuroLang is faster than default ProbLog above about 1000 tuples on S3, S5, S6 and 3000 tuples on S1, S2, S4; below that ProbLog is faster (0.05 to 0.2 s against 0.5 to 1.5 s).
3. **Failure repeats and double caps.** Every failure repeated 3 times at the same status (`results/runs`, `tables.md`); no `mixed` cell. At double caps (2 h, 64 GiB): **ProbLog S2 (316228) finishes in 2933 s and ProbLog per-answer S6 (316228) in 3862 s, so these two "timeouts" are only 1.6 and 2.1 times beyond the 30 min cap, not a wall**; ProbLog S3, S4, S5, S6 (default) still run out of memory at 64 GiB; Scallop exact still out of memory everywhere it failed; NeuroLang U1 and U2 and ProbLog U1, U2 still out of memory; Scallop top-3 U2 (316228) finishes in 237 s at 64 GiB (U1 at 31623 fails at 64 GiB too). Each is one run.
4. **Scallop exact** finishes S1 (1000 rows), S2 and S6 (3162) and fails at 100 rows on S3, S4, S5, U1, U2; it was never faster than NeuroLang once above 300 tuples; tuning did not extend its reach (finite k is exact only on the dev rows, inexact above).
5. **Scallop top-3 is linear (slope 0.83 to 0.90 for n >= 10^3, 0.97 to 1.03 for n >= 10^5), 12 to 20 s at 10^6 (about 2 to 2.5 times NeuroLang's time there; faster below about 10^5), and its answers are wrong** (next point). It is an approximation, not an exact competitor.
6. **Top-3 error** (`approx_error.json`, `fig2_topk_error`; reference NeuroLang's answer, checked against closed forms to 6.9e-11 and, where they finish, ProbLog / Scallop exact; the untimed re-runs equal the timed answers): S1 median over the 6 diseases 0.16 at 100 rows, 0.88 at 1000, 0.99 at 10^4, 1.00 from 10^5 (maximum 0.64 at 100, 1.0 from 10^5); S2, S3, S4: 0.55 to 0.91 at 100 rows, 0.93 to 0.98 at 1000 and 1.0 from 10^5 (the answer returned is about 10^-10 against 10^-4 to 10^-1); S5: 0.04 at 100, 0.069 at 10^6; S6 (per gene; median 0 because most genes have at most 3 proofs) maximum 0.06 at 316 rising to 0.85 at 10^6. On the real tables: S1 median 0 (saturated answers), max 0.76; S5 0.10; S6 max 0.74; S3 0.10. U1 0.97 and U2 0.95, 0.98 at the only sizes with a reference.
7. **Unsafe queries**: no exact system scales; NeuroLang's lifted solvers refuse and the model counting fallback fails at 647 tuples on U1 (out of memory at both caps) and at 1444 on U2 (timeout, then out of memory at 64 GiB); ProbLog reaches 647 (U1) and 1444 (U2) tuples. As in the first run, the claim "ProbLog grows faster than NeuroLang" is not supported for #P-hard queries.
8. **Real tables** (about 6000 uncertain tuples; U1 and U2 about 41000 and 30000; `real`, `realscaled` in `tables.md`): NeuroLang 0.6 to 1.6 s; ProbLog 1.5 to 2.1 s on S1, S2, S4, 39 s on S3, **out of memory on S6 by default (6 s per answer)**, S5 not run (it failed below that size); Scallop exact finishes only S2 (0.15 s; the real join is nearly empty) and runs out of memory on S6; top-3 0.08 to 0.23 s, U1 65 s, U2 0.5 s. At the real size NeuroLang is faster than ProbLog on S3 and S6 (default), about equal on S1, S2, S4 and nowhere slower; the real data is a single size, not a trend.

## What the figures show and do not show
- Fig. 1 shows time against uncertain tuples for exact and approximate methods; failure markers are at the first failing size (three of three repeats); the double-cap runs are in the table, not drawn; "tuned" and "default" are drawn together (lighter line = default).
- They do not show: that NeuroLang beats ProbLog on every shape (S1 is linear for both, ProbLog is faster below 1000 to 3000 tuples), anything about #P-hard queries in NeuroLang's favour, behaviour on data with other structure (one synthetic family with the real fan-outs; probabilities scaled by min(1, 10/rows) so answers stay inside (0, 1)), or timings across different hardware. The slopes with 3 to 5 points (ProbLog) and the n >= 10^5 range with 3 points are rough, with the standard errors in `slopes.md`.
- **What favours NeuroLang**, stated in advance: S5 (conditioning) and S6 (sum) are native in NeuroLang and need Python post-processing in ProbLog and Scallop; the six safe queries are chosen to be liftable and the data keep their hierarchical structure; the safe queries' lineage grows with n; NeuroLang's menu is the smallest (two options after polars failed). What favours the others: NeuroLang's fixed 0.5 to 1.5 s planning cost; ProbLog's menu includes four compilers/modes it could use.
- Not tuned: Scallop top-3 (k = 3 is its definition) and NeuroLang beyond its two settings; the ProbLog menu was not extended (`sddx`, `bdd`, `kbest` are other compilers not on it); ProbLog's S5 evidence propagation made no difference in the dev runs.

## Correctness
- **Possible worlds** (12 micro instances x 8 queries, up to 18 uncertain rows): all 746 non-degenerate runs of all menu option sets of NeuroLang, ProbLog and Scallop exact (default k) equal the enumeration, largest difference 7.1e-14 (4 degenerate cases excluded as before). Finite k (10, 300, 1000) were not run on the micro instances; their exactness is checked at every size against the closed forms (`agree.json`, 14 inexact cells of `k=300`/`k=10`).
- **Closed forms and between systems** (`agree.json`, 84 (query, size) cells, anchors included): 153 comparisons of exact runs with the closed forms of S1 to S6 (largest 9.8e-12 absolute, 1.9e-11 relative) and 119 pairwise comparisons between exact runs (largest 4.8e-12): **no disagreement, so no NeuroLang bug in the answers and no NeuroLang pull request.** Repeats are identical except in the last digits for Scallop.

## Reproduce
`gen_data.py [--real DIR] OUT`, `check.py micro`, `tune.py run|select`, `make_chains.py`, `driver.py` via `slurm/grid.sbatch`, `check.py agree`, `approx_error.py`, `summarize.py`, `plot.py`, `report_tables.py`; Slurm scripts in `slurm/`.

---

# Superseded: first run (protocol `PROTOCOL.md` before Amendment 1)

**Superseded because**: up to 8 runs shared a node; timeouts and out-of-memory were single observations; ProbLog and Scallop were not tuned; the "tail" slope was chosen after the fact; the deterministic tables did not grow with n (dataset_reliable stayed at 28 rows, which let ProbLog reach 10^6 rows on S4 and 3162 on S6); the plot had overlapping slope labels; top-3's error was in the text only. Raw files: `results/first_run/`. Kept unchanged below.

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
