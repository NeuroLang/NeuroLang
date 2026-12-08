# ProvSQL in the scaling study: report

State on 3 December 2026. Part A of the ProvSQL work (Amendment 3 of `scaling/PROTOCOL.md`). The agent arm
(Part B, Amendment 10) is queued and has produced no answers yet, so it is not in this report.

Files, all under `tools/biomedsql_benchmark/scaling/`:

| What | Path |
|---|---|
| This report | `PROVSQL_REPORT.md` |
| Table of results (completed, time, fails at, slopes, method) | `results/provsql/table4_provsql.md` |
| Time and memory figures | `results/provsql/fig_a3_safe_time.{pdf,png}`, `fig_a3_unsafe_time`, `fig_a3_memory_safe` |
| Curves as data | `results/provsql/curves.csv` |
| Slopes | `results/provsql/slopes.md`, `slopes.tex` |
| Prediction, query by query | `results/provsql/prediction.md` |
| Method that answered each run | `results/provsql/methods.md` |
| Tuning choice | `results/provsql/tuning.md`, `tuning.json` |
| Correctness | `results/provsql/correctness_micro.json`, `agree.json` |
| Möbius bug reproducer | `provsql/mobius_repro.py`, `results/provsql/mobius_repro.txt` |
| The queries in SQL | `queries.py` (key `provsql` of each query); the harness is `run_one.py` (`run_provsql`) |

## 1. Setup

- **System:** ProvSQL 1.14.0 (commit `d69107ce`), the latest release, on PostgreSQL 18.7, with d4 (`crillab/d4`,
  commit `333370cc`). Built from source in user space on Margaret; no container.
- **Data and runs:** the same CSV files, grid (10² to 10⁶ uncertain tuples, plus the two real-data anchors), caps
  (30 min, 32 GiB, also for the PostgreSQL backend), one CPU, and 3 repeats as the other systems. One PostgreSQL server
  per run, on node-local disk.
- **Three configurations**, all run on the full grid, with the choice made by Amendment 1's tuning rule:
  - `default`: ProvSQL chooses the method itself;
  - `method=compilation`: d4 forced;
  - `provenance=boolean`: ProvSQL's documented speed switch.
- **Tuning chose `default` for every query.** `provenance=boolean` was excluded before tuning (see 3).
- **Prediction, registered before the runs:** ProvSQL behaves like the grounding systems on S2 to S5 (fails before 10⁶
  or has slope at least 1.2), and is linear on S6.

## 2. Two findings that change the framing

1. **ProvSQL 1.14.0 does implement safe plans.** It has an inversion-free certifier, on by default, and a safe-query
   rewriter with Möbius and joint-width routes under `provsql.provenance = 'boolean'`. The description in the ICDE
   2026 paper (no safe plans) does not match this version. This is stated in Amendment 3.
2. **ProvSQL's Möbius route is sometimes wrong.** On S1 on a small instance, `provenance=boolean` returned P(PD) = 0
   instead of 0.9695 in 10 of 60 runs, each with a fresh server; `default` was right in 60 of 60. It was wrong again on
   the grid at n = 100. It failed the eligibility rule and was excluded before tuning, though it was still run and is
   reported separately. The reproducer is `provsql/mobius_repro.py`. The upstream authors have not been contacted.

## 3. Results (median of 3, load + inference)

Default configuration:

| Query | Largest n finished | Time | Slope n ≥ 10³ | Slope n ≥ 10⁵ | Method(s) that answered |
|---|---|---|---|---|---|
| S1 existence, by disease | 10⁶ | 79 s | 0.92 | 1.01 | independent |
| S2 existence through a join | 10⁶ | 74 s | 0.91 | 0.99 | independent |
| S3 shared variable | 10³ | 80 s | – | – | d-tree, fold |
| S4 union | 10⁶ | 90 s | 0.89 | 0.92 | tree decomposition, fold, d-tree |
| S5 conditional | 10⁶ | 144 s | 0.93 | 0.98 | independent, tree decomposition |
| S6 expected count | 10⁶ | 156 s | 0.93 | 0.95 | independent, sieve |
| U1 unsafe | 316 | 10 s | – | – | d-tree, fold, sieve |
| U2 unsafe | 10³ | 14 s | – | – | d-tree |

- **S3:** times out at 3·10³, also at double the limits (2 h, 64 GB).
- **U1:** runs out of memory at 10³. **U2:** times out at 3·10³.
- **Where the time goes at 10⁶:** 66 to 70 s of the total is loading (`add_provenance` and `set_prob`).
- **d4 forced:** every safe query fails between 316 and 10⁵ rows (slopes 2.2 to 2.4; d4 crashes, runs out of memory or
  times out).
- **`provenance=boolean` (excluded):** reaches 10⁶ on all six safe queries, S3 included, through the safe-query
  rewriter (`sq-rewrite`).

## 4. The prediction

Judged on the default configuration, by Amendment 3's pre-registered criteria:

| Query | Registered | Result |
|---|---|---|
| S2 | like grounding systems | **failed**: linear (slope 0.91) up to 10⁶ |
| S3 | like grounding systems | held: fails at 3·10³ |
| S4 | like grounding systems | **failed**: linear (slope 0.89) up to 10⁶ |
| S5 | like grounding systems | **failed**: linear (slope 0.93) up to 10⁶ |
| S6 | linear | held: 10⁶, slope 0.93 |

ProvSQL is therefore not like ProbLog on S2, S4 and S5. Its read-once and tree-decomposition routes keep those
queries linear.

## 5. Comparison with NeuroLang

- At 10⁶ tuples, NeuroLang is 11 to 28 times faster than ProvSQL's default (NeuroLang 5.6 to 7.9 s, ProvSQL 74 to
  156 s), mostly because ProvSQL spends 66 to 70 s loading the provenance.
- NeuroLang lifts S3 to 10⁶; ProvSQL's default stops at 10³. With `provenance=boolean` ProvSQL reaches 10⁶ on S3, but
  that mode is excluded for its wrong answers.
- On the unsafe queries ProvSQL goes further than any other exact system in the scaling study: U1 to 316 rows
  (NeuroLang and ProbLog finish only 100) and U2 to 10³ (NeuroLang 100, ProbLog 316).

## 6. Correctness

- **Small instances:** `default` and d4 match possible-worlds enumeration on all 92 non-degenerate (query, instance)
  pairs.
- **Grid:** 159 ProvSQL cells, every repeat checked. Exact to 1.8e-11 against the closed forms, and in agreement with
  NeuroLang in all 201 comparisons, except the one wrong `boolean` cell.
- **Data:** regenerated byte-identical to Amendment 2 (160 files). The joint summary reproduces every earlier cell
  field by field, so no earlier result moved.
- No NeuroLang engine bug was found.

## 7. Examples: the queries in ProvSQL

The data are loaded as tables. The uncertain ones are given provenance, and their probability is read from the `prob`
column (`provsql_load` in `run_one.py`):

```sql
SELECT add_provenance('test_evidence');
DO $$BEGIN PERFORM set_prob(provenance(), prob) FROM test_evidence; END$$;
```

Each query has two phases: a SQL statement that returns one provenance token per answer, then
`probability_evaluate` on the tokens. The default method is chosen by ProvSQL itself.

### S1: existence over rows, by disease (6 answers)
NeuroLang: `ans(s, PROB) :- test_evidence(d, g, s)`
```sql
-- provenance: one token per disease, the disjunction of its derivations
SELECT disease, provenance() AS tok FROM test_evidence GROUP BY disease;
-- probability
SELECT k, probability_evaluate(t) FROM unnest(:keys, :tokens) AS x(k, t);
```

### S2: existence through a join with a deterministic table
NeuroLang: `ans(PROB) :- drug_target(x, g) & test_evidence(d, g, 'AD')`
```sql
SELECT provenance() AS tok FROM (
  SELECT DISTINCT true AS b
  FROM drug_target t JOIN test_evidence e ON e.gene = t.gene
  WHERE e.disease = 'AD') q;
SELECT probability_evaluate(:token);
```

### S3: shared variable (the one ProvSQL's default cannot do beyond 10³)
NeuroLang: `ans(PROB) :- dataset_reliable(d) & test_evidence(d, g1, 'AD') & test_evidence(d, g2, 'PD')`
```sql
SELECT provenance() AS tok FROM (
  SELECT DISTINCT true AS b
  FROM dataset_reliable r
  JOIN test_evidence a ON a.dataset = r.dataset
  JOIN test_evidence b ON b.dataset = r.dataset
  WHERE a.disease = 'AD' AND b.disease = 'PD') q;
```

### S4: union of two conjunctive queries sharing tuples
```sql
SELECT provenance() AS tok FROM (
  SELECT true AS b FROM test_evidence e JOIN dataset_organ o ON o.dataset = e.dataset
    WHERE e.disease = 'AD' AND o.organ = 'brain'
  UNION
  SELECT true AS b FROM test_evidence e JOIN dataset_reliable r ON r.dataset = e.dataset
    WHERE e.disease = 'AD') q;
```

### S5: conditional probability P(A | B), as the ratio of two `probability_evaluate` calls
NeuroLang: `ans(PROB) :- (test_evidence(d, g, 'AD') & dataset_reliable(d)) // (test_evidence(d2, g2, 'AD') & dataset_organ(d2, 'brain'))`
```sql
-- token of (A and B)
SELECT provenance() AS tok FROM (SELECT DISTINCT true AS b FROM
  (SELECT DISTINCT true FROM test_evidence e JOIN dataset_reliable r ON r.dataset = e.dataset
     WHERE e.disease = 'AD') a,
  (SELECT DISTINCT true FROM test_evidence e JOIN dataset_organ o ON o.dataset = e.dataset
     WHERE e.disease = 'AD' AND o.organ = 'brain') b) q;
-- token of B
SELECT provenance() AS tok FROM (SELECT DISTINCT true AS b FROM test_evidence e
  JOIN dataset_organ o ON o.dataset = e.dataset
  WHERE e.disease = 'AD' AND o.organ = 'brain') q;
-- one division
SELECT probability_evaluate(:ab) / probability_evaluate(:b);
```
Here the ratio is written by hand in the harness. NeuroLang has `//` for this. ProvSQL 1.14.0 also has its own
conditioning syntax (`a | b` and `cond(a, b)`, from its documentation), which this scaling query does not use.

### S6: expected count: a single statement, no post-processing
NeuroLang: `p(u, PROB) :- test_evidence(d, u, 'AD') & dataset_reliable(d)` followed by a sum.
```sql
SELECT expected(COUNT(*)) FROM (
  SELECT DISTINCT e.gene
  FROM test_evidence e JOIN dataset_reliable r ON r.dataset = e.dataset
  WHERE e.disease = 'AD') g;
```
ProvSQL's `expected` is the only construct here that does what NeuroLang's `EXPECT` does. It has no d4 option, and
`rv_mc_samples = 0` makes it exact or an error.

### U1 and U2: the unsafe queries
```sql
-- U1: R(x), S(x, y), T(y)
SELECT provenance() AS tok FROM (SELECT DISTINCT true AS b
  FROM snp_flag f JOIN snp_causal c ON c.snp = f.snp
  JOIN gene_marker m ON m.gene = c.gene WHERE c.disease = 'AD') q;
```

### Settings

Each run starts its own server, with `SET provsql.rv_mc_samples = 0` (exact or error). The configurations add
`SET provsql.provenance = 'boolean'` or the arguments `'compilation', 'd4'` to `probability_evaluate`. The method that
answered each run is read from `provsql.last_eval_method` (`results/provsql/methods.md`).

## 8. What is not here

- **The agent arm (Part B, Amendment 10):** pre-registered and committed, but its Qwen server is waiting for a GPU
  (estimated start 4 December). There are no answers, accuracy or complexity measures yet. Its measures M1 to M6 and the
  computed / plugged-in / hidden shares are defined in the amendment because the paper's scripts were not available.
- **MayBMS:** not run. Its only release is a 2009 32-bit Linux installer, with no VM or container image.
- **The paper files** (`papers/icml_units_of_evidence/`) do not exist on this machine. To regenerate: Table 4's
  ProvSQL columns from `results/provsql/table4_provsql.md`, and the effective-time figure from
  `results/provsql/curves.csv`.
