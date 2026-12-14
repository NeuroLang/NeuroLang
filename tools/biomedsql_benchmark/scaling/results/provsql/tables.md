### Time, load + infer (s), median of 3; T/O timeout, OOM out of memory, inexact = finite k, answer not exact; · not run; last two columns: real tables, real tables with scaled probabilities

**S1** (uncertain tuples: 100, 243, 929, 3162, 10000, 31623, 100000, 316228, 1000000; real 5979, realscaled 5979)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.15 | 0.16 | 0.15 | 0.17 | 0.23 | 0.40 | 0.84 | 2.20 | 6.08 | 0.18 | 0.18 |  |
| ProbLog (default) | 0.05 | 0.11 | 0.28 | 1.23 | 3.34 | 8.38 | 28 | 89 | 279 | 1.53 | 1.77 |  |
| Scallop exact (default) | 0.03 | 0.07 | 47 | OOM | · | · | · | · | · | · | · | 3162: oom after 660 s |
| Scallop exact (tuned: `k=1000`) | 0.03 | 0.12 | 46 | OOM | · | · | · | · | · | · | · | 3162: oom after 733 s |
| Scallop top-3 (approx.) (default) | 0.02 | 0.03 | 0.04 | 0.05 | 0.13 | 0.37 | 1.15 | 3.75 | 12 | 0.08 | 0.08 |  |
| ProvSQL (default) | 0.04 | 0.05 | 0.13 | 0.35 | 0.99 | 3.00 | 7.78 | 25 | 79 | 0.63 | 0.63 |  |
| ProvSQL (option: `method=compilation`) | 0.35 | 0.38 | 0.92 | 9.16 | 259 | ERR | · | · | · | 71 | 72 | 31623: error after 1390 s |
| ProvSQL (option: `provenance=boolean`) | inexact | 0.12 | 0.38 | 1.52 | 5.66 | 35 | 107 | 205 | 508 | 2.65 | 2.54 |  |

**S2** (uncertain tuples: 100, 243, 929, 3162, 10000, 31623, 100000, 316228, 1000000; real 5979, realscaled 5979)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.37 | 0.49 | 0.30 | 0.30 | 0.33 | 0.59 | 1.03 | 2.74 | 6.66 | 0.39 | 0.30 |  |
| ProbLog (default) | 0.06 | 0.12 | 0.33 | 1.13 | 4.04 | 25 | 193 | T/O | · | 1.18 | 1.19 | 316228: ok 2933 s |
| Scallop exact (default) | 0.03 | 0.04 | 0.32 | 153 | OOM | · | · | · | · | 0.15 | 0.13 | 10000: oom after 642 s |
| Scallop exact (tuned: `k=300`) | 0.04 | 0.04 | 0.32 | inexact | inexact | inexact | inexact | inexact | inexact | 0.12 | 0.13 |  |
| Scallop top-3 (approx.) (default) | 0.06 | 0.04 | 0.04 | 0.08 | 0.20 | 0.55 | 1.93 | 5.83 | 20 | 0.14 | 0.11 |  |
| ProvSQL (default) | 0.04 | 0.05 | 0.12 | 0.34 | 0.99 | 2.96 | 7.68 | 22 | 74 | 0.57 | 0.58 |  |
| ProvSQL (option: `method=compilation`) | 0.10 | 0.12 | 0.24 | 2.14 | 38 | 473 | T/O | · | · | 0.66 | 0.65 | 100000: error after 2374 s |
| ProvSQL (option: `provenance=boolean`) | 0.04 | 0.06 | 0.12 | 0.34 | 0.96 | 2.72 | 8.10 | 23 | 74 | 0.58 | 0.59 |  |

**S3** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.52 | 0.26 | 0.29 | 0.28 | 0.52 | 0.47 | 0.95 | 2.31 | 5.66 | 0.30 | 0.30 |  |
| ProbLog (default) | 0.22 | 0.26 | 2.08 | 14 | 59 | 205 | 699 | OOM | · | 39 | 39 | 316228: oom after 2246 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 470 s |
| Scallop top-3 (approx.) (default) | 0.03 | 0.03 | 0.04 | 0.07 | 0.16 | 0.43 | 1.50 | 4.69 | 16 | 0.10 | 0.10 |  |
| ProvSQL (default) | 0.07 | 1.44 | 80 | T/O | · | · | · | · | · | · | · | 3162: timeout after 7200 s |
| ProvSQL (option: `method=compilation`) | 295 | ERR | · | · | · | · | · | · | · | · | · | 316: error after 2899 s |
| ProvSQL (option: `provenance=boolean`) | 0.05 | 0.06 | 0.13 | 0.35 | 1.01 | 2.95 | 8.82 | 25 | 77 | 0.63 | 0.64 |  |

**S4** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (tuned: `contractions=False`) | 0.51 | 0.52 | 0.52 | 0.53 | 0.59 | 0.73 | 1.28 | 3.04 | 6.43 | 0.55 | 0.56 |  |
| NeuroLang (default) | 0.49 | 0.49 | 0.51 | 0.51 | 0.55 | 0.70 | 1.19 | 2.54 | 5.69 | 0.53 | 0.53 |  |
| ProbLog (default) | 0.08 | 0.11 | 0.30 | 1.12 | 23 | OOM | · | · | · | 2.08 | 2.05 | 31623: oom after 690 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 529 s |
| Scallop top-3 (approx.) (default) | 0.05 | 0.05 | 0.05 | 0.08 | 0.16 | 0.49 | 1.47 | 4.42 | 15 | 0.10 | 0.13 |  |
| ProvSQL (default) | 0.06 | 0.07 | 0.17 | 0.50 | 1.45 | 4.05 | 11 | 31 | 90 | 0.96 | 0.97 |  |
| ProvSQL (option: `method=compilation`) | 0.14 | 0.19 | 1.85 | 17 | T/O | · | · | · | · | T/O | T/O | 10000: timeout after 7200 s |
| ProvSQL (option: `provenance=boolean`) | 0.05 | 0.07 | 0.15 | 0.44 | 1.19 | 3.51 | 9.91 | 29 | 86 | 0.79 | 0.83 |  |

**S5** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (tuned: `contractions=False`) | 1.25 | 0.97 | 0.99 | 1.22 | 1.13 | 1.22 | 1.75 | 3.29 | 7.50 | 1.04 | 1.16 |  |
| NeuroLang (default) | 1.39 | 0.99 | 1.03 | 1.01 | 1.09 | 1.23 | 1.83 | 3.20 | 7.87 | 1.02 | 1.10 |  |
| ProbLog (default) | 0.08 | 0.13 | 0.35 | OOM | · | · | · | · | · | · | · | 3162: oom after 2590 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 610 s |
| Scallop top-3 (approx.) (default) | 0.06 | 0.06 | 0.06 | 0.09 | 0.17 | 0.47 | 1.62 | 4.80 | 16 | 0.12 | 0.12 |  |
| ProvSQL (default) | 0.06 | 0.08 | 0.21 | 0.60 | 1.78 | 5.13 | 15 | 45 | 144 | 1.14 | 1.14 |  |
| ProvSQL (option: `method=compilation`) | 0.23 | 0.86 | mixed | · | · | · | · | · | · | · | · | 1000: error after 4692 s |
| ProvSQL (option: `provenance=boolean`) | 0.06 | 0.07 | 0.15 | 0.43 | 1.23 | 3.66 | 9.44 | 28 | 82 | 0.80 | 0.80 |  |

**S6** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.24 | 0.22 | 0.29 | 0.24 | 0.28 | 0.42 | 0.95 | 2.21 | 5.57 | 0.26 | 0.26 |  |
| ProbLog (default) | 0.09 | 0.11 | 0.30 | 2.86 | OOM | · | · | · | · | OOM | OOM | 10000: oom after 1110 s |
| ProbLog (tuned: `per_answer=True`) | 0.14 | 0.20 | 0.91 | 2.17 | 9.03 | 49 | 357 | T/O | · | 6.00 | 5.89 | 316228: ok 3862 s |
| Scallop exact (default) | 0.05 | 0.03 | 0.05 | 8.26 | OOM | · | · | · | · | OOM | OOM | 10000: oom after 577 s |
| Scallop exact (tuned: `k=10`) | 0.04 | 0.03 | 0.07 | inexact | inexact | inexact | inexact | inexact | inexact | inexact | inexact |  |
| Scallop top-3 (approx.) (default) | 0.05 | 0.04 | 0.06 | 0.10 | 0.20 | 0.58 | 2.14 | 6.42 | 20 | 0.23 | 0.12 |  |
| ProvSQL (default) | 0.07 | 0.10 | 0.24 | 0.71 | 2.03 | 5.19 | 17 | 52 | 156 | 1.23 | 1.14 |  |
| ProvSQL (option: `provenance=boolean`) | 0.07 | 0.10 | 0.26 | 0.79 | 2.23 | 5.69 | 19 | 56 | 175 | 1.26 | 1.26 |  |

**U1** (uncertain tuples: 647, 2103, 6639, 21344, 66986, 213283, 675136, 2135829, 6754123; real 40633, realscaled 40633)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 1643 s |
| ProbLog (default) | 0.39 | OOM | · | · | · | · | · | · | · | · | · | 316: oom after 1429 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 593 s |
| Scallop top-3 (approx.) (default) | 0.05 | 0.19 | 1.50 | 18 | 118 | OOM | · | · | · | 65 | 65 | 31623: oom after 169 s |
| ProvSQL (default) | 0.24 | 10 | OOM | · | · | · | · | · | · | · | · | 1000: oom after 2005 s |
| ProvSQL (option: `method=compilation`) | mixed | · | · | · | · | · | · | · | · | · | · | 100: ok 620 s |
| ProvSQL (option: `provenance=boolean`) | 4.15 | 11 | OOM | · | · | · | · | · | · | · | · | 1000: oom after 1989 s |

**U2** (uncertain tuples: 470, 1444, 4761, 15606, 49245, 156668, 496028, 1569202, 4963320; real 29678, realscaled 29678)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 2.13 | T/O | · | · | · | · | · | · | · | · | · | 316: oom after 3720 s |
| ProbLog (default) | 0.23 | 2.54 | OOM | · | · | · | · | · | · | · | · | 1000: oom after 1119 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 470 s |
| Scallop top-3 (approx.) (default) | 0.08 | 0.05 | 0.10 | 0.25 | 0.87 | 4.22 | 25 | OOM | · | 0.55 | 0.46 | 316228: ok 237 s |
| ProvSQL (default) | 0.94 | 1.62 | 14 | T/O | · | · | · | · | · | · | · | 3162: ok 2013 s |
| ProvSQL (option: `method=compilation`) | 2.50 | OOM | · | · | · | · | · | · | · | · | · | 316: error after 2177 s |
| ProvSQL (option: `provenance=boolean`) | 24 | 1.78 | 14 | T/O | · | · | · | · | · | · | · | 3162: ok 2009 s |

### Largest size finished (all 3 repeats ok and exact) and what ended the chain

| Query | System / options | largest n finished | failing size: status (repeats) |
|---|---|---|---|
| S1 | NeuroLang `default` | 1000000 | all sizes |
| S2 | NeuroLang `default` | 1000000 | all sizes |
| S3 | NeuroLang `default` | 1000000 | all sizes |
| S4 | NeuroLang `contractions=False` | 1000000 | all sizes |
| S4 | NeuroLang `default` | 1000000 | all sizes |
| S5 | NeuroLang `contractions=False` | 1000000 | all sizes |
| S5 | NeuroLang `default` | 1000000 | all sizes |
| S6 | NeuroLang `default` | 1000000 | all sizes |
| U1 | NeuroLang `default` | none | 100: oom (oom,oom,oom) |
| U2 | NeuroLang `default` | 100 | 316: timeout (timeout,timeout,timeout) |
| S1 | ProbLog `default` | 1000000 | all sizes |
| S2 | ProbLog `default` | 100000 | 316228: timeout (timeout,timeout,timeout) |
| S3 | ProbLog `default` | 100000 | 316228: oom (oom,oom,oom) |
| S4 | ProbLog `default` | 10000 | 31623: oom (oom,oom,oom) |
| S5 | ProbLog `default` | 1000 | 3162: oom (oom,oom,oom) |
| S6 | ProbLog `default` | 3162 | 10000: oom (oom,oom,oom) |
| S6 | ProbLog `per_answer=True` | 100000 | 316228: timeout (timeout,timeout,timeout) |
| U1 | ProbLog `default` | 100 | 316: oom (oom,oom,oom) |
| U2 | ProbLog `default` | 316 | 1000: oom (oom,oom,oom) |
| S1 | Scallop exact `default` | 1000 | 3162: oom (oom,oom,oom) |
| S1 | Scallop exact `k=1000` | 1000 | 3162: oom (oom,oom,oom) |
| S2 | Scallop exact `default` | 3162 | 10000: oom (oom,oom,oom) |
| S2 | Scallop exact `k=300` | 1000 | 3162: inexact (ok,ok,ok) |
| S3 | Scallop exact `default` | none | 100: oom (oom,oom,oom) |
| S4 | Scallop exact `default` | none | 100: oom (oom,oom,oom) |
| S5 | Scallop exact `default` | none | 100: oom (oom,oom,oom) |
| S6 | Scallop exact `default` | 3162 | 10000: oom (oom,oom,oom) |
| S6 | Scallop exact `k=10` | 1000 | 3162: inexact (ok,ok,ok) |
| U1 | Scallop exact `default` | none | 100: oom (oom,oom,oom) |
| U2 | Scallop exact `default` | none | 100: oom (oom,oom,oom) |
| S1 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| S2 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| S3 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| S4 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| S5 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| S6 | Scallop top-3 (approx.) `default` | 1000000 | all sizes |
| U1 | Scallop top-3 (approx.) `default` | 10000 | 31623: oom (oom,oom,oom) |
| U2 | Scallop top-3 (approx.) `default` | 100000 | 316228: oom (oom,oom,oom) |
| S1 | ProvSQL `default` | 1000000 | all sizes |
| S1 | ProvSQL `method=compilation` | 10000 | 31623: error (error,error,error) |
| S1 | ProvSQL `provenance=boolean` | 1000000 | 100: inexact (ok,ok,ok) |
| S2 | ProvSQL `default` | 1000000 | all sizes |
| S2 | ProvSQL `method=compilation` | 31623 | 100000: timeout (timeout,timeout,timeout) |
| S2 | ProvSQL `provenance=boolean` | 1000000 | all sizes |
| S3 | ProvSQL `default` | 1000 | 3162: timeout (timeout,timeout,timeout) |
| S3 | ProvSQL `method=compilation` | 100 | 316: error (error,error,error) |
| S3 | ProvSQL `provenance=boolean` | 1000000 | all sizes |
| S4 | ProvSQL `default` | 1000000 | all sizes |
| S4 | ProvSQL `method=compilation` | 3162 | 10000: timeout (timeout,timeout,timeout) |
| S4 | ProvSQL `provenance=boolean` | 1000000 | all sizes |
| S5 | ProvSQL `default` | 1000000 | all sizes |
| S5 | ProvSQL `method=compilation` | 316 | 1000: mixed (timeout,timeout,ok) |
| S5 | ProvSQL `provenance=boolean` | 1000000 | all sizes |
| S6 | ProvSQL `default` | 1000000 | all sizes |
| S6 | ProvSQL `provenance=boolean` | 1000000 | all sizes |
| U1 | ProvSQL `default` | 316 | 1000: oom (oom,oom,oom) |
| U1 | ProvSQL `method=compilation` | none | 100: mixed (timeout,ok,ok) |
| U1 | ProvSQL `provenance=boolean` | 316 | 1000: oom (oom,oom,oom) |
| U2 | ProvSQL `default` | 1000 | 3162: timeout (timeout,timeout,timeout) |
| U2 | ProvSQL `method=compilation` | 100 | 316: oom (oom,oom,oom) |
| U2 | ProvSQL `provenance=boolean` | 1000 | 3162: timeout (timeout,timeout,timeout) |

### Double-cap runs (2 h, 64 GiB; one run at the failing size of each chain)

| Query | System / options | failing size | standard caps (3 repeats) | double cap | wall (s) | peak memory (MB) |
|---|---|---|---|---|---|---|
| S1 | Scallop exact `default` | 3162 | oom (oom,oom,oom) | oom | 660 | 64300 |
| S1 | Scallop exact `k=1000` | 3162 | oom (oom,oom,oom) | oom | 733 | 64046 |
| S1 | ProvSQL `method=compilation` | 31623 | error (error,error,error) | error | 1390 | 1719 |
| S2 | ProbLog `default` | 316228 | timeout (timeout,timeout,timeout) | ok, 2933 s | 2938 | 1913 |
| S2 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 642 | 64299 |
| S2 | ProvSQL `method=compilation` | 100000 | timeout (timeout,timeout,timeout) | error | 2374 | 3812 |
| S3 | ProbLog `default` | 316228 | oom (oom,oom,oom) | oom | 2246 | 64859 |
| S3 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 64245 |
| S3 | ProvSQL `default` | 3162 | timeout (timeout,timeout,timeout) | timeout | 7200 | 119 |
| S3 | ProvSQL `method=compilation` | 316 | error (error,error,error) | error | 2899 | 57799 |
| S4 | ProbLog `default` | 31623 | oom (oom,oom,oom) | oom | 690 | 65328 |
| S4 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 529 | 63760 |
| S4 | ProvSQL `method=compilation` | 10000 | timeout (timeout,timeout,timeout) | timeout | 7200 | 118 |
| S5 | ProbLog `default` | 3162 | oom (oom,oom,oom) | oom | 2590 | 65326 |
| S5 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 610 | 63932 |
| S5 | ProvSQL `method=compilation` | 1000 | mixed (timeout,timeout,ok) | error | 4692 | 58338 |
| S6 | ProbLog `default` | 10000 | oom (oom,oom,oom) | oom | 1110 | 64689 |
| S6 | ProbLog `per_answer=True` | 316228 | timeout (timeout,timeout,timeout) | ok, 3862 s | 3866 | 1211 |
| S6 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 577 | 64185 |
| U1 | NeuroLang `default` | 100 | oom (oom,oom,oom) | oom | 1643 | 59772 |
| U1 | ProbLog `default` | 316 | oom (oom,oom,oom) | oom | 1429 | 65265 |
| U1 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 593 | 60184 |
| U1 | Scallop top-3 (approx.) `default` | 31623 | oom (oom,oom,oom) | oom | 169 | 54089 |
| U1 | ProvSQL `default` | 1000 | oom (oom,oom,oom) | oom | 2005 | 65383 |
| U1 | ProvSQL `method=compilation` | 100 | mixed (timeout,ok,ok) | ok, 620 s | 627 | 9802 |
| U1 | ProvSQL `provenance=boolean` | 1000 | oom (oom,oom,oom) | oom | 1989 | 65384 |
| U2 | NeuroLang `default` | 316 | timeout (timeout,timeout,timeout) | oom | 3720 | 64232 |
| U2 | ProbLog `default` | 1000 | oom (oom,oom,oom) | oom | 1119 | 65327 |
| U2 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 57853 |
| U2 | Scallop top-3 (approx.) `default` | 316228 | oom (oom,oom,oom) | ok, 237 s | 292 | 34915 |
| U2 | ProvSQL `default` | 3162 | timeout (timeout,timeout,timeout) | ok, 2013 s | 2017 | 13449 |
| U2 | ProvSQL `method=compilation` | 316 | oom (oom,oom,oom) | error | 2177 | 57160 |
| U2 | ProvSQL `provenance=boolean` | 3162 | timeout (timeout,timeout,timeout) | ok, 2009 s | 2013 | 15872 |

### Scallop top-3 relative error against the agreed exact answer

| Query | n | tuples | answers | median | max | reference |
|---|---|---|---|---|---|---|
