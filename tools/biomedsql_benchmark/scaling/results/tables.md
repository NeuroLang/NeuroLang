### Time, load + infer (s), median of 3; T/O timeout, OOM out of memory, inexact = finite k, answer not exact; · not run; last two columns: real tables, real tables with scaled probabilities

**S1** (uncertain tuples: 100, 243, 929, 3162, 10000, 31623, 100000, 316228, 1000000; real 5979, realscaled 5979)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.15 | 0.16 | 0.15 | 0.17 | 0.23 | 0.40 | 0.84 | 2.20 | 6.08 | 0.18 | 0.18 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 0.54 | 0.53 | 0.53 | 0.54 | 0.63 | 0.77 | 1.21 | 2.55 | 6.70 | 0.61 | 0.61 |  |
| ProbLog (default) | 0.05 | 0.11 | 0.28 | 1.23 | 3.34 | 8.38 | 28 | 89 | 279 | 1.53 | 1.77 |  |
| Scallop exact (default) | 0.03 | 0.07 | 47 | OOM | · | · | · | · | · | · | · | 3162: oom after 660 s |
| Scallop exact (tuned: `k=1000`) | 0.03 | 0.12 | 46 | OOM | · | · | · | · | · | · | · | 3162: oom after 733 s |
| Scallop top-3 (approx.) (default) | 0.02 | 0.03 | 0.04 | 0.05 | 0.13 | 0.37 | 1.15 | 3.75 | 12 | 0.08 | 0.08 |  |

**S2** (uncertain tuples: 100, 243, 929, 3162, 10000, 31623, 100000, 316228, 1000000; real 5979, realscaled 5979)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.37 | 0.49 | 0.30 | 0.30 | 0.33 | 0.59 | 1.03 | 2.74 | 6.66 | 0.39 | 0.30 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 0.65 | 0.66 | 0.70 | 0.71 | 0.77 | 0.92 | 1.45 | 2.91 | 7.40 | 0.74 | 0.75 |  |
| ProbLog (default) | 0.06 | 0.12 | 0.33 | 1.13 | 4.04 | 25 | 193 | T/O | · | 1.18 | 1.19 | 316228: ok 2933 s |
| Scallop exact (default) | 0.03 | 0.04 | 0.32 | 153 | OOM | · | · | · | · | 0.15 | 0.13 | 10000: oom after 642 s |
| Scallop exact (tuned: `k=300`) | 0.04 | 0.04 | 0.32 | inexact | inexact | inexact | inexact | inexact | inexact | 0.12 | 0.13 |  |
| Scallop top-3 (approx.) (default) | 0.06 | 0.04 | 0.04 | 0.08 | 0.20 | 0.55 | 1.93 | 5.83 | 20 | 0.14 | 0.11 |  |

**S3** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.52 | 0.26 | 0.29 | 0.28 | 0.52 | 0.47 | 0.95 | 2.31 | 5.66 | 0.30 | 0.30 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 0.64 | 0.64 | 0.68 | 0.78 | 0.75 | 0.89 | 1.34 | 2.65 | 6.36 | 0.69 | 0.71 |  |
| ProbLog (default) | 0.22 | 0.26 | 2.08 | 14 | 59 | 205 | 699 | OOM | · | 39 | 39 | 316228: oom after 2246 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 470 s |
| Scallop top-3 (approx.) (default) | 0.03 | 0.03 | 0.04 | 0.07 | 0.16 | 0.43 | 1.50 | 4.69 | 16 | 0.10 | 0.10 |  |

**S4** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (tuned: `contractions=False`) | 0.51 | 0.52 | 0.52 | 0.53 | 0.59 | 0.73 | 1.28 | 3.04 | 6.43 | 0.55 | 0.56 |  |
| NeuroLang (tuned: `contractions=False`), at 2658dd8 (superseded) | 0.96 | 1.01 | 0.94 | 0.96 | 1.38 | 1.14 | 1.71 | 3.09 | 6.32 | 1.02 | 1.05 |  |
| NeuroLang (default) | 0.49 | 0.49 | 0.51 | 0.51 | 0.55 | 0.70 | 1.19 | 2.54 | 5.69 | 0.53 | 0.53 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 0.93 | 1.17 | 0.94 | 0.95 | 1.00 | 1.13 | 1.67 | 2.63 | 6.51 | 0.98 | 0.97 |  |
| ProbLog (default) | 0.08 | 0.11 | 0.30 | 1.12 | 23 | OOM | · | · | · | 2.08 | 2.05 | 31623: oom after 690 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 529 s |
| Scallop top-3 (approx.) (default) | 0.05 | 0.05 | 0.05 | 0.08 | 0.16 | 0.49 | 1.47 | 4.42 | 15 | 0.10 | 0.13 |  |

**S5** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (tuned: `contractions=False`) | 1.25 | 0.97 | 0.99 | 1.22 | 1.13 | 1.22 | 1.75 | 3.29 | 7.50 | 1.04 | 1.16 |  |
| NeuroLang (tuned: `contractions=False`), at 2658dd8 (superseded) | 1.48 | 1.41 | 1.67 | 1.42 | 1.47 | 1.66 | 2.19 | 3.56 | 8.10 | 1.55 | 1.48 |  |
| NeuroLang (default) | 1.39 | 0.99 | 1.03 | 1.01 | 1.09 | 1.23 | 1.83 | 3.20 | 7.87 | 1.02 | 1.10 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 1.42 | 1.40 | 1.47 | 1.43 | 1.51 | 1.62 | 2.23 | 3.63 | 7.83 | 1.50 | 1.47 |  |
| ProbLog (default) | 0.08 | 0.13 | 0.35 | OOM | · | · | · | · | · | · | · | 3162: oom after 2590 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 610 s |
| Scallop top-3 (approx.) (default) | 0.06 | 0.06 | 0.06 | 0.09 | 0.17 | 0.47 | 1.62 | 4.80 | 16 | 0.12 | 0.12 |  |

**S6** (uncertain tuples: 104, 247, 934, 3177, 10047, 31771, 100468, 317709, 1004683; real 6007, realscaled 6007)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 0.24 | 0.22 | 0.29 | 0.24 | 0.28 | 0.42 | 0.95 | 2.21 | 5.57 | 0.26 | 0.26 |  |
| NeuroLang (default), at 2658dd8 (superseded) | 0.63 | 0.60 | 0.66 | 0.67 | 0.76 | 0.85 | 1.40 | 2.93 | 6.78 | 0.70 | 0.68 |  |
| ProbLog (default) | 0.09 | 0.11 | 0.30 | 2.86 | OOM | · | · | · | · | OOM | OOM | 10000: oom after 1110 s |
| ProbLog (tuned: `per_answer=True`) | 0.14 | 0.20 | 0.91 | 2.17 | 9.03 | 49 | 357 | T/O | · | 6.00 | 5.89 | 316228: ok 3862 s |
| Scallop exact (default) | 0.05 | 0.03 | 0.05 | 8.26 | OOM | · | · | · | · | OOM | OOM | 10000: oom after 577 s |
| Scallop exact (tuned: `k=10`) | 0.04 | 0.03 | 0.07 | inexact | inexact | inexact | inexact | inexact | inexact | inexact | inexact |  |
| Scallop top-3 (approx.) (default) | 0.05 | 0.04 | 0.06 | 0.10 | 0.20 | 0.58 | 2.14 | 6.42 | 20 | 0.23 | 0.12 |  |

**U1** (uncertain tuples: 647, 2103, 6639, 21344, 66986, 213283, 675136, 2135829, 6754123; real 40633, realscaled 40633)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 1643 s |
| NeuroLang (default), at 2658dd8 (superseded) | OOM | · | · | · | · | · | · | · | · | · | · |  |
| ProbLog (default) | 0.39 | OOM | · | · | · | · | · | · | · | · | · | 316: oom after 1429 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 593 s |
| Scallop top-3 (approx.) (default) | 0.05 | 0.19 | 1.50 | 18 | 118 | OOM | · | · | · | 65 | 65 | 31623: oom after 169 s |

**U2** (uncertain tuples: 470, 1444, 4761, 15606, 49245, 156668, 496028, 1569202, 4963320; real 29678, realscaled 29678)

| System / options | n=100 | n=316 | n=1000 | n=3162 | n=10000 | n=31623 | n=100000 | n=316228 | n=1000000 | real | realscaled | cap2 (2 h, 64 GiB) at failing size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NeuroLang (default) | 2.13 | T/O | · | · | · | · | · | · | · | · | · | 316: oom after 3720 s |
| NeuroLang (default), at 2658dd8 (superseded) | 2.46 | T/O | · | · | · | · | · | · | · | · | · |  |
| ProbLog (default) | 0.23 | 2.54 | OOM | · | · | · | · | · | · | · | · | 1000: oom after 1119 s |
| Scallop exact (default) | OOM | · | · | · | · | · | · | · | · | · | · | 100: oom after 470 s |
| Scallop top-3 (approx.) (default) | 0.08 | 0.05 | 0.10 | 0.25 | 0.87 | 4.22 | 25 | OOM | · | 0.55 | 0.46 | 316228: ok 237 s |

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

### Double-cap runs (2 h, 64 GiB; one run at the failing size of each chain)

| Query | System / options | failing size | standard caps (3 repeats) | double cap | wall (s) | peak memory (MB) |
|---|---|---|---|---|---|---|
| S1 | Scallop exact `default` | 3162 | oom (oom,oom,oom) | oom | 660 | 64300 |
| S1 | Scallop exact `k=1000` | 3162 | oom (oom,oom,oom) | oom | 733 | 64046 |
| S2 | ProbLog `default` | 316228 | timeout (timeout,timeout,timeout) | ok, 2933 s | 2938 | 1913 |
| S2 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 642 | 64299 |
| S3 | ProbLog `default` | 316228 | oom (oom,oom,oom) | oom | 2246 | 64859 |
| S3 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 64245 |
| S4 | ProbLog `default` | 31623 | oom (oom,oom,oom) | oom | 690 | 65328 |
| S4 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 529 | 63760 |
| S5 | ProbLog `default` | 3162 | oom (oom,oom,oom) | oom | 2590 | 65326 |
| S5 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 610 | 63932 |
| S6 | ProbLog `default` | 10000 | oom (oom,oom,oom) | oom | 1110 | 64689 |
| S6 | ProbLog `per_answer=True` | 316228 | timeout (timeout,timeout,timeout) | ok, 3862 s | 3866 | 1211 |
| S6 | Scallop exact `default` | 10000 | oom (oom,oom,oom) | oom | 577 | 64185 |
| U1 | NeuroLang `default` | 100 | oom (oom,oom,oom) | oom | 1643 | 59772 |
| U1 | ProbLog `default` | 316 | oom (oom,oom,oom) | oom | 1429 | 65265 |
| U1 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 593 | 60184 |
| U1 | Scallop top-3 (approx.) `default` | 31623 | oom (oom,oom,oom) | oom | 169 | 54089 |
| U2 | NeuroLang `default` | 316 | timeout (timeout,timeout,timeout) | oom | 3720 | 64232 |
| U2 | ProbLog `default` | 1000 | oom (oom,oom,oom) | oom | 1119 | 65327 |
| U2 | Scallop exact `default` | 100 | oom (oom,oom,oom) | oom | 470 | 57853 |
| U2 | Scallop top-3 (approx.) `default` | 316228 | oom (oom,oom,oom) | ok, 237 s | 292 | 34915 |

### Scallop top-3 relative error against the agreed exact answer

| Query | n | tuples | answers | median | max | reference |
|---|---|---|---|---|---|---|
| S1 | 100 | 100 | 6 | 0.163 | 0.636 | neurolang:default |
| S1 | 316 | 243 | 6 | 0.662 | 0.834 | neurolang:default |
| S1 | 1000 | 929 | 6 | 0.88 | 0.954 | neurolang:default |
| S1 | 3162 | 3162 | 6 | 0.963 | 0.987 | neurolang:default |
| S1 | 10000 | 10000 | 6 | 0.987 | 0.996 | neurolang:default |
| S1 | 31623 | 31623 | 6 | 0.996 | 0.999 | neurolang:default |
| S1 | 100000 | 100000 | 6 | 0.999 | 1 | neurolang:default |
| S1 | 316228 | 316228 | 6 | 1 | 1 | neurolang:default |
| S1 | 1000000 | 1000000 | 6 | 1 | 1 | neurolang:default |
| S1 | real | 5979 | 6 | 0 | 0.76 | neurolang:default |
| S1 | realscaled | 5979 | 6 | 0.973 | 0.993 | neurolang:default |
| S2 | 100 | 100 | 1 | 0.546 | 0.546 | neurolang:default |
| S2 | 316 | 243 | 1 | 0.785 | 0.785 | neurolang:default |
| S2 | 1000 | 929 | 1 | 0.931 | 0.931 | neurolang:default |
| S2 | 3162 | 3162 | 1 | 0.981 | 0.981 | neurolang:default |
| S2 | 10000 | 10000 | 1 | 0.995 | 0.995 | neurolang:default |
| S2 | 31623 | 31623 | 1 | 0.998 | 0.998 | neurolang:default |
| S2 | 100000 | 100000 | 1 | 1 | 1 | neurolang:default |
| S2 | 316228 | 316228 | 1 | 1 | 1 | neurolang:default |
| S2 | 1000000 | 1000000 | 1 | 1 | 1 | neurolang:default |
| S2 | real | 5979 | 1 | 0 | 0 | neurolang:default |
| S2 | realscaled | 5979 | 1 | 0.882 | 0.882 | neurolang:default |
| S3 | 100 | 104 | 1 | 0.906 | 0.906 | neurolang:default |
| S3 | 316 | 247 | 1 | 0.976 | 0.976 | neurolang:default |
| S3 | 1000 | 934 | 1 | 0.998 | 0.998 | neurolang:default |
| S3 | 3162 | 3177 | 1 | 1 | 1 | neurolang:default |
| S3 | 10000 | 10047 | 1 | 1 | 1 | neurolang:default |
| S3 | 31623 | 31771 | 1 | 1 | 1 | neurolang:default |
| S3 | 100000 | 100468 | 1 | 1 | 1 | neurolang:default |
| S3 | 316228 | 317709 | 1 | 1 | 1 | neurolang:default |
| S3 | 1000000 | 1004683 | 1 | 1 | 1 | neurolang:default |
| S3 | real | 6007 | 1 | 0.1 | 0.1 | neurolang:default |
| S3 | realscaled | 6007 | 1 | 1 | 1 | neurolang:default |
| S4 | 100 | 104 | 1 | 0.617 | 0.617 | neurolang:default |
| S4 | 316 | 247 | 1 | 0.828 | 0.828 | neurolang:default |
| S4 | 1000 | 934 | 1 | 0.952 | 0.952 | neurolang:default |
| S4 | 3162 | 3177 | 1 | 0.986 | 0.986 | neurolang:default |
| S4 | 10000 | 10047 | 1 | 0.996 | 0.996 | neurolang:default |
| S4 | 31623 | 31771 | 1 | 0.999 | 0.999 | neurolang:default |
| S4 | 100000 | 100468 | 1 | 1 | 1 | neurolang:default |
| S4 | 316228 | 317709 | 1 | 1 | 1 | neurolang:default |
| S4 | 1000000 | 1004683 | 1 | 1 | 1 | neurolang:default |
| S4 | real | 6007 | 1 | 0 | 0 | neurolang:default |
| S4 | realscaled | 6007 | 1 | 0.993 | 0.993 | neurolang:default |
| S5 | 100 | 104 | 1 | 0.036 | 0.036 | neurolang:default |
| S5 | 316 | 247 | 1 | 0.0407 | 0.0407 | neurolang:default |
| S5 | 1000 | 934 | 1 | 0.042 | 0.042 | neurolang:default |
| S5 | 3162 | 3177 | 1 | 0.0561 | 0.0561 | neurolang:default |
| S5 | 10000 | 10047 | 1 | 0.066 | 0.066 | neurolang:default |
| S5 | 31623 | 31771 | 1 | 0.0666 | 0.0666 | neurolang:default |
| S5 | 100000 | 100468 | 1 | 0.0682 | 0.0682 | neurolang:default |
| S5 | 316228 | 317709 | 1 | 0.0686 | 0.0686 | neurolang:default |
| S5 | 1000000 | 1004683 | 1 | 0.0688 | 0.0688 | neurolang:default |
| S5 | real | 6007 | 1 | 0.1 | 0.1 | neurolang:default |
| S5 | realscaled | 6007 | 1 | 0.06 | 0.06 | neurolang:default |
| S6 | 100 | 104 | 32 | 0 | 0.203 | NeuroLang per gene |
| S6 | 316 | 247 | 60 | 0 | 0.0623 | NeuroLang per gene |
| S6 | 1000 | 934 | 210 | 0 | 0.372 | NeuroLang per gene |
| S6 | 3162 | 3177 | 696 | 0 | 0.678 | NeuroLang per gene |
| S6 | 10000 | 10047 | 1990 | 0 | 0.708 | NeuroLang per gene |
| S6 | 31623 | 31771 | 6297 | 0 | 0.796 | NeuroLang per gene |
| S6 | 100000 | 100468 | 20888 | 0 | 0.818 | NeuroLang per gene |
| S6 | 316228 | 317709 | 64919 | 0 | 0.859 | NeuroLang per gene |
| S6 | 1000000 | 1004683 | 206113 | 0 | 0.847 | NeuroLang per gene |
| S6 | real | 6007 | 1096 | 0 | 0.736 | NeuroLang per gene |
| S6 | realscaled | 6007 | 1096 | 0 | 0.858 | NeuroLang per gene |
| U1 | 100 | 647 | 1 | 0.974 | 0.974 | problog:default |
| U1 | 316 | 2103 | · | · | · | None |
| U1 | 1000 | 6639 | · | · | · | None |
| U1 | 3162 | 21344 | · | · | · | None |
| U1 | 10000 | 66986 | · | · | · | None |
| U1 | real | 40633 | · | · | · | None |
| U1 | realscaled | 40633 | · | · | · | None |
| U2 | 100 | 470 | 1 | 0.945 | 0.945 | neurolang:default |
| U2 | 316 | 1444 | 1 | 0.977 | 0.977 | problog:default |
| U2 | 1000 | 4761 | · | · | · | None |
| U2 | 3162 | 15606 | · | · | · | None |
| U2 | 10000 | 49245 | · | · | · | None |
| U2 | 31623 | 156668 | · | · | · | None |
| U2 | 100000 | 496028 | · | · | · | None |
| U2 | real | 29678 | · | · | · | None |
| U2 | realscaled | 29678 | · | · | · | None |
