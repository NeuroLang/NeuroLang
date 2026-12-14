ProvSQL 1.14.0 on the scaling grid (median `load + infer` of 3 repeats; amendment 3).

| Query | Options | completed (largest n: time) | fails at | slope n ≥ 10³ | slope n ≥ 10⁵ | methods at the largest n |
|---|---|---|---|---|---|---|
| S1 | default | 1000000: 79 s | · | 0.92 ± 0.01 (7) | 1.01 ± 0.01 (3) | independent |
| S1 | provenance=boolean (not eligible) | 1000000: 508 s | 100: inexact | 1.06 ± 0.06 (7) | 0.68 ± 0.06 (3) | independent |
| S1 | method=compilation | 10000: 259 s | 31623: error | 2.37 ± 0.30 (3) | · | compilation:d4 |
| S2 | default | 1000000: 74 s | · | 0.91 ± 0.01 (7) | 0.99 ± 0.03 (3) | independent |
| S2 | provenance=boolean (not eligible) | 1000000: 74 s | · | 0.92 ± 0.01 (7) | 0.96 ± 0.04 (3) | sq-rewrite |
| S2 | method=compilation | 31623: 473 s | 100000: timeout | 2.19 ± 0.10 (4) | · | compilation:d4 |
| S3 | default | 1000: 80 s | 3162: timeout | · | · | d-tree,fold |
| S3 | provenance=boolean (not eligible) | 1000000: 77 s | · | 0.92 ± 0.01 (7) | 0.94 ± 0.02 (3) | sq-rewrite |
| S3 | method=compilation | 100: 295 s | 316: error | · | · | compilation:d4 |
| S4 | default | 1000000: 90 s | · | 0.89 ± 0.00 (7) | 0.92 ± 0.00 (3) | cache:tree-decomposition,d-tree,fold,possible-worlds,tree-decomposition |
| S4 | provenance=boolean (not eligible) | 1000000: 86 s | · | 0.91 ± 0.00 (7) | 0.94 ± 0.01 (3) | cache:tree-decomposition,d-tree,fold,possible-worlds,tree-decomposition |
| S4 | method=compilation | 3162: 17 s | 10000: timeout | · | · | compilation:d4 |
| S5 | default | 1000000: 144 s | · | 0.93 ± 0.01 (7) | 0.98 ± 0.02 (3) | independent,tree-decomposition |
| S5 | provenance=boolean (not eligible) | 1000000: 82 s | · | 0.90 ± 0.01 (7) | 0.94 ± 0.01 (3) | cache:tree-decomposition,sq-rewrite,tree-decomposition |
| S5 | method=compilation | 316: 0.86 s | 1000: mixed | · | · | compilation:d4 |
| S6 | default | 1000000: 156 s | · | 0.93 ± 0.01 (7) | 0.95 ± 0.00 (3) | independent,possible-worlds,sieve |
| S6 | provenance=boolean (not eligible) | 1000000: 175 s | · | 0.93 ± 0.01 (7) | 0.97 ± 0.01 (3) | possible-worlds,sieve,sq-rewrite |
| U1 | default | 316: 10 s | 1000: oom | · | · | d-tree,fold,sieve |
| U1 | provenance=boolean (not eligible) | 316: 11 s | 1000: oom | · | · | d-tree,fold,sieve |
| U1 | method=compilation | none | 100: mixed | · | · | · |
| U2 | default | 1000: 14 s | 3162: timeout | · | · | d-tree |
| U2 | provenance=boolean (not eligible) | 1000: 14 s | 3162: timeout | · | · | d-tree |
| U2 | method=compilation | 100: 2.50 s | 316: oom | · | · | compilation:d4 |
