Run facts (this amendment's 11 cells, 1545 records): LLM errors 0, HTTP retries 0, no answer 0, reruns 0; questions with a reply cut at max_tokens: qwen-3.8-27b A orig S1 4 (3 of them right); qwen-3.8-27b B fresh S4 1 (1 of them right); qwen-3.8-27b B fresh S1 2 (1 of them right); Sonnet S4 cost 1.48 + 1.54 + 1.47 USD; client time 20.2 hours summed over the cells.

- Sonnet 5.5 run A: S4 - S1: S4 only right 1, other only right 13
- Sonnet 5.5 run A: S4 - S2: S4 only right 0, other only right 17
- qwen-3.8-27b run A: S4 - S1: S4 only right 9, other only right 8
- qwen-3.8-27b run A: S4 - S2: S4 only right 3, other only right 10
- qwen-3.8-27b run B fresh: S4 - S2 (QG): S4 only right 3, other only right 10
- qwen-3.8-27b run B fresh: S4 - S1: S4 only right 12, other only right 4
- M5=0&IS=0 gap of S4 to the Datalog arm, over the 6 comparisons: -99 to -79 points; highest 90% upper bound of S4 - Datalog: +0.000
- Sonnet 5.5 A orig S4: 0 of 18 wrong answers printed the gold in their stdout
- Sonnet 5.5 B orig S4: 0 of 14 wrong answers printed the gold in their stdout
- Sonnet 5.5 B fresh S4: 0 of 9 wrong answers printed the gold in their stdout
- qwen-3.8-27b A orig S4: 0 of 14 wrong answers printed the gold in their stdout
- qwen-3.8-27b B orig S4: 0 of 14 wrong answers printed the gold in their stdout
- qwen-3.8-27b B fresh S4: 0 of 10 wrong answers printed the gold in their stdout

| cell | n | correct | P1 | P2 | P3 | P4 | P5 | P6 | P7 | no answer | LLM errors | rejected submits | calls | s / question | output tokens (reasoning) | USD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sonnet 5.5 A orig S4 (sonnet-s4a-original) | 143 | 125 (0.874 [0.77, 0.96]) | 18/18 | 13/18 | 17/18 | 17/26 | 22/24 | 21/21 | 17/18 | 0 | 0 | 1 | 2.5 | 9 | 685 (310) | 1.48 |
| Sonnet 5.5 A orig S1 (.) | 143 | 137 (0.958 [0.91, 0.99]) | 18/18 | 15/18 | 18/18 | 25/26 | 23/24 | 20/21 | 18/18 | 0 | 0 | 0 | 2.1 | 8 | 866 (364) | 1.63 |
| Sonnet 5.5 A orig S2 (.) | 143 | 142 (0.993 [0.98, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 23/24 | 21/21 | 18/18 | 0 | 0 | 0 | 3.4 | 88 | 876 (327) | 2.01 |
| Sonnet 5.5 A orig S2m (sonnet-master) | 143 | 143 (1.000 [1.00, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 21/21 | 18/18 | 0 | 0 | 0 | 2.8 | 71 | 643 (212) | 1.46 |
| Sonnet 5.5 B orig S4 (sonnet-s4b-original) | 143 | 129 (0.902 [0.82, 0.97]) | 17/18 | 14/18 | 17/18 | 23/26 | 23/24 | 20/21 | 15/18 | 0 | 0 | 3 | 2.2 | 9 | 749 (280) | 1.54 |
| Sonnet 5.5 B fresh S4 (sonnet-s4b-fresh) | 136 | 127 (0.934 [0.87, 0.98]) | 18/18 | 14/18 | 17/18 | 21/22 | 24/24 | 16/18 | 17/18 | 0 | 0 | 6 | 2.2 | 9 | 767 (300) | 1.47 |
| Sonnet 5.5 B orig S2 (sonnet-guidance) | 143 | 143 (1.000 [1.00, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 21/21 | 18/18 | 0 | 0 | 0 | 3.1 | 69 | 592 (143) | 1.47 |
| qwen-3.8-27b A orig S4 (qwen38-27b-ilaas-s4a-original) | 143 | 129 (0.902 [0.83, 0.96]) | 18/18 | 18/18 | 18/18 | 25/26 | 19/24 | 14/21 | 17/18 | 0 | 0 | 2 | 3.3 | 14 | 1370 (933) | 0.00 |
| qwen-3.8-27b A orig S1 (qwen38-27b-ilaas-s1-original) | 143 | 128 (0.895 [0.80, 0.97]) | 18/18 | 18/18 | 17/18 | 23/26 | 23/24 | 13/21 | 16/18 | 0 | 0 | 0 | 3.4 | 37 | 1962 (1538) | 0.00 |
| qwen-3.8-27b A orig S2 (qwen38-27b-ilaas-q0-original) | 143 | 136 (0.951 [0.86, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 23/24 | 15/21 | 18/18 | 0 | 0 | 0 | 4.8 | 132 | 1756 (1331) | 0.00 |
| qwen-3.8-27b B orig S4 (qwen38-27b-ilaas-s4b-original) | 143 | 129 (0.902 [0.84, 0.96]) | 18/18 | 18/18 | 18/18 | 25/26 | 18/24 | 17/21 | 15/18 | 0 | 0 | 16 | 3.3 | 17 | 1591 (1026) | 0.00 |
| qwen-3.8-27b B fresh S4 (qwen38-27b-ilaas-s4b-fresh) | 136 | 126 (0.926 [0.88, 0.97]) | 18/18 | 17/18 | 18/18 | 21/22 | 21/24 | 14/18 | 17/18 | 0 | 0 | 15 | 3.4 | 18 | 1722 (1093) | 0.00 |
| qwen-3.8-27b B fresh S1 (qwen38-27b-ilaas-s1-fresh) | 136 | 118 (0.868 [0.76, 0.96]) | 18/18 | 18/18 | 18/18 | 22/22 | 17/24 | 8/18 | 17/18 | 0 | 0 | 0 | 3.4 | 20 | 1751 (1358) | 0.00 |
| qwen-3.8-27b B orig S2 (qwen38-27b-ilaas-qg-original) | 143 | 141 (0.986 [0.96, 1.00]) | 18/18 | 18/18 | 18/18 | 26/26 | 24/24 | 19/21 | 18/18 | 0 | 0 | 0 | 4.5 | 125 | 1344 (957) | 0.00 |
| qwen-3.8-27b B fresh S2 (qwen38-27b-ilaas-qg-fresh) | 136 | 133 (0.978 [0.94, 1.00]) | 18/18 | 17/18 | 18/18 | 22/22 | 24/24 | 16/18 | 18/18 | 0 | 0 | 0 | 4.3 | 128 | 1240 (871) | 0.00 |
| qwen-3.8-27b B orig S1 (qwen38-27b-ilaas-s1-original) | 143 | 128 (0.895 [0.80, 0.97]) | 18/18 | 18/18 | 17/18 | 23/26 | 23/24 | 13/21 | 16/18 | 0 | 0 | 0 | 3.4 | 37 | 1962 (1538) | 0.00 |
| Sonnet 5.5 B orig S1 (.) | 143 | 137 (0.958 [0.91, 0.99]) | 18/18 | 15/18 | 18/18 | 25/26 | 23/24 | 20/21 | 18/18 | 0 | 0 | 0 | 2.1 | 8 | 866 (364) | 1.63 |

| comparison | n | accuracy | difference [95%] | 90% (TOST +-0.05) | McNemar (S4 only / other only, p) | M5>0 diff | IS>0 diff | M5=0&IS=0 diff |
|---|---|---|---|---|---|---|---|---|
| **Sonnet 5.5 run A: S4 - S1** | 143 | 0.874 vs 0.958 | -0.084 [-0.159, -0.021] | [-0.147, -0.028] not equivalent | 1 / 13, p = 0.00183 | +0.559 [+0.44, +0.68] | +0.629 [+0.50, +0.75] | -0.685 [-0.81, -0.55] |
| **Sonnet 5.5 run A: S4 - S2** | 143 | 0.874 vs 0.993 | -0.119 [-0.223, -0.035] | [-0.204, -0.047] not equivalent | 0 / 17, p = 1.53e-05 | +0.476 [+0.30, +0.64] | +0.839 [+0.71, +0.94] | -0.790 [-0.94, -0.62] |
| **qwen-3.8-27b run A: S4 - S1** | 143 | 0.902 vs 0.895 | +0.007 [-0.041, +0.057] | [-0.034, +0.049] equivalent | 9 / 8, p = 1 | +0.524 [+0.41, +0.63] | +0.245 [+0.14, +0.35] | -0.350 [-0.47, -0.24] |
| **qwen-3.8-27b run A: S4 - S2** | 143 | 0.902 vs 0.951 | -0.049 [-0.110, +0.007] | [-0.100, +0.000] not equivalent | 3 / 10, p = 0.0923 | +0.755 [+0.62, +0.88] | +0.748 [+0.62, +0.86] | -0.881 [-0.97, -0.78] |
| Sonnet 5.5 run A: S4 - S2 on master (amendment 5 run A) | 143 | 0.874 vs 1.000 | -0.126 [-0.230, -0.041] | [-0.211, -0.051] not equivalent | 0 / 18, p = 7.63e-06 | +0.503 [+0.33, +0.67] | +0.916 [+0.85, +0.97] | -0.874 [-1.00, -0.72] |
| **qwen-3.8-27b run B fresh: S4 - S2 (QG)** | 136 | 0.926 vs 0.978 | -0.051 [-0.110, +0.000] | [-0.101, -0.007] not equivalent | 3 / 10, p = 0.0923 | +0.875 [+0.73, +1.00] | +0.029 [-0.01, +0.07] | -0.868 [-0.99, -0.72] |
| **qwen-3.8-27b run B fresh: S4 - S1** | 136 | 0.926 vs 0.868 | +0.059 [-0.008, +0.140] | [+0.000, +0.125] not equivalent | 12 / 4, p = 0.0768 | +0.596 [+0.46, +0.72] | -0.471 [-0.62, -0.32] | -0.331 [-0.47, -0.20] |
| qwen-3.8-27b run B original: S4 - S2 (QG) | 143 | 0.902 vs 0.986 | -0.084 [-0.143, -0.034] | [-0.132, -0.041] not equivalent | 1 / 13, p = 0.00183 | +0.874 [+0.74, +0.98] | +0.021 [-0.01, +0.06] | -0.867 [-0.97, -0.74] |
| qwen-3.8-27b run B original: S4 - S1 | 143 | 0.902 vs 0.895 | +0.007 [-0.060, +0.089] | [-0.050, +0.075] not equivalent | 11 / 10, p = 1 | +0.629 [+0.52, +0.73] | -0.490 [-0.62, -0.35] | -0.322 [-0.45, -0.21] |
| Sonnet 5.5 run B original: S4 - S2 (run B of amendment 5) | 143 | 0.902 vs 1.000 | -0.098 [-0.181, -0.029] | [-0.167, -0.041] not equivalent | 0 / 14, p = 0.000122 | +1.000 [+1.00, +1.00] | +0.098 [+0.03, +0.19] | -0.993 [-1.00, -0.98] |
| Sonnet 5.5 run B original: S4 - S1 | 143 | 0.902 vs 0.958 | -0.056 [-0.116, -0.007] | [-0.106, -0.014] not equivalent | 2 / 10, p = 0.0386 | +0.930 [+0.87, +0.97] | -0.182 [-0.34, -0.03] | -0.685 [-0.81, -0.55] |

| cell | answered | M5>0 | IS>0 | M5=0 and IS=0 | IS_num>0 | one expression | Halstead volume | McCabe |
|---|---|---|---|---|---|---|---|---|
| Sonnet 5.5 A orig S4 | 143 | 0.629 [0.49, 0.76] | 0.916 [0.85, 0.97] | 0.000 [0.00, 0.00] | 0.909 [0.84, 0.97] | 0.000 [0.00, 0.00] | 44.9 | 1.67 |
| Sonnet 5.5 A orig S1 | 143 | 0.070 [0.03, 0.13] | 0.287 [0.17, 0.41] | 0.685 [0.55, 0.81] | 0.035 [0.01, 0.07] |  |  | |
| Sonnet 5.5 A orig S2 | 143 | 0.154 [0.04, 0.31] | 0.077 [0.00, 0.19] | 0.790 [0.62, 0.94] | 0.014 [0.00, 0.04] |  |  | |
| Sonnet 5.5 A orig S2m | 143 | 0.126 [0.00, 0.28] | 0.000 [0.00, 0.00] | 0.874 [0.72, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| Sonnet 5.5 B orig S4 | 143 | 1.000 [1.00, 1.00] | 0.105 [0.04, 0.19] | 0.000 [0.00, 0.00] | 0.098 [0.03, 0.18] | 0.000 [0.00, 0.00] | 75.5 | 4.23 |
| Sonnet 5.5 B fresh S4 | 136 | 0.985 [0.96, 1.00] | 0.066 [0.01, 0.13] | 0.015 [0.00, 0.04] | 0.059 [0.01, 0.12] | 0.015 [0.00, 0.04] | 73.3 | 3.79 |
| Sonnet 5.5 B orig S2 | 143 | 0.000 [0.00, 0.00] | 0.007 [0.00, 0.02] | 0.993 [0.98, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b A orig S4 | 143 | 0.769 [0.63, 0.89] | 0.769 [0.64, 0.88] | 0.091 [0.00, 0.20] | 0.720 [0.59, 0.84] | 0.098 [0.00, 0.21] | 53.5 | 2.21 |
| qwen-3.8-27b A orig S1 | 143 | 0.245 [0.17, 0.32] | 0.524 [0.38, 0.66] | 0.441 [0.30, 0.58] | 0.245 [0.17, 0.33] |  |  | |
| qwen-3.8-27b A orig S2 | 143 | 0.014 [0.00, 0.04] | 0.021 [0.00, 0.04] | 0.972 [0.94, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B orig S4 | 143 | 0.874 [0.74, 0.98] | 0.035 [0.01, 0.07] | 0.119 [0.01, 0.25] | 0.021 [0.00, 0.05] | 0.112 [0.00, 0.24] | 81.6 | 5.54 |
| qwen-3.8-27b B fresh S4 | 136 | 0.875 [0.73, 1.00] | 0.037 [0.01, 0.07] | 0.125 [0.00, 0.27] | 0.022 [0.00, 0.04] | 0.125 [0.00, 0.27] | 83.7 | 5.40 |
| qwen-3.8-27b B fresh S1 | 136 | 0.279 [0.18, 0.38] | 0.507 [0.35, 0.66] | 0.456 [0.31, 0.61] | 0.235 [0.14, 0.34] |  |  | |
| qwen-3.8-27b B orig S2 | 143 | 0.000 [0.00, 0.00] | 0.014 [0.00, 0.03] | 0.986 [0.97, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B fresh S2 | 136 | 0.000 [0.00, 0.00] | 0.007 [0.00, 0.02] | 0.993 [0.98, 1.00] | 0.000 [0.00, 0.00] |  |  | |
| qwen-3.8-27b B orig S1 | 143 | 0.245 [0.17, 0.32] | 0.524 [0.38, 0.66] | 0.441 [0.30, 0.58] | 0.245 [0.17, 0.33] |  |  | |
| Sonnet 5.5 B orig S1 | 143 | 0.070 [0.03, 0.13] | 0.287 [0.17, 0.41] | 0.685 [0.55, 0.81] | 0.035 [0.01, 0.07] |  |  | |

S1, classes of the final SQL (`classify_sql`): Sonnet 5.5 A orig S1: {'not self-contained': 124, 'self-contained': 13, 'typed constants': 6}; qwen-3.8-27b A orig S1: {'self-contained': 22, 'not self-contained': 87, 'typed constants': 34}; qwen-3.8-27b B fresh S1: {'not self-contained': 86, 'self-contained': 21, 'typed constants': 29}; qwen-3.8-27b B orig S1: {'self-contained': 22, 'not self-contained': 87, 'typed constants': 34}; Sonnet 5.5 B orig S1: {'not self-contained': 124, 'self-contained': 13, 'typed constants': 6}

S4, answers whose ANSWER line differs from the scored answer: Sonnet 5.5 A orig S4: 0 of 143 (ANSWER line in 0); Sonnet 5.5 B orig S4: 0 of 143 (ANSWER line in 0); Sonnet 5.5 B fresh S4: 0 of 136 (ANSWER line in 0); qwen-3.8-27b A orig S4: 0 of 143 (ANSWER line in 0); qwen-3.8-27b B orig S4: 0 of 143 (ANSWER line in 0); qwen-3.8-27b B fresh S4: 0 of 136 (ANSWER line in 0)

Predictions (run A, original set):
- Sonnet 5.5, 1 accuracy S4 >= S1 (holds, shown): False, False
- Sonnet 5.5, 2 M5>0 share S4 >= S1 (holds, S4, S1): True, 0.629, 0.070
- Sonnet 5.5, 3 IS>0 share S4 > S2 (holds, S4, S2): True, 0.916, 0.077
- qwen-3.8-27b, 1 accuracy S4 >= S1 (holds, shown): True, False
- qwen-3.8-27b, 2 M5>0 share S4 >= S1 (holds, S4, S1): True, 0.769, 0.245
- qwen-3.8-27b, 3 IS>0 share S4 > S2 (holds, S4, S2): True, 0.769, 0.021

Falsification criterion (S4 TOST-equivalent to the Datalog arm and M5=0&IS=0 share within 10 points):
- Sonnet 5.5 run A: S4 - S2: equivalent False (90% [-0.204, -0.047]), M5=0&IS=0 gap -0.790; claim not supported: False
- qwen-3.8-27b run A: S4 - S2: equivalent False (90% [-0.100, +0.000]), M5=0&IS=0 gap -0.881; claim not supported: False
- Sonnet 5.5 run A: S4 - S2 on master (amendment 5 run A): equivalent False (90% [-0.211, -0.051]), M5=0&IS=0 gap -0.874; claim not supported: False
- qwen-3.8-27b run B fresh: S4 - S2 (QG): equivalent False (90% [-0.101, -0.007]), M5=0&IS=0 gap -0.868; claim not supported: False
- qwen-3.8-27b run B original: S4 - S2 (QG): equivalent False (90% [-0.132, -0.041]), M5=0&IS=0 gap -0.867; claim not supported: False
- Sonnet 5.5 run B original: S4 - S2 (run B of amendment 5): equivalent False (90% [-0.167, -0.041]), M5=0&IS=0 gap -0.993; claim not supported: False

H1 (S1's final query as the answer, no model call):
- Sonnet 5.5, orig: S1 137/143, H1 9/143 (one-column H1 5), H1 - S1 -0.895 [-0.960, -0.818], H1 no answer 127
- qwen-3.8-27b, orig: S1 128/143, H1 40/143 (one-column H1 22), H1 - S1 -0.615 [-0.734, -0.483], H1 no answer 94
- qwen-3.8-27b, fresh: S1 118/136, H1 42/136 (one-column H1 27), H1 - S1 -0.559 [-0.699, -0.418], H1 no answer 85
