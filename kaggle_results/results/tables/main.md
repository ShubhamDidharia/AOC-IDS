# UEFT-IDS results — full runs

Source: `results/*.json`, 83 runs. Test set evaluated once per run, after the stream (§0.4).

## 1. Test set, end of stream (static streams)

All values in %, mean ± SD over seeds; ECE ×100; seconds = total wall-clock per run.

| arm | dataset | n | acc | prec | rec | F1 | FPR | TNR | FPR@95TPR | AUROC | ECE | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | 5 | 88.91 ± 1.16 | 86.20 ± 1.68 | 95.90 ± 0.91 | 90.78 ± 0.86 | 20.34 ± 3.02 | 79.66 ± 3.02 | 17.53 ± 1.37 | 91.62 ± 1.04 | 60.92 ± 1.18 | 439 ± 16 |
| A1 | nsl | 3 | 86.61 ± 2.29 | 82.42 ± 3.30 | 97.38 ± 0.80 | 89.25 ± 1.59 | 27.64 ± 6.37 | 72.36 ± 6.37 | 20.20 ± 5.15 | 91.97 ± 0.38 | 12.78 ± 2.34 | 485 ± 16 |
| A3 | nsl | 5 | 86.35 ± 4.08 | 87.51 ± 2.57 | 89.02 ± 10.68 | 87.87 ± 4.70 | 17.19 ± 5.62 | 82.81 ± 5.62 | 18.64 ± 1.61 | 92.12 ± 0.73 | 12.90 ± 4.26 | 414 ± 6 |
| A4 | nsl | 3 | 88.03 ± 1.88 | 86.45 ± 2.14 | 93.76 ± 4.80 | 89.89 ± 1.83 | 19.54 ± 4.34 | 80.46 ± 4.34 | 18.42 ± 2.12 | 92.31 ± 0.34 | 11.22 ± 2.38 | 422 ± 15 |
| A5 | nsl | 5 | 87.35 ± 1.75 | 84.89 ± 3.24 | 94.89 ± 3.10 | 89.53 ± 1.28 | 22.61 ± 6.35 | 77.39 ± 6.35 | 20.03 ± 3.01 | 92.62 ± 0.48 | 10.78 ± 2.43 | 221 ± 3 |
| A6 | nsl | 3 | 87.27 ± 2.12 | 83.73 ± 3.68 | 96.61 ± 1.52 | 89.66 ± 1.42 | 25.07 ± 6.94 | 74.93 ± 6.94 | 18.50 ± 1.53 | 92.81 ± 0.51 | 9.85 ± 2.46 | 387 ± 25 |
| A0 | unsw | 5 | 89.51 ± 1.02 | 93.88 ± 2.73 | 86.78 ± 4.52 | 90.07 ± 1.37 | 7.14 ± 3.46 | 92.86 ± 3.46 | 23.32 ± 2.16 | 96.62 ± 0.22 | 34.30 ± 3.88 | 3229 ± 24 |
| A1 | unsw | 3 | 73.88 ± 2.15 | 67.85 ± 1.77 | 100.00 ± 0.00 | 80.84 ± 1.27 | 58.13 ± 4.79 | 41.87 ± 4.79 | 24.15 ± 2.43 | 94.40 ± 0.69 | 25.99 ± 2.14 | 602 ± 11 |
| A3 | unsw | 5 | 76.89 ± 0.34 | 70.43 ± 0.30 | 100.00 ± 0.00 | 82.65 ± 0.21 | 51.43 ± 0.75 | 48.57 ± 0.75 | 23.81 ± 3.00 | 96.59 ± 0.52 | 20.82 ± 0.17 | 596 ± 12 |
| A4 | unsw | 3 | 77.20 ± 0.31 | 70.71 ± 0.28 | 100.00 ± 0.00 | 82.84 ± 0.19 | 50.74 ± 0.68 | 49.26 ± 0.68 | 26.33 ± 4.18 | 95.78 ± 0.85 | 20.82 ± 0.16 | 614 ± 13 |
| A5 | unsw | 5 | 76.69 ± 0.15 | 70.26 ± 0.13 | 100.00 ± 0.00 | 82.53 ± 0.09 | 51.87 ± 0.33 | 48.13 ± 0.33 | 24.68 ± 0.84 | 96.71 ± 0.18 | 20.74 ± 0.25 | 288 ± 4 |

## 2. Per-family recall (NSL test set, %)

| arm | n | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|
| A0 | 5 | 93.38 ± 0.82 | 100.00 ± 0.00 | 98.92 ± 2.02 | 98.90 ± 1.60 |
| A1 | 3 | 95.52 ± 1.34 | 100.00 ± 0.00 | 99.94 ± 0.10 | 100.00 ± 0.00 |
| A3 | 5 | 92.25 ± 3.54 | 99.17 ± 1.40 | 71.71 ± 37.59 | 84.40 ± 21.15 |
| A4 | 3 | 93.87 ± 1.74 | 99.90 ± 0.17 | 87.97 ± 17.87 | 94.83 ± 5.25 |
| A5 | 5 | 94.22 ± 1.57 | 99.93 ± 0.13 | 92.18 ± 10.78 | 96.30 ± 3.82 |
| A6 | 3 | 94.82 ± 1.71 | 99.90 ± 0.17 | 98.47 ± 2.10 | 97.83 ± 3.75 |

Seen vs unseen (zero-day) recall cannot be split: the provided files carry only `labels5` (no attack names). §5 reports a proxy from the S2 attack-family holdout stream.

## 3. Stream: pseudo-label quality, triage, cost

PL prec = precision of all stream predictions vs stream ground truth (A0/A1: before flipping). Accept prec = precision of the Accept tier (the labels that reach the optimiser). Slope = least-squares change per round (×100). sec ratio = last-round / first-round seconds.

| arm | dataset | n | PL prec r1 | PL prec last | PL slope | Accept prec mean | Accept prec min | Accept slope | accept rate | sec ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | 5 | 80.82 ± 4.76 | 74.29 ± 3.86 | -0.11 ± 0.03 | – | – | – | – | 4.30 ± 0.22 |
| A1 | nsl | 3 | 76.35 ± 1.70 | 68.89 ± 5.45 | -0.16 ± 0.05 | – | – | – | – | 3.77 ± 0.12 |
| A3 | nsl | 5 | 73.47 ± 4.12 | 80.30 ± 10.52 | 0.14 ± 0.21 | 99.66 ± 0.11 | 98.73 ± 0.24 | 0.01 ± 0.01 | 80.36 ± 3.08 | 3.24 ± 0.13 |
| A4 | nsl | 3 | 76.35 ± 1.70 | 74.43 ± 5.43 | 0.03 ± 0.08 | 99.61 ± 0.13 | 98.88 ± 0.30 | 0.01 ± 0.01 | 79.06 ± 3.12 | 3.43 ± 0.65 |
| A5 | nsl | 5 | 73.47 ± 4.12 | 76.48 ± 8.67 | 0.14 ± 0.19 | 99.61 ± 0.15 | 98.81 ± 0.24 | 0.01 ± 0.00 | 79.06 ± 2.47 | 1.05 ± 0.15 |
| A6 | nsl | 3 | 76.35 ± 1.70 | 73.32 ± 9.74 | 0.05 ± 0.18 | 99.59 ± 0.18 | 98.86 ± 0.24 | 0.01 ± 0.01 | 75.04 ± 3.16 | 0.72 ± 0.09 |
| A0 | unsw | 5 | 99.69 ± 0.21 | 99.18 ± 0.52 | 0.00 ± 0.01 | – | – | – | – | 4.63 ± 0.48 |
| A1 | unsw | 3 | 89.98 ± 0.51 | 86.09 ± 3.59 | -0.06 ± 0.05 | – | – | – | – | 4.44 ± 0.58 |
| A3 | unsw | 5 | 89.86 ± 0.68 | 87.82 ± 2.15 | -0.00 ± 0.01 | 91.65 ± 0.15 | 89.54 ± 0.79 | -0.02 ± 0.01 | 97.75 ± 0.17 | 3.60 ± 0.19 |
| A4 | unsw | 3 | 89.98 ± 0.51 | 89.12 ± 1.03 | 0.00 ± 0.01 | 91.55 ± 0.08 | 89.96 ± 0.23 | -0.02 ± 0.00 | 97.96 ± 0.01 | 3.47 ± 0.20 |
| A5 | unsw | 5 | 89.86 ± 0.68 | 87.93 ± 2.07 | -0.00 ± 0.01 | 91.79 ± 0.14 | 89.71 ± 0.74 | -0.02 ± 0.00 | 97.49 ± 0.16 | 1.04 ± 0.04 |

## 4. Paired comparisons over seeds (§7.4)

Δ = first arm − second arm, in pp (mean ± SD); d_z = mean Δ / SD Δ; p = two-sided Wilcoxon signed-rank.

| comparison | dataset | metric | n | Δ (pp) | d_z | p |
|---|---|---|---|---|---|---|
| A1 vs A0 | nsl | f1 | 3 | -1.15 ± 0.86 | -1.35 | 0.250 |
| A1 vs A0 | nsl | fpr | 3 | +6.73 ± 4.91 | +1.37 | 0.250 |
| A1 vs A0 | nsl | ece | 3 | -47.86 ± 2.49 | -19.25 | 0.250 |
| A3 vs A0 | nsl | f1 | 5 | -2.91 ± 5.13 | -0.57 | 0.312 |
| A3 vs A0 | nsl | fpr | 5 | -3.15 ± 3.48 | -0.91 | 0.062 |
| A3 vs A0 | nsl | ece | 5 | -48.02 ± 4.91 | -9.79 | 0.062 |
| A4 vs A3 | nsl | f1 | 3 | +0.42 ± 0.28 | +1.53 | 0.250 |
| A4 vs A3 | nsl | fpr | 3 | +0.68 ± 0.94 | +0.73 | 0.500 |
| A4 vs A3 | nsl | ece | 3 | -0.08 ± 0.64 | -0.12 | 0.750 |
| A5 vs A0 | nsl | f1 | 5 | -1.25 ± 1.26 | -0.99 | 0.125 |
| A5 vs A0 | nsl | fpr | 5 | +2.27 ± 5.31 | +0.43 | 0.812 |
| A5 vs A0 | nsl | ece | 5 | -50.14 ± 2.78 | -18.04 | 0.062 |
| A5 vs A4 | nsl | f1 | 3 | -0.31 ± 1.29 | -0.24 | 0.750 |
| A5 vs A4 | nsl | fpr | 3 | +5.91 ± 5.90 | +1.00 | 0.250 |
| A5 vs A4 | nsl | ece | 3 | -1.50 ± 2.26 | -0.66 | 0.500 |
| A6 vs A5 | nsl | f1 | 3 | +0.08 ± 0.24 | +0.35 | 1.000 |
| A6 vs A5 | nsl | fpr | 3 | -0.39 ± 0.95 | -0.41 | 0.750 |
| A6 vs A5 | nsl | ece | 3 | +0.13 ± 0.23 | +0.57 | 0.750 |
| A1 vs A0 | unsw | f1 | 3 | -8.94 ± 2.71 | -3.30 | 0.250 |
| A1 vs A0 | unsw | fpr | 3 | +51.05 ± 4.42 | +11.56 | 0.250 |
| A1 vs A0 | unsw | ece | 3 | -5.79 ± 3.96 | -1.46 | 0.250 |
| A3 vs A0 | unsw | f1 | 5 | -7.42 ± 1.53 | -4.85 | 0.062 |
| A3 vs A0 | unsw | fpr | 5 | +44.29 ± 3.11 | +14.26 | 0.062 |
| A3 vs A0 | unsw | ece | 5 | -13.49 ± 3.77 | -3.58 | 0.062 |
| A4 vs A3 | unsw | f1 | 3 | +0.07 ± 0.09 | +0.80 | 0.500 |
| A4 vs A3 | unsw | fpr | 3 | -0.24 ± 0.30 | -0.80 | 0.500 |
| A4 vs A3 | unsw | ece | 3 | +0.08 ± 0.06 | +1.33 | 0.250 |
| A5 vs A0 | unsw | f1 | 5 | -7.54 ± 1.44 | -5.24 | 0.062 |
| A5 vs A0 | unsw | fpr | 5 | +44.73 ± 3.31 | +13.53 | 0.062 |
| A5 vs A0 | unsw | ece | 5 | -13.56 ± 3.72 | -3.65 | 0.062 |
| A5 vs A4 | unsw | f1 | 3 | -0.26 ± 0.19 | -1.37 | 0.250 |
| A5 vs A4 | unsw | fpr | 3 | +0.93 ± 0.68 | +1.37 | 0.250 |
| A5 vs A4 | unsw | ece | 3 | -0.23 ± 0.17 | -1.36 | 0.250 |

## 5. Success criteria (§9)

Hypotheses, not promises. A row that fails is reported as a negative result (§9).

| criterion | arm | value (mean) | verdict |
|---|---|---|---|
| nsl test FPR ≤ 15 % | A3 | 17.19 | FAIL |
| nsl F1 ≥ paper − 0.5 (90.31) | A3 | 87.87 | FAIL |
| nsl F1 drop vs A0 ≤ 1.0 | A3 | -2.91 | FAIL |
| nsl Accept-precision trend non-decreasing (slope ×100/round) | A3 | +0.010 | PASS |
| nsl ECE < A0 (60.92) | A3 | 12.90 | PASS |
| nsl test FPR ≤ 15 % | A5 | 22.61 | FAIL |
| nsl F1 ≥ paper − 0.5 (90.31) | A5 | 89.53 | FAIL |
| nsl F1 drop vs A0 ≤ 1.0 | A5 | -1.25 | FAIL |
| nsl Accept-precision trend non-decreasing (slope ×100/round) | A5 | +0.010 | PASS |
| nsl ECE < A0 (60.92) | A5 | 10.78 | PASS |
| nsl zero-day recall ≥ 90 % (PROXY: S2 held-out R2L) | A3 | 53.23 | FAIL |
| nsl zero-day recall drop vs A0 ≤ 2 pp (PROXY) | A3 | -36.21 | FAIL |
| nsl cost per round flat (last/first ≤ 1.2) | A5 | 1.05 | PASS |
| unsw test FPR ≤ 9 % | A3 | 51.43 | FAIL |
| unsw F1 ≥ paper − 0.5 (89.64) | A3 | 82.65 | FAIL |
| unsw F1 drop vs A0 ≤ 1.0 | A3 | -7.42 | FAIL |
| unsw Accept-precision trend non-decreasing (slope ×100/round) | A3 | -0.023 | FAIL |
| unsw ECE < A0 (34.30) | A3 | 20.82 | PASS |
| unsw test FPR ≤ 9 % | A5 | 51.87 | FAIL |
| unsw F1 ≥ paper − 0.5 (89.64) | A5 | 82.53 | FAIL |
| unsw F1 drop vs A0 ≤ 1.0 | A5 | -7.54 | FAIL |
| unsw Accept-precision trend non-decreasing (slope ×100/round) | A5 | -0.021 | FAIL |
| unsw ECE < A0 (34.30) | A5 | 20.74 | PASS |
| unsw cost per round flat (last/first ≤ 1.2) | A5 | 1.04 | PASS |

## 6. Shift streams (§7.2)

S1 benign_holdout: injected-mode FPR (stream, rounds after injection; test = held-out service normals). S2 family_holdout: R2L recall (stream, after injection; test). Tag `rb*` = analyst arm, **uses stream labels**.

| arm | dataset | shift | tag | n | measure | stream after injection | test | test F1 | test FPR |
|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | benign_holdout |  | 3 | mode FPR | 100.00 ± 0.00 | 100.00 ± 0.00 | 87.60 ± 1.30 | 26.39 ± 2.83 |
| A3 | nsl | benign_holdout |  | 3 | mode FPR | 98.96 ± 1.80 | 100.00 ± 0.00 | 87.72 ± 0.49 | 29.88 ± 4.17 |
| A4 | nsl | benign_holdout |  | 3 | mode FPR | 98.79 ± 2.10 | 74.66 ± 43.88 | 85.23 ± 4.04 | 25.54 ± 12.37 |
| A4 | nsl | benign_holdout | rb0.10 | 3 | mode FPR | 38.87 ± 8.88 | 11.73 ± 3.74 | 90.96 ± 0.31 | 20.17 ± 2.84 |
| A0 | nsl | family_holdout |  | 3 | R2L recall | 76.84 ± 37.15 | 89.45 ± 16.16 | 90.16 ± 1.46 | 18.21 ± 5.12 |
| A3 | nsl | family_holdout |  | 3 | R2L recall | 57.15 ± 26.44 | 53.23 ± 43.34 | 85.51 ± 6.00 | 16.02 ± 5.78 |
| A4 | nsl | family_holdout |  | 3 | R2L recall | 65.44 ± 20.88 | 55.25 ± 43.82 | 85.78 ± 5.78 | 16.41 ± 5.94 |

## 7. Other tagged runs (reproduction epochs, flip sweep, deviations)

| arm | dataset | tag | n | acc | F1 | FPR | ECE |
|---|---|---|---|---|---|---|---|
| A0 | nsl | flip0 | 3 | 78.05 ± 2.81 | 77.68 ± 3.56 | 7.86 ± 0.36 | 28.15 ± 7.30 |
| A0 | nsl | flip0.1 | 3 | 87.76 ± 1.64 | 90.01 ± 1.11 | 24.08 ± 5.05 | 60.58 ± 1.23 |
| A0 | nsl | flip0.3 | 3 | 88.44 ± 1.88 | 90.20 ± 1.55 | 18.30 ± 6.00 | 59.91 ± 1.88 |
| A1 | nsl | kauto | 2 | 85.32 ± 0.60 | 88.37 ± 0.42 | 31.33 ± 1.42 | 13.63 ± 0.51 |
| A3 | nsl | pi05 | 2 | 87.79 ± 0.43 | 90.03 ± 0.23 | 24.13 ± 2.28 | 9.76 ± 1.97 |
| A3 | nsl | t1 | 2 | 86.26 ± 1.33 | 88.99 ± 0.97 | 28.68 ± 2.84 | 21.36 ± 0.16 |
| A5 | nsl | m3 | 2 | 87.60 ± 0.13 | 89.91 ± 0.16 | 24.91 ± 0.67 | 9.61 ± 1.59 |
