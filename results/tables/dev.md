# UEFT-IDS results — reduced dev runs (smoke20000)

Source: `results/*.json`, 60 runs. Test set evaluated once per run, after the stream (§0.4).

## 1. Test set, end of stream (static streams)

All values in %, mean ± SD over seeds; ECE ×100; seconds = total wall-clock per run.

| arm | dataset | n | acc | prec | rec | F1 | FPR | TNR | FPR@95TPR | AUROC | ECE | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | 3 | 88.10 ± 2.97 | 88.05 ± 1.94 | 91.61 ± 6.82 | 89.68 ± 3.01 | 16.54 ± 3.90 | 83.46 ± 3.90 | 39.44 ± 36.57 | 92.35 ± 2.62 | 61.37 ± 1.75 | 30 ± 4 |
| A1 | nsl | 3 | 88.19 ± 2.29 | 86.27 ± 3.45 | 94.45 ± 3.45 | 90.11 ± 1.85 | 20.09 ± 6.30 | 79.91 ± 6.30 | 18.75 ± 3.78 | 94.06 ± 0.44 | 10.50 ± 2.27 | 42 ± 3 |
| A3 | nsl | 3 | 88.47 ± 1.52 | 85.48 ± 2.22 | 96.14 ± 0.44 | 90.48 ± 1.10 | 21.65 ± 4.00 | 78.35 ± 4.00 | 19.51 ± 5.20 | 93.54 ± 0.56 | 8.83 ± 1.51 | 26 ± 2 |
| A4 | nsl | 3 | 88.45 ± 1.41 | 85.39 ± 2.07 | 96.23 ± 0.43 | 90.47 ± 1.02 | 21.83 ± 3.75 | 78.17 ± 3.75 | 19.38 ± 4.89 | 93.63 ± 0.54 | 8.65 ± 1.49 | 55 ± 11 |
| A5 | nsl | 3 | 88.35 ± 1.53 | 85.22 ± 2.29 | 96.30 ± 0.54 | 90.41 ± 1.09 | 22.16 ± 4.17 | 77.84 ± 4.17 | 19.37 ± 4.83 | 93.70 ± 0.66 | 8.63 ± 1.30 | 44 ± 3 |
| A6 | nsl | 3 | 88.40 ± 1.58 | 85.29 ± 2.37 | 96.30 ± 0.56 | 90.45 ± 1.12 | 22.03 ± 4.31 | 77.97 ± 4.31 | 19.41 ± 4.88 | 93.70 ± 0.66 | 8.67 ± 1.38 | 40 ± 4 |

## 2. Per-family recall (NSL test set, %)

| arm | n | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|
| A0 | 3 | 90.94 ± 3.84 | 98.90 ± 1.35 | 87.06 ± 19.80 | 91.00 ± 8.54 |
| A1 | 3 | 93.72 ± 2.03 | 99.97 ± 0.05 | 91.37 ± 11.83 | 97.33 ± 2.52 |
| A3 | 3 | 93.54 ± 0.48 | 100.00 ± 0.00 | 99.55 ± 0.71 | 99.17 ± 1.44 |
| A4 | 3 | 93.66 ± 0.49 | 100.00 ± 0.00 | 99.64 ± 0.63 | 99.33 ± 1.15 |
| A5 | 3 | 93.82 ± 0.63 | 100.00 ± 0.00 | 99.56 ± 0.75 | 99.17 ± 1.44 |
| A6 | 3 | 93.82 ± 0.65 | 100.00 ± 0.00 | 99.54 ± 0.80 | 99.17 ± 1.44 |

Seen vs unseen (zero-day) recall cannot be split: the provided files carry only `labels5` (no attack names). §5 reports a proxy from the S2 attack-family holdout stream.

## 3. Stream: pseudo-label quality, triage, cost

PL prec = precision of all stream predictions vs stream ground truth (A0/A1: before flipping). Accept prec = precision of the Accept tier (the labels that reach the optimiser). Slope = least-squares change per round (×100). sec ratio = last-round / first-round seconds.

| arm | dataset | n | PL prec r1 | PL prec last | PL slope | Accept prec mean | Accept prec min | Accept slope | accept rate | sec ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | 3 | 80.71 ± 6.04 | 79.24 ± 5.69 | -0.11 ± 0.23 | – | – | – | – | 1.67 ± 0.52 |
| A1 | nsl | 3 | 76.35 ± 1.70 | 75.26 ± 6.67 | -0.14 ± 0.80 | – | – | – | – | 1.58 ± 0.04 |
| A3 | nsl | 3 | 76.35 ± 1.70 | 73.37 ± 3.23 | -0.25 ± 0.71 | 99.32 ± 0.34 | 98.88 ± 0.29 | 0.02 ± 0.05 | 75.83 ± 2.60 | 1.41 ± 0.07 |
| A4 | nsl | 3 | 76.35 ± 1.70 | 73.03 ± 3.04 | -0.29 ± 0.69 | 99.32 ± 0.33 | 98.88 ± 0.30 | 0.02 ± 0.05 | 75.57 ± 2.65 | 1.32 ± 0.19 |
| A5 | nsl | 3 | 76.35 ± 1.70 | 73.08 ± 3.62 | -0.28 ± 0.79 | 99.32 ± 0.31 | 98.91 ± 0.24 | 0.02 ± 0.04 | 75.51 ± 2.85 | 1.13 ± 0.04 |
| A6 | nsl | 3 | 76.35 ± 1.70 | 73.16 ± 3.75 | -0.27 ± 0.79 | 99.32 ± 0.27 | 98.86 ± 0.24 | 0.02 ± 0.04 | 71.79 ± 2.72 | 1.15 ± 0.06 |

## 4. Paired comparisons over seeds (§7.4)

Δ = first arm − second arm, in pp (mean ± SD); d_z = mean Δ / SD Δ; p = two-sided Wilcoxon signed-rank.

| comparison | dataset | metric | n | Δ (pp) | d_z | p |
|---|---|---|---|---|---|---|
| A1 vs A0 | nsl | f1 | 3 | +0.43 ± 1.81 | +0.24 | 0.750 |
| A1 vs A0 | nsl | fpr | 3 | +3.55 ± 3.26 | +1.09 | 0.500 |
| A1 vs A0 | nsl | ece | 3 | -50.86 ± 3.31 | -15.38 | 0.250 |
| A3 vs A0 | nsl | f1 | 3 | +0.80 ± 1.93 | +0.42 | 0.750 |
| A3 vs A0 | nsl | fpr | 3 | +5.11 ± 6.76 | +0.76 | 0.500 |
| A3 vs A0 | nsl | ece | 3 | -52.54 ± 1.10 | -47.95 | 0.250 |
| A4 vs A3 | nsl | f1 | 3 | -0.01 ± 0.10 | -0.11 | 1.000 |
| A4 vs A3 | nsl | fpr | 3 | +0.18 ± 0.34 | +0.51 | 0.750 |
| A4 vs A3 | nsl | ece | 3 | -0.18 ± 0.12 | -1.48 | 0.250 |
| A5 vs A0 | nsl | f1 | 3 | +0.73 ± 1.92 | +0.38 | 1.000 |
| A5 vs A0 | nsl | fpr | 3 | +5.62 ± 6.52 | +0.86 | 0.250 |
| A5 vs A0 | nsl | ece | 3 | -52.74 ± 1.41 | -37.40 | 0.250 |
| A5 vs A4 | nsl | f1 | 3 | -0.07 ± 0.14 | -0.48 | 0.500 |
| A5 vs A4 | nsl | fpr | 3 | +0.33 ± 0.62 | +0.54 | 0.500 |
| A5 vs A4 | nsl | ece | 3 | -0.02 ± 0.30 | -0.08 | 1.000 |
| A6 vs A5 | nsl | f1 | 3 | +0.04 ± 0.06 | +0.70 | 0.250 |
| A6 vs A5 | nsl | fpr | 3 | -0.12 ± 0.19 | -0.66 | 0.250 |
| A6 vs A5 | nsl | ece | 3 | +0.04 ± 0.08 | +0.48 | 0.750 |

## 5. Success criteria (§9)

Hypotheses, not promises. A row that fails is reported as a negative result (§9).

| criterion | arm | value (mean) | verdict |
|---|---|---|---|
| nsl test FPR ≤ 15 % | A3 | 21.65 | FAIL |
| nsl F1 ≥ paper − 0.5 (90.31) | A3 | 90.48 | PASS |
| nsl F1 drop vs A0 ≤ 1.0 | A3 | +0.80 | PASS |
| nsl Accept-precision trend non-decreasing (slope ×100/round) | A3 | +0.021 | PASS |
| nsl ECE < A0 (61.37) | A3 | 8.83 | PASS |
| nsl test FPR ≤ 15 % | A5 | 22.16 | FAIL |
| nsl F1 ≥ paper − 0.5 (90.31) | A5 | 90.41 | PASS |
| nsl F1 drop vs A0 ≤ 1.0 | A5 | +0.73 | PASS |
| nsl Accept-precision trend non-decreasing (slope ×100/round) | A5 | +0.019 | PASS |
| nsl ECE < A0 (61.37) | A5 | 8.63 | PASS |
| nsl zero-day recall ≥ 90 % (PROXY: S2 held-out R2L) | A3 | 74.85 | FAIL |
| nsl zero-day recall drop vs A0 ≤ 2 pp (PROXY) | A3 | -4.03 | FAIL |
| nsl cost per round flat (last/first ≤ 1.2) | A5 | 1.13 | PASS |

## 6. Shift streams (§7.2)

S1 benign_holdout: injected-mode FPR (stream, rounds after injection; test = held-out service normals). S2 family_holdout: R2L recall (stream, after injection; test). Tag `rb*` = analyst arm, **uses stream labels**.

| arm | dataset | shift | tag | n | measure | stream after injection | test | test F1 | test FPR |
|---|---|---|---|---|---|---|---|---|---|
| A0 | nsl | benign_holdout |  | 3 | mode FPR | 99.98 ± 0.04 | 71.86 ± 48.74 | 84.50 ± 4.86 | 18.48 ± 7.08 |
| A3 | nsl | benign_holdout |  | 3 | mode FPR | 100.00 ± 0.00 | 100.00 ± 0.00 | 87.87 ± 0.93 | 28.59 ± 5.80 |
| A4 | nsl | benign_holdout |  | 3 | mode FPR | 100.00 ± 0.00 | 100.00 ± 0.00 | 87.81 ± 0.89 | 28.79 ± 5.96 |
| A4 | nsl | benign_holdout | rb0.05 | 3 | mode FPR | 100.00 ± 0.00 | 100.00 ± 0.00 | 87.15 ± 1.07 | 28.58 ± 5.83 |
| A4 | nsl | benign_holdout | rb0.10 | 3 | mode FPR | 99.98 ± 0.04 | 99.93 ± 0.13 | 88.08 ± 1.08 | 28.66 ± 5.47 |
| A0 | nsl | family_holdout |  | 3 | R2L recall | 74.08 ± 28.80 | 78.88 ± 27.63 | 88.74 ± 3.98 | 16.02 ± 3.97 |
| A3 | nsl | family_holdout |  | 3 | R2L recall | 82.00 ± 9.62 | 74.85 ± 11.53 | 89.42 ± 1.06 | 15.03 ± 1.32 |
| A4 | nsl | family_holdout |  | 3 | R2L recall | 81.04 ± 8.26 | 73.88 ± 14.44 | 89.26 ± 1.25 | 15.20 ± 1.98 |

## 7. Other tagged runs (reproduction epochs, flip sweep, deviations)

| arm | dataset | tag | n | acc | F1 | FPR | ECE |
|---|---|---|---|---|---|---|---|
| A1 | nsl | kauto | 3 | 87.72 ± 1.71 | 89.90 ± 1.18 | 23.09 ± 5.92 | 10.94 ± 1.85 |
| A1 | nsl | p2 | 3 | 88.19 ± 2.29 | 90.11 ± 1.85 | 20.09 ± 6.30 | 20.99 ± 1.88 |
| A1 | nsl | p2cw | 3 | 88.19 ± 2.29 | 90.11 ± 1.85 | 20.09 ± 6.30 | 8.38 ± 3.29 |
| A1 | nsl | pi05 | 3 | 87.67 ± 3.12 | 89.36 ± 3.12 | 17.66 ± 7.45 | 10.66 ± 2.35 |
| A3 | nsl | pi05 | 3 | 88.16 ± 2.46 | 90.13 ± 2.00 | 20.77 ± 3.55 | 8.54 ± 2.14 |
| A5 | nsl | m3 | 3 | 88.45 ± 1.41 | 90.47 ± 1.02 | 21.83 ± 3.75 | 8.65 ± 1.49 |
