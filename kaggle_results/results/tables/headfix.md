# Decision-head fix: variant choice (stream ground truth only)

**Chosen head:** SPEC head (free π, σ per component) (`free`) — no variant has stream F1 ≥ A0 − 0.5 pp and FPR ≤ A0 on both datasets; best worst-case balanced-accuracy margin over A0.

## Stream metrics (selection; pseudo-labels of all stream predictions, pooled over rounds and seeds)

| dataset | arm | head | n | stream F1 | stream FPR | stream recall | balanced acc | F1 − A0 (pp) | FPR − A0 (pp) |
|---|---|---|---|---|---|---|---|---|---|
| nsl | A0 | AOC-IDS | 5 | 86.96 | 24.45 | 98.50 | 87.02 | – | – |
| nsl | A1 | SPEC head (free π, σ per component) | 3 | 82.78 | 34.90 | 98.89 | 81.99 | -4.18 | +10.45 |
| nsl | A3 | SPEC head (free π, σ per component) | 5 | 86.74 | 25.74 | 99.19 | 86.72 | -0.22 | +1.29 |
| nsl | A3 | fixed π = 0.5 | 2 | 85.16 | 29.48 | 99.25 | 84.89 | -1.80 | +5.03 |
| nsl | A5 | SPEC head (free π, σ per component) | 5 | 85.36 | 28.95 | 99.18 | 85.11 | -1.60 | +4.51 |
| unsw | A0 | AOC-IDS | 5 | 89.45 | 1.52 | 81.49 | 89.99 | – | – |
| unsw | A1 | SPEC head (free π, σ per component) | 3 | 93.73 | 28.57 | 100.00 | 85.71 | +4.28 | +27.05 |
| unsw | A3 | SPEC head (free π, σ per component) | 5 | 94.51 | 24.80 | 100.00 | 87.60 | +5.06 | +23.28 |
| unsw | A5 | SPEC head (free π, σ per component) | 5 | 94.44 | 25.14 | 100.00 | 87.43 | +4.99 | +23.62 |

## Test set (reporting only; not used for the choice), mean ± SD over seeds

| dataset | arm | head | n | acc | F1 | FPR | recall | AUROC |
|---|---|---|---|---|---|---|---|---|
| nsl | A0 | AOC-IDS | 5 | 88.91 ± 1.16 | 90.78 ± 0.86 | 20.34 ± 3.02 | 95.90 ± 0.91 | 91.62 ± 1.04 |
| nsl | A1 | SPEC head (free π, σ per component) | 3 | 86.61 ± 2.29 | 89.25 ± 1.59 | 27.64 ± 6.37 | 97.38 ± 0.80 | 91.97 ± 0.38 |
| nsl | A3 | SPEC head (free π, σ per component) | 5 | 86.35 ± 4.08 | 87.87 ± 4.70 | 17.19 ± 5.62 | 89.02 ± 10.68 | 92.12 ± 0.73 |
| nsl | A3 | fixed π = 0.5 | 2 | 87.79 ± 0.43 | 90.03 ± 0.23 | 24.13 ± 2.28 | 96.81 ± 0.96 | 92.06 ± 0.25 |
| nsl | A5 | SPEC head (free π, σ per component) | 5 | 87.35 ± 1.75 | 89.53 ± 1.28 | 22.61 ± 6.35 | 94.89 ± 3.10 | 92.62 ± 0.48 |
| unsw | A0 | AOC-IDS | 5 | 89.51 ± 1.02 | 90.07 ± 1.37 | 7.14 ± 3.46 | 86.78 ± 4.52 | 96.62 ± 0.22 |
| unsw | A1 | SPEC head (free π, σ per component) | 3 | 73.88 ± 2.15 | 80.84 ± 1.27 | 58.13 ± 4.79 | 100.00 ± 0.00 | 94.40 ± 0.69 |
| unsw | A3 | SPEC head (free π, σ per component) | 5 | 76.89 ± 0.34 | 82.65 ± 0.21 | 51.43 ± 0.75 | 100.00 ± 0.00 | 96.59 ± 0.52 |
| unsw | A5 | SPEC head (free π, σ per component) | 5 | 76.69 ± 0.15 | 82.53 ± 0.09 | 51.87 ± 0.33 | 100.00 ± 0.00 | 96.71 ± 0.18 |
