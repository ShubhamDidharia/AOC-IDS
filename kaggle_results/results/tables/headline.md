# Headline: original AOC-IDS vs UEFT-IDS — full runs

**Decision head:** SPEC head (free π, σ per component) (`free`), chosen on stream ground truth only (no variant has stream F1 ≥ A0 − 0.5 pp and FPR ≤ A0 on both datasets; best worst-case balanced-accuracy margin over A0). A1/A3/A5 below use it; every variant is in `results/tables/headfix.md`.

Test set, evaluated once after the stream; mean ± SD over seeds; all values in % except minutes. Paper FPR is the SPEC §9 estimate (the paper reports accuracy and F1). Δ is paired over seeds; ✓ marks a change in the better direction (no significance implied; n = 5 gives little power).

**Summary**

- **NSL** (AOC-IDS A0 → UEFT-IDS A5, 5 paired seed(s)): F1 90.78 → 89.53 (-1.25 pp), FPR 20.34 → 22.61 (+2.27 pp), accuracy 88.91 → 87.35 (-1.55 pp), ECE 60.92 → 10.78 (-50.14 pp). Paper: acc 88.90, F1 90.81.
- **UNSW** (AOC-IDS A0 → UEFT-IDS A5, 5 paired seed(s)): F1 90.07 → 82.53 (-7.54 pp), FPR 7.14 → 51.87 (+44.73 pp), accuracy 89.51 → 76.69 (-12.83 pp), ECE 34.30 → 20.74 (-13.56 pp). Paper: acc 89.19, F1 90.14.

## NSL-KDD

| Metric (%, test set) | AOC-IDS paper | AOC-IDS reproduced (A0) | UEFT-IDS core (A3) | UEFT-IDS full (A5) | Δ A5 − A0 (pp) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Accuracy | 88.90 | 88.91 ± 1.16 | 86.35 ± 4.08 | 87.35 ± 1.75 | -1.55 | 0.125 |
| Precision | – | 86.20 ± 1.68 | 87.51 ± 2.57 | 84.89 ± 3.24 | -1.31 | 0.625 |
| Recall | – | 95.90 ± 0.91 | 89.02 ± 10.68 | 94.89 ± 3.10 | -1.01 | 0.812 |
| F1 | 90.81 | 90.78 ± 0.86 | 87.87 ± 4.70 | 89.53 ± 1.28 | -1.25 | 0.125 |
| False-positive rate | ≈ 20.7 | 20.34 ± 3.02 | 17.19 ± 5.62 | 22.61 ± 6.35 | +2.27 | 0.812 |
| True-negative rate | – | 79.66 ± 3.02 | 82.81 ± 5.62 | 77.39 ± 6.35 | -2.27 | 0.812 |
| AUROC | – | 91.62 ± 1.04 | 92.12 ± 0.73 | 92.62 ± 0.48 | +1.00 ✓ | 0.188 |
| FPR at 95 % TPR | – | 17.53 ± 1.37 | 18.64 ± 1.61 | 20.03 ± 3.01 | +2.50 | 0.062 |
| ECE (calibration error) | – | 60.92 ± 1.18 | 12.90 ± 4.26 | 10.78 ± 2.43 | -50.14 ✓ | 0.062 |
| Pseudo-label precision, last round | – | 74.29 ± 3.86 | 80.30 ± 10.52 | 76.48 ± 8.67 | +2.19 ✓ | 0.625 |
| Accept-tier precision (labels trained on) | – | – | 99.66 ± 0.11 | 99.61 ± 0.15 | – | – |
| Minutes per run | – | 7.32 ± 0.26 | 6.90 ± 0.10 | 3.68 ± 0.05 | -3.65 ✓ | 0.062 |

## UNSW-NB15

| Metric (%, test set) | AOC-IDS paper | AOC-IDS reproduced (A0) | UEFT-IDS core (A3) | UEFT-IDS full (A5) | Δ A5 − A0 (pp) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Accuracy | 89.19 | 89.51 ± 1.02 | 76.89 ± 0.34 | 76.69 ± 0.15 | -12.83 | 0.062 |
| Precision | – | 93.88 ± 2.73 | 70.43 ± 0.30 | 70.26 ± 0.13 | -23.62 | 0.062 |
| Recall | – | 86.78 ± 4.52 | 100.00 ± 0.00 | 100.00 ± 0.00 | +13.22 ✓ | 0.062 |
| F1 | 90.14 | 90.07 ± 1.37 | 82.65 ± 0.21 | 82.53 ± 0.09 | -7.54 | 0.062 |
| False-positive rate | ≈ 11.3 | 7.14 ± 3.46 | 51.43 ± 0.75 | 51.87 ± 0.33 | +44.73 | 0.062 |
| True-negative rate | – | 92.86 ± 3.46 | 48.57 ± 0.75 | 48.13 ± 0.33 | -44.73 | 0.062 |
| AUROC | – | 96.62 ± 0.22 | 96.59 ± 0.52 | 96.71 ± 0.18 | +0.09 ✓ | 0.312 |
| FPR at 95 % TPR | – | 23.32 ± 2.16 | 23.81 ± 3.00 | 24.68 ± 0.84 | +1.35 | 0.188 |
| ECE (calibration error) | – | 34.30 ± 3.88 | 20.82 ± 0.17 | 20.74 ± 0.25 | -13.56 ✓ | 0.062 |
| Pseudo-label precision, last round | – | 99.18 ± 0.52 | 87.82 ± 2.15 | 87.93 ± 2.07 | -11.25 | 0.062 |
| Accept-tier precision (labels trained on) | – | – | 91.65 ± 0.15 | 91.79 ± 0.14 | – | – |
| Minutes per run | – | 53.81 ± 0.41 | 9.94 ± 0.20 | 4.80 ± 0.06 | -49.01 ✓ | 0.062 |

## Per seed: unmodified original code vs reproduction (A0) vs UEFT-IDS full (A5)

`identical` = same test confusion counts. Small differences on GPU can come from non-deterministic CUDA kernels; on CPU the two are bit-exact (tests/test_regression.py).

| dataset | seed | original: acc / F1 / FPR | A0: acc / F1 / FPR | original = A0 (counts) | A5: acc / F1 / FPR |
|---|---|---|---|---|---|
| nsl | 5009 | – | 86.92 / 89.35 / 25.55 | – | 85.69 / 88.62 / 30.43 |
| nsl | 5010 | – | 88.95 / 90.68 / 18.18 | – | 86.09 / 88.84 / 28.60 |
| nsl | 5011 | – | 89.45 / 91.19 / 19.01 | – | 89.65 / 91.26 / 17.34 |
| nsl | 5012 | – | 89.88 / 91.55 / 18.67 | – | 86.57 / 88.41 / 17.99 |
| nsl | 5013 | – | 89.32 / 91.15 / 20.31 | – | 88.76 / 90.53 / 18.69 |
| unsw | 5009 | – | 87.69 / 87.64 / 1.95 | – | 76.89 / 82.65 / 51.43 |
| unsw | 5010 | – | 90.05 / 90.84 / 9.36 | – | 76.78 / 82.59 / 51.66 |
| unsw | 5011 | – | 90.01 / 90.84 / 9.93 | – | 76.66 / 82.51 / 51.93 |
| unsw | 5012 | – | 89.90 / 90.35 / 5.19 | – | 76.59 / 82.47 / 52.09 |
| unsw | 5013 | – | 89.91 / 90.69 / 9.27 | – | 76.52 / 82.42 / 52.25 |

**UNSW initial epochs (SPEC §2 G9):** 800 — chosen as closest to the paper's A0 accuracy/F1: 800 epochs: acc 89.51, F1 90.07; 300 epochs: acc 88.44, F1 89.61

**Hyperparameters (§7.3 grid, stream ground truth only):** {'tau_acc': 0.5, 'conf_hi_a': 0.6, 'buffer_mult': 0.2} — no grid config reached A0's stream F1, SPEC defaults kept (27 configs, seeds [101, 102], stream_limit 20000).

Runs per column: NSL A0: n = 5; NSL A3: n = 5; NSL A5: n = 5; UNSW A0: n = 5; UNSW A3: n = 5; UNSW A5: n = 5.

Full ablation (A0–A6), paired tests, §9 criteria, shift streams and deviations: `results/tables/main.md`.
