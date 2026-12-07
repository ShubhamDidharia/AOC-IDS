# §7.3 grid — A5, NSL, tuning seeds 101,102, stream_limit 20000

Stream metrics pooled over all rounds and seeds, from stream ground truth only (no test set).
A0 stream F1 = 89.46, FPR = 18.25. Eligible: stream F1 ≥ A0's. Winner: lowest stream FPR among eligible (ties → closest to defaults).

| tau_acc | conf_hi_a | buffer_mult | stream F1 | stream FPR | eligible | winner |
|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.1 | 85.46 | 28.28 | no |  |
| 0.5 | 0.6 | 0.1 | 85.46 | 28.29 | no |  |
| 0.6 | 0.7 | 0.1 | 85.45 | 28.32 | no |  |
| 0.4 | 0.6 | 0.1 | 85.44 | 28.34 | no |  |
| 0.6 | 0.6 | 0.1 | 85.42 | 28.38 | no |  |
| 0.4 | 0.7 | 0.1 | 85.42 | 28.38 | no |  |
| 0.6 | 0.5 | 0.1 | 85.42 | 28.39 | no |  |
| 0.4 | 0.5 | 0.1 | 85.41 | 28.42 | no |  |
| 0.5 | 0.7 | 0.1 | 85.40 | 28.43 | no |  |
| 0.5 | 0.6 | 0.2 | 85.35 | 28.56 | no |  |
| 0.6 | 0.7 | 0.2 | 85.35 | 28.57 | no |  |
| 0.4 | 0.7 | 0.2 | 85.34 | 28.60 | no |  |
| 0.5 | 0.5 | 0.2 | 85.33 | 28.61 | no |  |
| 0.5 | 0.6 | 0.3 | 85.32 | 28.66 | no |  |
| 0.6 | 0.6 | 0.2 | 85.31 | 28.67 | no |  |
| 0.4 | 0.5 | 0.2 | 85.30 | 28.68 | no |  |
| 0.6 | 0.7 | 0.3 | 85.30 | 28.69 | no |  |
| 0.5 | 0.7 | 0.2 | 85.29 | 28.71 | no |  |
| 0.6 | 0.5 | 0.3 | 85.29 | 28.72 | no |  |
| 0.6 | 0.5 | 0.2 | 85.28 | 28.73 | no |  |
| 0.4 | 0.6 | 0.2 | 85.28 | 28.73 | no |  |
| 0.5 | 0.5 | 0.3 | 85.28 | 28.74 | no |  |
| 0.4 | 0.7 | 0.3 | 85.27 | 28.75 | no |  |
| 0.4 | 0.6 | 0.3 | 85.27 | 28.77 | no |  |
| 0.5 | 0.7 | 0.3 | 85.25 | 28.80 | no |  |
| 0.4 | 0.5 | 0.3 | 85.23 | 28.84 | no |  |
| 0.6 | 0.6 | 0.3 | 85.22 | 28.88 | no |  |

Chosen: {'tau_acc': 0.5, 'conf_hi_a': 0.6, 'buffer_mult': 0.2} (no config reached A0's stream F1 → SPEC defaults kept)
Configs evaluated: 27 / 27.
