# Reproducing AOC-IDS (arm A0) — SPEC §6 Phase 0

## Commands
```
pytest -q                         # bit-exact regression vs online_training.py
bash scripts/run_arms.sh          # A0: NSL; UNSW at 800 and 300 initial epochs; 5 seeds each
bash scripts/sweep_flip.sh        # A0 flip_percent ∈ {0,0.05,0.1,0.2,0.3}, NSL, 5 seeds
python scripts/aggregate.py       # -> results/tables/main.md
```

## Results (test set, mean ± SD over seeds 5009–5013)
| dataset | epochs | acc | F1 | FPR | paper acc / F1 |
|---|---|---|---|---|---|
| NSL | 4 | pending | pending | pending | 88.90 / 90.81 |
| UNSW | 800 | pending | pending | pending | 89.19 / 90.14 |
| UNSW | 300 | pending | pending | pending | 89.19 / 90.14 |

UNSW epochs choice (G9): pending — keep whichever reproduces the paper.

## Hardware / software
- Windows 11, CPU only (torch 2.15.0+cpu), Python 3.13.2, numpy 2.2.3, scikit-learn 1.6.1, pandas 2.2.3, scipy 1.15.2.
- Runtime: pending.

## Local dev runs (not the reproduction)
`bash scripts/run_dev.sh` → NSL A0, seeds 5009–5011, first 20,000 stream rows. Full runs happen on Kaggle.
