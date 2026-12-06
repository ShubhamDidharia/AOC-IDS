# Reproduction and final runs — SPEC §6 Phase 0 / Phase 7, §12

## Commands
```bash
pip install -r requirements.txt
pytest -q                                            # incl. bit-exact regression vs online_training.py
bash scripts/run_arms.sh                             # everything below; resumable (finished runs are skipped)
python scripts/aggregate.py --plots results/plots    # -> results/tables/main.md + results/plots/plot1-6
```
`scripts/run_arms.sh` stages (`STAGES=...`, default all, in this order):

| stage | runs |
|---|---|
| `repro` | A0 NSL; A0 UNSW at 800 and 300 initial epochs (tags `e800`, `e300`) — the G9 choice |
| `arms` | A0 A1 A3 A4 A5 A6 × {nsl, unsw} × seeds 5009–5013 (A2 = A3 after the K = 1 fallback; add with `ARMS=`) |
| `shift` | S1 benign_holdout (NSL + UNSW) and S2 family_holdout (NSL) for A0 A3 A4 A5 |
| `analyst` | A4 + `--review_budget 0.10` on S1 (tag `rb0.10`; **uses stream labels**, reported separately) |
| `sweep` | A0 `flip_percent ∈ {0, 0.05, 0.1, 0.2, 0.3}`, NSL (`scripts/sweep_flip.sh` does the same alone) |
| `aggregate` | tables + plots |

Env: `PY`, `SEEDS` (default 5009-5013), `CUDA` (GPU index; CPU is used if no GPU), `UNSW_EPOCHS` (default 800).
The post-initial-training checkpoint is cached per (dataset, seed, epochs, device) in `ckpt/` and shared by all arms.

## A0 reproduction (test set, mean ± SD over seeds 5009–5013) — fill from results/tables/main.md §1/§7
| dataset | epochs | acc | F1 | FPR | paper acc / F1 | within ±1.0 acc? |
|---|---|---|---|---|---|---|
| NSL | 4 | pending | pending | pending | 88.90 / 90.81 | pending |
| UNSW | 800 | pending | pending | pending | 89.19 / 90.14 | pending |
| UNSW | 300 | pending | pending | pending | 89.19 / 90.14 | pending |

UNSW epochs choice (G9): pending — keep whichever reproduces the paper. If it is 300, re-run the UNSW arms with
`UNSW_EPOCHS=300 STAGES="arms shift analyst aggregate" bash scripts/run_arms.sh` (move the e800 UNSW files away first).

## Frozen hyperparameters (ueft/config.py presets)
SPEC defaults for τ_acc = 0.5, conf_hi a = 0.6, q_max = 2, PSI β = 0.2 / window 3, proto EMA 0.3.
The §7.3 grid was not run (Phase 3 accept rate was 71–83 %, above the 40 % trigger).
Recorded deviations (results/PROGRESS.md): K = 1 (Phase 1 fallback); classwise temperature (Phase 2);
`psi_ref pred_normal`, `drift_scope both` (Phase 4); A5 `buffer_mult 0.2` (Phase 5); XAI via LightGBM
`pred_contrib`, L1-normalised attributions (Phase 6).

## Hardware / software
- Dev (local): Windows 11, CPU only; Python 3.13.2, torch 2.15.0+cpu, numpy 2.2.3, scikit-learn 1.6.1,
  pandas 2.2.3, scipy 1.15.2, lightgbm 4.7.0, matplotlib 3.10.6.
- Final runs: Kaggle notebook — record GPU/CPU type, versions (`pip freeze`) and total runtime here: pending.

## Local dev runs (not the reproduction)
`ARMS="A0 A3" bash scripts/run_dev.sh` → NSL, seeds 5009–5011, first 20,000 stream rows →
`results/tables/dev.md`, `results/plots/dev/`. Dev proxies only; the Done-when gates use the full runs.
