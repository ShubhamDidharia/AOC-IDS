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
| `grid` | §7.3 grid (`scripts/grid.py`): A5 × 27 configs + A0, NSL, tuning seeds 101/102, selected on stream ground truth only → `results/grid/winner.json`, `results/tables/grid.md`. Its flags are then added to every later run. `GRID_LIMIT=20000` makes it cheaper |
| `repro` | A0 NSL; A0 UNSW at 800 and 300 initial epochs (tags `e800`, `e300`) — the G9 choice |
| `arms` | A0 A1 A3 A4 A5 A6 × {nsl, unsw} × seeds 5009–5013 (A2 = A3 after the K = 1 fallback; add with `ARMS=`) |
| `shift` | S1 benign_holdout (NSL + UNSW) and S2 family_holdout (NSL) for A0 A3 A4 A5 |
| `analyst` | A4 + `--review_budget 0.10` on S1 (tag `rb0.10`; **uses stream labels**, reported separately) |
| `deviations` | spec setting vs chosen deviation: A1 `--prototypes auto` (NSL, UNSW), A3 `--calib single`, A3 `--fix_pi 0.5`, A5 `--buffer_mult 3` (NSL) |
| `sweep` | A0 `flip_percent ∈ {0, 0.05, 0.1, 0.2, 0.3}`, NSL (`scripts/sweep_flip.sh` does the same alone) |
| `aggregate` | tables + plots |

Env: `PY`, `SEEDS` (default 5009-5013), `CUDA` (GPU index; CPU is used if no GPU), `UNSW_EPOCHS` (default 800),
`GRID_LIMIT` (default 0 = full stream), `ARMS`, `SHIFT_ARMS`. Delete `results/grid/winner.json` to run the presets as they are.
The post-initial-training checkpoint is cached per (dataset, seed, epochs, device) in `ckpt/` and shared by all arms.

## A0 reproduction (test set, mean ± SD over seeds 5009–5013) — fill from results/tables/main.md §1/§7
| dataset | epochs | acc | F1 | FPR | paper acc / F1 | within ±1.0 acc? |
|---|---|---|---|---|---|---|
| NSL | 4 | pending | pending | pending | 88.90 / 90.81 | pending |
| UNSW | 800 | pending | pending | pending | 89.19 / 90.14 | pending |
| UNSW | 300 | pending | pending | pending | 89.19 / 90.14 | pending |

UNSW epochs choice (G9): pending — keep whichever reproduces the paper. If it is 300, re-run the UNSW arms with
`UNSW_EPOCHS=300 STAGES="arms shift analyst aggregate" bash scripts/run_arms.sh` (move the e800 UNSW files away first).

## Frozen hyperparameters
The `grid` stage picks tau_acc ∈ {0.4, 0.5, 0.6} × conf_hi_a ∈ {0.5, 0.6, 0.7} × buffer_mult ∈ {0.1, 0.2, 0.3}
(DEVIATION: spec {2, 3, 4} never binds on NSL, PROGRESS Phase 5) by lowest stream FPR at stream F1 ≥ A0's, on
tuning seeds 101/102 — never the test set. If no config reaches A0's stream F1, the presets' values are kept.
Winner on the full grid: pending → after the Kaggle run, copy it into the `ueft/config.py` presets with a comment
(SPEC §7.3) so later runs no longer depend on `winner.json`. The same values are used for UNSW unchanged.
Other values stay at the SPEC defaults (q_max 2, PSI β 0.2 / window 3, proto EMA 0.3).
Recorded deviations (results/PROGRESS.md): K = 1 (Phase 1 fallback); classwise temperature (Phase 2);
`psi_ref pred_normal`, `drift_scope both` (Phase 4); A5 `buffer_mult 0.2` (Phase 5); XAI via LightGBM
`pred_contrib`, L1-normalised attributions (Phase 6). The `deviations` stage runs the spec setting next to each.

## Hardware / software
- Dev (local): Windows 11, CPU only; Python 3.13.2, torch 2.15.0+cpu, numpy 2.2.3, scikit-learn 1.6.1,
  pandas 2.2.3, scipy 1.15.2, lightgbm 4.7.0, matplotlib 3.10.6.
- Final runs: Kaggle notebook — record GPU/CPU type, versions (`pip freeze`) and total runtime here: pending.

## Local CPU files
`results/local_cpu/` holds the one full-stream A0 run (NSL, seed 5009) and logs made on the local CPU during Phase 0.
They are kept out of `results/*.json` so Kaggle runs neither skip nor mix with them.

## Local dev runs (not the reproduction)
`ARMS="A0 A3" bash scripts/run_dev.sh` → NSL, seeds 5009–5011, first 20,000 stream rows →
`results/tables/dev.md`, `results/plots/dev/`. Dev proxies only; the Done-when gates use the full runs.
