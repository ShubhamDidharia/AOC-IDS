# Leakage audit (SPEC §9)

**Why this file exists:** SPEC §9 says that a result above the paper's fully-labelled offline ceiling must be checked
for test-set leakage before it is reported. On UNSW-NB15, the run-3 UEFT-IDS full arm (A5) reaches test accuracy
89.93 and F1 90.48. The ceiling is 89.67 / 90.12. The margins are +0.26 / +0.36 pp, which is within one SD over
seeds. The A0 reproduction (89.51 / 90.07) also sits above the paper's own A0 (89.19 / 90.14 F1).

## 1. Where the test set enters the code

The test set is used only at the end of a run. Checked with
`grep -rn "x_test\|y_test" ueft/ run.py scripts/ tuning/` (2026-12-07):

- The test file is read in one place, `ueft/data.py` `load_dataset`, and returned as `Dataset.x_test/y_test`.
- It is used only in `run.py` `run_one`, after the stream has ended:
  - `final_eval(...)`, the single test evaluation;
  - `mode_mask(...)`, which only selects the S1 held-out-service rows of the test set for reporting.
- `online_phase` (the whole online loop) receives the **training file only**: `x_train, y_train`. The `x_test`
  arguments in `ueft/head.py` are the generic name for "rows to predict"; in the loop they are stream batches.
- `--stream_only` runs (all tuning, `tuning/`) return before `final_eval`, so they never read the test labels.

## 2. Where each method setting came from

| Setting | Chosen on | Test set used? |
|---|---|---|
| Probe decision head (run 3) | Run-2 STREAM: the SPEC 1-D mixture head gave stream FPR 24.3–25.7 % at stream recall 100 % on every UNSW seed (A3, A5). Run 2's test FPR (≈ 51 %) showed the same failure. | Motivated by both; the stream alone suffices (numbers above) |
| Operating point `target_fpr = 0.005` | Pre-registered rule, written before any result, applied to stream labels of seeds 5009/5010, `--stream_only` (`results/PROGRESS.md`, `tuning/summary.md`) | No |
| `--psi_absorb pred_normal` (drift fix) | Stream tier fractions (Accept collapse to 0 %) in `--stream_only` runs | No |
| Gate defaults (`tau_acc`, `conf_hi_a`) | SPEC defaults; run 2's §7.3 grid (stream, tuning seeds) did not beat them | No |
| UNSW initial epochs 800 (G9) | Test accuracy/F1 of **A0** versus the paper. The spec prescribes this as a reproduction choice for the baseline, not a choice for the method. | Yes, for A0 only; SPEC §2 G9 |
| Earlier deviations (classwise calibration, `psi_ref`, `drift_scope`, buffer 0.2·\|X0\|) | Stream / X0 diagnostics, user decisions recorded in `results/PROGRESS.md` | No |

**Honest caveat.** Each run's test numbers were looked at after the run (runs 2 and 3), and the next run was planned
with them in view. Every parameter was then selected on stream labels only. Still, any iteration of the form "see
test → change method" is a mild form of adaptive overfitting to the test set. That is why run 4 changes no
method setting: it adds seeds and the G7 side note only.

## 3. Why exceeding the ceiling is plausible

- The paper's "fully-labelled ceiling" is the paper's own offline training run. It is not a bound on any model. Our A0
  reproduction already lands at it (F1 90.07 versus 90.12).
- UEFT-IDS trains on X0 plus about 79 % of the stream as pseudo-labels with 99.7 % precision. That is close to a
  fully-labelled training set, so the ceiling is the expected level, not an anomaly.
- The A5 − ceiling margins (+0.26 / +0.36 pp) are smaller than the seed SD of A0 (1.02 / 1.37).

## 4. Verdict

No path from test labels into training, the head, the threshold or any selected hyperparameter was found. The one
test-based choice (G9 epochs) is the spec's own baseline-reproduction rule and is used identically by every arm.

## 5. Run 5: test-file scaling (SPEC §2 G7)

The reason is the feature ranges below, which use no labels. For full disclosure: one earlier mechanics smoke
(A5, seed 5009, 6,000 stream rows) had already shown a lower test FPR under train-fit scaling (3.29 vs 7.25), so the
effect was not unknown when this was decided. Both scalings are reported for every arm, so nothing is hidden by the
choice.
The AOC-IDS code fits a separate MinMaxScaler on the test file. Comparing per-feature min/max of `UNSWTrain.csv`
and `UNSWTest.csv` (labels never read):
- **Test range about half the train range:** `ct_flw_http_mthd` (0.53×), `is_ftp_login` (0.50×), `ct_ftp_cmd`
  (0.50×) and `sinpkt` (0.71×). These test values come out up to 2× larger than the same raw value in training.
- **Test range 1.5–1.9× the train range:** `tcprtt`, `synack`, `ackdat` and `djit`. These test values come out
  compressed.

That is an artificial shift between training and test. Scaling the test file with the scaler fit on the training file
(`--scaler train_fit`) is standard practice. It also uses no test statistics at all, while the paper's per-file
scaling uses the test file's own min/max. Under `train_fit`, 0.003 % of test cells fall outside [0, 1].

The change touches **evaluation only**. The training file is scaled identically, and the online phase and the initial
models are unchanged (`tests/test_runner.py::test_train_fit_scaler_keeps_training_data`). Every run, A0 included,
scores the same final model both ways (`final` = train-fit, `final.per_split_test` = paper scaling). Both are
reported side by side, and the comparison with the paper uses the paper scaling. No setting was chosen on either
test version.
