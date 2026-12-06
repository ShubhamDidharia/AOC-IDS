# UEFT-IDS progress

## Phase 0 — PROVISIONAL (code + tests done; full-run gate deferred to Kaggle)  (2026-12-06)
- **What changed:** `ueft/` package (`backbone.py` verbatim AE/CRCLoss/setup_seed, `data.py`, `head.py` legacy head, `loop.py`, `metrics.py`, `config.py` with preset A0), `run.py`, `scripts/run_arms.sh`, `scripts/sweep_flip.sh`, `scripts/aggregate.py` (table only), `tests/`. Per-round + final JSON logging (§8). Initial checkpoint cached in `ckpt/{dataset}_{seed}_e{epochs}[_cpu].pt` with RNG state, so cached runs stay bit-exact.
- **Tests:** `pytest -q` → 4 passed in 74 s (CPU). `test_regression.py`: original `online_training.py` (run unmodified) vs `run.py --preset A0`, NSL seed 5009, first 6,000 stream rows → identical predictions in all 3 rounds and on the test set, both fresh and from the cached checkpoint.
- **Smoke run** (NSL, seed 5009, 6k-row stream, CPU): acc 88.22, F1 90.19, FPR 20.81, AUROC 94.50, ECE(A0 conf) 61.8; stream pseudo-label precision 0.754 → 0.760 over 3 rounds.
- **Run policy (user decision, 2026-12-06):** full runs are too slow on this CPU. Locally we use reduced dev runs (`scripts/run_dev.sh`: NSL, seeds 5009–5011, first 20,000 stream rows = 10 rounds, ~2.5 min). The full 5-seed, full-stream runs (`scripts/run_arms.sh`, `scripts/sweep_flip.sh`) will run in a Kaggle notebook once all phases are built; **only those count for the Done-when gates.**
- **Dev run, A0 NSL (3 seeds, 20k stream), mean ± SD:** acc 88.10 ± 2.97, F1 89.68 ± 3.01, FPR 16.54 ± 3.90, AUROC 92.35 ± 2.62, ECE 61.37 ± 1.75. Per seed acc 89.01 / 84.78 / 90.50. Table: `results/tables/dev.md`.
- **Full-stream data point:** seed 5009 (51 rounds, 7 min): acc 86.92, F1 89.35, FPR 25.55, AUROC 91.30; PL precision 0.754 → 0.687 (the decay of the paper's Table IV). The run was stopped before seeds 5010–5013.
- **Done-when results:** deferred to the Kaggle full runs.
  - NSL acc within ±1.0 of 88.90 / F1 90.81 → pending
  - UNSW acc within ±1.0 of 89.19 / F1 90.14 → pending (300 vs 800 epochs, G9)
  - Test FPR logged (expect ≈20.7 NSL / ≈11.3 UNSW) → pending
  - `results/REPRO.md` → template written, numbers pending
- **Deviations from spec:** none. Implementation notes: legacy head keeps utils.evaluate's separate forward passes and sorted arrays (needed for bit-exactness); A0 AUROC/FPR@95TPR use `s_G` = log pdf_a − log pdf_n of the winning branch; A0 ECE is top-label ECE on min-max-normalised raw difference (§4.3).
- **Environment:** installed CPU `torch 2.15.0` + `pytest` (no CUDA build; the MX450 GPU is unused).
- **Open issues / TODO(spec):**
  - Per-family "seen vs unseen" split (§8) needs an attack-name column that the PKDD CSVs don't have; only DoS/Probe/R2L/U2R recall is logged.
  - UNSW at 800 epochs on CPU is estimated at several hours for 5 seeds → Kaggle.
  - FPR@95TPR for A0 is unstable (seed 5010: 81.6%) because the legacy score `s_G` orders samples poorly away from the decision boundary. Check again when the calibrated score exists (Phase 2).

## Phase 1 — FALLBACK-APPLIED (posterior head, K = 1)  (2026-12-06)
- **What changed:** `ueft/prototypes.py` (spherical k-means, cosine-silhouette K selection over {1,2,4,6,8,12,16} on ≤10k rows, warm-start + EMA α=0.3, mode-vs-service table); `ueft/head.py` posterior mode (EM with free π, ≤200 iters, tol 1e-6, σ floor 1e-4, log space; fusion z = (logit_en+logit_de)/2, predict z>0); `loop.py` routes through `_predict` for both heads; flags `--head posterior`, `--prototypes {1,auto}`, `--proto_ema`; preset **A1**. Results JSON gains `prototypes_init` (silhouette curve, K, mode table) and per-round `K`, `fits`, `mode_hist_en`, `proto_cos_old_new`.
- **Tests:** `pytest -q` → 8 passed in 78 s. New: EM recovers μ/σ/π within ±0.02; log-odds sign = density comparison; K selection finds 4 planted clusters and K=1 on noise; EMA keeps unit norm; **K=1 + posterior + π=0.5 agrees with legacy per-branch decisions on ≥ 99%** (NSL subset).
- **Mode sanity check (seed 5009):** encoder modes match services, NMI(mode, service) = 0.75 on X0 normals (separate modes for http, smtp, domain_u, ftp_data, ftp, telnet, urp_i, eco_i, private, …).
- **Chosen K (silhouette):** 5009 en16/de16, 5010 en16/de2, 5011 en16/de12. The silhouette keeps rising with K, so the largest candidate (16) usually wins on the encoder.
- **Dev runs (NSL, seeds 5009–5011, 20k-row stream), mean ± SD:**

  | arm | acc | F1 | FPR | FPR@95TPR | AUROC | ECE |
  |---|---|---|---|---|---|---|
  | A0 | 88.10 ± 2.97 | 89.68 ± 3.01 | **16.54 ± 3.90** | 39.44 ± 36.57 | 92.35 ± 2.62 | 61.37 ± 1.75 |
  | A1 K auto (tag `kauto`) | 87.72 ± 1.71 | 89.90 ± 1.18 | 23.09 ± 5.92 | 21.85 ± 4.59 | 93.84 ± 0.57 | 10.94 ± 1.85 |
  | **A1 = K=1 (fallback, now the A1 preset)** | 88.19 ± 2.29 | 90.11 ± 1.85 | 20.09 ± 6.30 | 18.75 ± 3.78 | 94.06 ± 0.44 | 10.50 ± 2.27 |

- **Done-when (dev proxy):** A1 FPR < A0 FPR → 23.09 vs 16.54 → **FAIL**. F1 ≥ A0 − 0.5 → 89.90 vs 89.18 → pass. Fallback (posterior, K=1): FPR 20.09 → also FAIL.
- **Finding:** ranking quality improves (AUROC +1.5, FPR@95TPR 39 → 22, ECE 61 → 11), but the operating point moves toward "attack" (recall 91.6 → 95.9, FPR up). EM learns π_attack ≈ 0.59–0.68 on the training pool, while the true attack share of NSL train is ≈ 0.47. The z > 0 threshold therefore labels more traffic as attack. Per-seed FPR varies a lot (A0 seed 5010: 14.0%, recall only 83.8%), so 3 seeds × 10 rounds is weak evidence.
- **Deviations from spec:** K is chosen per branch (the spec lists K selection under "per branch"; it could also be read as one shared K). Prototypes are refreshed once more before the final test evaluation.
- **Open issues / TODO(spec):**
  - The gate needs the Kaggle full runs. If it fails there too, the spec fallback is "keep the posterior head, set K=1, record". On the dev runs that fallback also fails.
  - Any fix to the operating point (e.g. fixing π, or a threshold other than z > 0) is not in the spec; needs your decision.
- **Decision (user, 2026-12-06): apply the spec fallback.** The `A1` preset is now `head=posterior, prototypes=1` (`ueft/config.py`); A3+ inherit K = 1. Multi-prototype K = auto stays available via `--prototypes auto`. Dev result files were relabelled to match: K = auto runs → tag `kauto`, K = 1 runs → the untagged A1 files (each JSON's `config.prototypes` records what actually ran). Negative result to report: on the dev runs, multi-prototype anchors did not lower FPR.
- **Still to confirm on Kaggle:** A0 vs A1 (K=1) vs A1 `--prototypes auto` on the full runs.

## Phase 2 — PASSED with deviation `--calib classwise` (spec single-T fails the reliability check)  (2026-12-06)
- **What changed:** `ueft/evidence.py` (s_G = z; Δ_ED + branch_conflict; per-prototype Mahalanobis with Ledoit–Wolf, centred on μ_k*, refit each round on the anchor pool; n(x) = anchor-pool CDF); `ueft/calibration.py` (T by bounded NLL search on X0 with true labels, T ∈ [0.05, 20]; p_cal, conf = |2p−1|, entropy, ECE with 15 bins on p_cal, reliability per conf decile); head split into `fit_posterior` / `apply_posterior`; flags `--evidence/--no-evidence`, `--calibrate` (posterior head only). Per-round JSON: `T`, NLL on X0 at T=1 and at T, `evidence{…}`, `calib{ece_stream, conf_mean, H_mean, reliability}`. Final: `ece` (top-label, on p_cal), `ece_p`, `ece_uncal`, `T`, test `evidence`, pooled `stream_reliability`.
- **Tests:** `pytest -q` → 12 passed in 51 s. New: T lowers NLL vs T=1; entropy/conf/ECE identities; Mahalanobis = `scipy.spatial.distance.mahalanobis` to 1e-8; n(x) ∈ [0, 1]; branch disagreement.
- **Behaviour unchanged:** A1 + `--evidence --calibrate` (tag `p2`) gives identical confusion counts and per-round pseudo-labels to A1 on all 3 dev seeds.
- **Done-when (dev runs, NSL, seeds 5009–5011, 20k stream):**
  - Test ECE(p_cal) < ECE(A0 conf): 0.21 / 0.19 / 0.23 vs 0.62 / 0.59 / 0.62 → **PASS**. But the *uncalibrated* posterior is better still (0.12 / 0.11 / 0.08): temperature scaling makes ECE worse.
  - Stream error rate rises as conf falls (monotone-ish): pooled error per conf decile, low → high, seed 5009 = 0.21, 0.03, 0.03, 0.19, 0.88, 0.44, 0.04, 0.00, 0.01, 0.03 (same shape on all seeds) → **FAIL**.
- **Diagnosis:** T sits at its upper bound (20) in every round; X0 NLL falls from 3.3–15 at T=1 to 0.5–1.0 at T=20, so it would go higher. Cause: the fitted normal component is very narrow (σ_n ≈ 0.003 vs σ_a ≈ 0.036), so z is bounded for predicted normals (z ∈ [−4.3, 0]) and unbounded for predicted attacks (up to ≈ 3,100). One temperature cannot fit both: every predicted normal ends up at conf ≈ 0.09 although only ≈ 2% of them are wrong. Within predicted attacks, error falls monotonically with |z| (0.94, 0.84, 0.29, 0.05, 0, … by decile, seed 5011 held-out stream rows) — the signal is there, the single-T conf just folds the two classes together.
- **Evidence signals look useful:** branch conflict on 9–20% of test samples; error 24–36% with conflict vs 7.5–8% without. Novelty adds little for predicted normals with K=1 (almost none reach n ≥ 0.95).
- **Consequence for Phase 3 if unchanged:** conf_hi = ramp(conf; 0.6, 0.9) is unreachable for predicted normals (needs |z| ≥ 28 at T=20; their max is 4.3), so Accept would contain attacks only.
- **Decision (user, 2026-12-06): add class-conditional temperature as `--calib classwise`** (default stays `single` = spec). p_cal = σ(z/T_n) for z ≤ 0, σ(z/T_a) for z > 0; each T fit by NLL over log T on the X0 samples on that side; T_n ∈ [0.05, 20], T_a ∈ [0.05, 1e4]. Sign-preserving and monotone, so predictions are unchanged. New test `test_classwise_temperature`; `pytest -q` → 13 passed in 58 s.
- **Rerun with `--calib classwise` (tag `p2cw`, same 3 dev seeds):** predictions identical to A1 on all seeds. T_n ≈ 0.8–1.0, T_a ≈ 65–960 (varies by round).

  | seed | ECE A0 conf | ECE uncalibrated | ECE single T | **ECE classwise** | stream error per conf decile, low → high |
  |---|---|---|---|---|---|
  | 5009 | 0.624 | 0.122 | 0.212 | **0.047** | 0.96, 0.69, 0.12, 0.02, 0.02, 0.02, 0.01, 0.01, 0.00, 0.00 |
  | 5010 | 0.593 | 0.114 | 0.190 | **0.095** | 0.87, 0.40, 0.05, 0.03, 0.02, 0.01, 0.01, 0.00, 0.00, 0.00 |
  | 5011 | 0.624 | 0.079 | 0.228 | **0.109** | 0.87, 0.30, 0.03, 0.02, 0.01, 0.01, 0.02, 0.00, 0.00, 0.00 |

- **Done-when with `--calib classwise` (dev proxy):** test ECE(p_cal) < ECE(A0 conf) → 0.084 vs 0.614 (mean) → **PASS**. Stream error rises monotonically as conf falls → **PASS** on all 3 seeds. The lowest-conf decile is 87–96% wrong, almost all predicted attacks that are really normal: exactly what the Phase 3 gate should keep out of training.
- **Decision (user, 2026-12-06): gated arms (A2, A3 and later) use `--calib classwise`.** Phase 3 bakes it into those presets. With single T no predicted normal can reach conf_hi (see diagnosis above).
