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

## Phase 3 — FAILED on test FPR (dev proxy); other 3 criteria PASS; recorded as a negative result  (2026-12-06)
- **What changed:** `ueft/triage.py` (memberships, rules, routing with τ_acc and default-deny, risk score R); `loop._triage_round`: batch + quarantine queue scored together, Accept (x, ŷ) → pool, Quarantine re-scored next round and dropped after q_max = 2, Review queue ranked by R and never trained on; optional `--review_budget` (off). Pool = X0 (true labels) ∪ accepted; RandomFlip forced to 0. Flags `--triage --tau_acc --conf_hi_a --q_max --review_budget`; presets **A2**, **A3** (posterior, K = 1, evidence, calibrate, `--calib classwise`, triage, flip 0). Per-round JSON: `tier_frac`, `accept{n, precision, acc, frac_attack}`, `accept_precision`, quarantine in/rescored/promoted/dropped/size, review in/queue size, error rate of Review and Quarantine items.
- **Implementation choices (spec silent):** Accept winning argmax but below τ_acc → Quarantine; ties broken Review > Quarantine > Accept. "Pseudo-label precision" = attack-class precision TP/(TP+FP), same as A0's `pl_precision`; label accuracy logged alongside (`accept.acc`).
- **A2 ≡ A3:** with the Phase 1 K = 1 fallback both presets have identical flags; one dev run serves both.
- **Tests:** `pytest -q` → 20 passed in 41 s. New `test_triage.py`: helpers; each Accept antecedent vetoes Accept; both Quarantine clauses; all three Review clauses; default-deny; τ_acc; tie order; risk sign; quarantine expiry after q_max (items quarantined every round are dropped on their 2nd re-score and never reach the pool).
- **Dev runs (NSL, seeds 5009–5011, 20k stream), mean ± SD:**

  | arm | acc | F1 | FPR | AUROC | ECE | recall |
  |---|---|---|---|---|---|---|
  | A0 | 88.10 ± 2.97 | 89.68 ± 3.01 | **16.54 ± 3.90** | 92.35 | 61.37 | 91.61 |
  | A1 (posterior, flip on) | 88.19 ± 2.29 | 90.11 ± 1.85 | 20.09 ± 6.30 | 94.06 | 10.50 | 94.45 |
  | A3 = A2 | 88.47 ± 1.52 | 90.48 ± 1.10 | 21.65 ± 4.00 | 93.54 | 8.83 | 96.14 |

- **Done-when (dev proxy), A3 vs A0:**
  - Accept-tier precision ≥ A0 pseudo-label precision every round → 0.985–0.999 vs 0.67–0.87, 30/30 rounds → **PASS**. Accept precision stays flat (no decay).
  - Test FPR A3 < A0 by ≥ 3 pp → 21.65 vs 16.54 (+5.1 pp) → **FAIL**.
  - Test F1 ≥ A0 − 0.5 → 90.48 vs 89.68 → **PASS**.
  - Accept rate ≥ 40 % → 71–83 % per round → **PASS**.
- **Diagnosis:**
  1. The gate filters labels as intended: Review items are 53–92 % mislabelled, Quarantine 15–58 %, Accept ≈ 1 %.
  2. Test FPR follows the decision head, not label noise. A1 (noisy, flipped labels) and A3 (clean labels) have the same FPR level; A0's legacy head is lower already in round 0 on the *same* initial model (seed 5010 stream FPR 0.12 vs 0.24). This is the Phase 1 operating-point problem (EM π_attack ≈ 0.6 vs true ≈ 0.47).
  3. Selection bias on seed 5010: the gate rejects the hard normals (normals predicted as attack), so only "easy" normals enter the pool. The normal component narrows (σ_n 0.0054 → 0.0009), stream FPR climbs 0.24 → 0.39 and Accept drifts towards attack (frac_attack 0.46 → 0.58 vs true 0.47). Seeds 5009/5011 show it mildly.
- **Open decision:** Phase 3 has no FPR fallback in the spec. Report as negative, or test an operating-point change (not in spec), e.g. posterior with π fixed at 0.5.
- **Decision (user, 2026-12-06): try π fixed at 0.5.** Added `--fix_pi` (DEVIATION; default None = spec free π). Dev runs tagged `pi05`:

  | arm | acc | F1 | FPR | AUROC | recall |
  |---|---|---|---|---|---|
  | A0 | 88.10 ± 2.97 | 89.68 ± 3.01 | **16.54 ± 3.90** | 92.35 | 91.61 |
  | A1, π free | 88.19 ± 2.29 | 90.11 ± 1.85 | 20.09 ± 6.30 | 94.06 | 94.45 |
  | A1, π = 0.5 | 87.67 ± 3.12 | 89.36 ± 3.12 | 17.66 ± 7.45 | 93.63 | 91.70 |
  | A3, π free | 88.47 ± 1.52 | 90.48 ± 1.10 | 21.65 ± 4.00 | 93.54 | 96.14 |
  | A3, π = 0.5 | 88.16 ± 2.46 | 90.13 ± 2.00 | 20.77 ± 3.55 | 93.55 | 94.91 |

  Per seed, A3 π = 0.5 vs A0 test FPR: 19.1 vs 21.0, 24.9 vs 14.0, 18.4 vs 14.6. Accept precision still ≥ A0 PL precision in 30/30 rounds; accept rate 72–84 %.
- **Finding:** π = 0.5 brings the *ungated* posterior head close to A0 (17.7 vs 16.5) but barely moves the gated arm (21.7 → 20.8). With the gate on, the main FPR driver is the selection bias: hard normals never enter the pool, the normal component narrows (seed 5010: σ_n 0.0067 → 0.0011) and stream FPR climbs (0.20 → 0.37), while Accept drifts towards attack (frac_attack 0.45 → 0.58 vs true 0.47). Round-0 stream FPR is also still above A0 on seed 5010 (0.20 vs 0.12) with the same initial model, so the fused posterior rule adds some false positives on its own.
- **Phase 3 status (dev proxy):** test-FPR criterion **FAILED** with and without π = 0.5; the other three criteria pass. `--fix_pi` stays available but off by default. The full Kaggle runs decide the final verdict.
- **Decision (user, 2026-12-06):** record Phase 3 as FAILED on the test-FPR criterion and stop. Phase 4 starts on the user's request. Defaults unchanged: A2/A3 use free π (`--fix_pi` off).

## Phase 4 — FAILED on the label-free injected-mode FPR criterion (dev proxy); other 2 criteria PASS; analyst arm documented as positive result  (2026-12-06)
- **Started by user decision** although Phase 3 failed its FPR criterion (CLAUDE.md normally blocks this).
- **What changed:** `ueft/drift.py` (per-dim 10-quantile bins from X0-normal embeddings under the current model, PSI with ε = 1e-4, frozen + EMA (β = 0.2) references, D_t = rolling mean of 3 PSI_ema, `AnchorReservoir` FIFO capped at 0.5·|X0 normals|); `data.py` shift streams S1 `benign_holdout` (NSL service_domain_u / UNSW service_dns) and S2 `family_holdout` (NSL R2L), injected only in the stream's second half (own RNG, seed + 202); loop: D_t feeds triage, accepted normals update the EMA, accepted normals with conf ≥ 0.9 and nov_hi = 0 enter the reservoir, anchor pool = X0 normals ∪ reservoir (prototypes + Mahalanobis); per-round shift metrics `tag_n`, `tag_pred_attack` (S1 = FPR on the injected mode, S2 = recall on R2L), `tag_accept_frac`, `tag_accept_acc`; final `mode_fpr` on test normals of the held-out service (S1). Flags `--drift --anchor_track --shift {none,benign_holdout,family_holdout}`; preset **A4**.
- **Implementation choices (spec silent):** EMA proportions start at the frozen ones and are re-applied to each round's edges; a batch without predicted normals gives PSI = NaN and is left out of D_t; S1/S2 apply the stream limit before reordering (dev runs).
- **Tests:** `pytest -q` → 26 passed in 88 s. New `test_drift_shift.py`: PSI ≈ 0 on same distribution and > 0.25 under a 1-σ shift; ε keeps empty bins finite; EMA absorbs a permanent shift (D_t rises then falls back < 0.05) while PSI_frozen stays > 0.25; rolling window = mean of last 3; no-predicted-normal batch skipped; reservoir FIFO cap; S1/S2 builders (held-out rows absent from X0, injected only in the second half, stream is a permutation).
- **Blocker found in the first A4 run (S1, seed 5009):** PSI = 1.37 in round 0, before any shift. D_t ≫ 0.25 → drift_hi = 1 → Accept = 0 in every round, so the EMA never absorbs and the model stops adapting (pool frozen at |X0|).
- **Cause (measured on the initial models, 3 seeds, unshifted stream):** step 3 computes PSI on the batch's *predicted* normals, but step 1 bins the reference on *all* X0 normals. 22–32 % of X0 normals are predicted attack, so the two sides are different subsets:
  - all X0 normals vs batch predicted normals: PSI 0.385 / 0.175 / 0.156
  - X0 normals *predicted normal* vs batch predicted normals: PSI 0.013 / 0.013 / 0.012 (= noise floor; two halves of X0 normals give 0.008–0.011)
  - true stream normals vs X0 normals: 0.011–0.012; non-mode normals vs a batch with 30 % domain_u injected: 0.24–0.29 (the S1 signal is detectable).
- **Proposed fix (needs decision):** apply the same predicted-normal filter to the reference (bins and frozen proportions from X0 normals the current model predicts as normal).
- **Second risk (spec design):** Accept ≥ τ_acc = 0.5 needs drift_hi ≤ 0.5, i.e. D_t ≤ 0.175. Any shift that pushes D_t above that blocks all Accepts, so the EMA cannot absorb and D_t cannot fall back. The S1 injection measures 0.24–0.29, so this may still happen after the fix; to be checked in the S1 runs.
- **Decision (user, 2026-12-06): restrict the PSI reference** → `--psi_ref pred_normal` (DEVIATION; default `all_x0n` = spec; on in A4). Baseline PSI on S1 fell from 1.37 to ≈ 0.013 and Accept recovered (62–76 %).
- **Next issue:** the injected S1 mode (domain_u normals) is predicted attack 100 % of the time, so the spec's predicted-normal PSI never sees it (D_t flat ≈ 0.02).
- **Decision (user, 2026-12-06): fix it before Phase 4 is done** → `--drift_scope both` (DEVIATION; default `pred_normal` = spec; on in A4): a second PSI channel on the WHOLE batch vs all X0 embeddings, with an EMA reference that absorbs every batch; D_t = max of the two channels. New test `test_whole_batch_channel_sees_mode_hidden_from_predicted_normals`. `pytest -q` → 27 passed in 94 s (CPU, alone).
- **Dev runs (NSL, seeds 5009–5011, 20k stream; `scripts/run_dev_phase4.sh`)**, test metrics mean ± SD:

  | arm | stream | F1 | FPR | test FPR on held-out service | R2L recall |
  |---|---|---|---|---|---|
  | A0 | static | 89.68 ± 3.01 | 16.54 ± 3.90 | – | – |
  | A3 | static | 90.48 ± 1.10 | 21.65 ± 4.00 | – | – |
  | A4 | static | 90.47 ± 1.02 | 21.83 ± 3.75 | – | – |
  | A0 | S1 benign holdout | 84.50 ± 4.86 | 18.48 ± 7.08 | 0.16 / 1.00 / 1.00 | – |
  | A3 | S1 | 87.87 ± 0.93 | 28.59 ± 5.80 | 1.00 / 1.00 / 1.00 | – |
  | A4 | S1 | 87.81 ± 0.89 | 28.79 ± 5.96 | 1.00 / 1.00 / 1.00 | – |
  | A0 | S2 R2L holdout | 88.74 ± 3.98 | 16.02 ± 3.97 | – | 0.99 / 0.47 / 0.90 |
  | A3 | S2 | 89.42 ± 1.06 | 15.03 ± 1.32 | – | 0.88 / 0.66 / 0.70 |
  | A4 | S2 | 89.26 ± 1.25 | 15.20 ± 1.98 | – | 0.90 / 0.62 / 0.69 |

- **D_t on S1 (A4), rounds 0–9** — injection at round 5:
  - 5009: 0.013 0.015 0.016 0.015 0.013 | **0.033 0.048 0.060** 0.039 0.029; PSI_frozen (whole batch) 0.004 → 0.077–0.088
  - 5010: 0.016 0.014 0.014 0.014 0.014 | **0.031 0.048 0.057** 0.037 0.026; PSI_frozen 0.004 → 0.078–0.092
  - 5011: 0.018 0.016 0.017 0.018 0.019 | **0.029 0.047 0.054** 0.039 0.024; PSI_frozen 0.005 → 0.068–0.091
- **Done-when (dev proxy):**
  - Static: A4 within ±0.5 F1 of A3 → −0.12 / +0.08 / 0.00 pp → **PASS**.
  - S1: D_t rises at injection and falls back (EMA absorption) while PSI_frozen stays high → 3/3 seeds → **PASS** (with `--drift_scope both`).
  - S1: A4 FPR on the injected mode after injection < A3 → 1.00 vs 1.00 every round, every seed → **FAIL**.
- **Why the mode FPR cannot move:** D_t peaks at 0.054–0.060, below the 0.10 start of drift_hi, so routing never changes (Review rises 0.16 → 0.29 only through the existing low-confidence/novelty rules). More fundamentally, the injected rows are predicted attack, so they can only reach training or the anchor reservoir as *attacks*; the gate keeps them out (tag_accept_frac = 0), but nothing in C1–C5 can relabel a new benign mode as normal without labels. S2 R2L (≈ 1 % of rows) does not move PSI at all (D_all ≈ 0.005).
- **Other S1 observation:** the gated arms (A3/A4) have much higher S1 test FPR than A0 (28.6 / 28.8 vs 18.5).
- **Decision (user, 2026-12-06): run the analyst arm** (`--review_budget β`, SPEC §4.4: an analyst labels the top-β fraction of each batch by risk R from the Review queue with stream ground truth; reported as a separate, clearly labelled arm — **it uses labels**).
  - 20k-row dev stream (5 rounds after injection), seeds 5009–5011, β = 0.05 / 0.10: injected-mode FPR stays 1.00 every round on every seed; test mode FPR 1.00 / 1.00 / 0.998. The labelled Review items are ≈ 90 % true normals predicted attack (review_err 0.89–0.96), so the analyst does correct them; 5 rounds were not enough to move the model.
  - Longer stream, seed 5009, 60k rows (15 rounds after injection):

    | arm | mode FPR after injection, by round | test mode FPR | test FPR | test F1 |
    |---|---|---|---|---|
    | A4 (no labels) | 1.00 × 15 | 1.000 | 32.24 | 87.80 |
    | A4 + analyst β = 0.10 (200 labels/round) | 1.00 × 5, then 0.22 0.17 0.15 0.17 0.12 0.16 0.17 0.17 0.16 0.14 | **0.177** | **23.10** | **90.39** |

  - Reading: without labels nothing in C1–C5 can recover a benign mode the model calls attack; with ≈ 1,000 analyst labels (5 rounds × 200) the mode FPR drops from 100 % to ≈ 15 % and stays there, and overall test FPR falls 9 pp. Single seed — confirm on the Kaggle full runs.
- **Decision (user, 2026-12-06):** record Phase 4 as FAILED on the label-free injected-mode FPR criterion (A4 vs A3: 100 % vs 100 %). Static-stream F1 and the D_t rise-and-fall criteria pass (with `--psi_ref pred_normal` and `--drift_scope both`). The `--review_budget` analyst arm is the documented positive result (S1, seed 5009, 60k rows: mode FPR 100 % → 17.7 %), reported separately because it uses labels. Phase 5 starts on the user's request.

## Phase 5 — PASSED on dev runs with deviation: A5 cap = 0.2·|X0| (spec 3·|X0| cannot meet the timing criterion on NSL)  (2026-12-06)
- **Started by user decision** although Phase 4 failed its label-free mode-FPR criterion.
- **What changed:** `ueft/buffer.py` `StratifiedReservoir` (SPEC §4.6): pool = X0 (always kept, true labels) ∪ accepted reservoir capped at N_max = buffer_mult·|X0|; class quotas q_c = ⌊N_max·n_c/N⌋ from the predicted class counts of everything accepted; Algorithm R within each class; over-quota classes trimmed at random; own RNG (seed + 303). Before the cap binds every sample is kept in arrival order, so the pool equals the unbounded one. Flags `--buffer {unbounded,reservoir}`, `--buffer_mult` (default 3.0); preset **A5** = A4 + reservoir. Per-round JSON: `buffer_size`, `buffer_cap`, `buffer_evicted`, `buffer_frac_attack`, `sec`.
- **Tests:** `pytest -q` → 31 passed in 97 s. New `test_buffer.py`: identical to unbounded before the cap; size ≤ cap; predicted class ratio kept within 0.03; kept items spread uniformly over the history; quotas rebalance after a class-mix change; X0 is always in the pool and never evicted.
- **Dev runs (NSL, seeds 5009–5011, 20k stream):**
  - A5 at the spec cap (3·|X0| ≈ 75.6k): the cap never binds on 20k rows → **identical** confusion counts to A4 on all 3 seeds.
  - A5 with `--buffer_mult 0.2` (cap 5,039; binds from round 3; pool fixed at 30,231):

    | seed | A4 F1 / FPR | A5 (mult 0.2) F1 / FPR | ΔF1 | ΔFPR | A5 sec, first → last round | A4 sec, first → last |
    |---|---|---|---|---|---|---|
    | 5009 | 90.98 / 20.38 | 90.82 / 21.07 | −0.16 | +0.69 pp | 3.3 → 3.7 (1.12×) | 5.3 → 5.9 (1.11×) |
    | 5010 | 89.30 / 26.08 | 89.17 / 26.76 | −0.13 | +0.68 pp | 3.8 → 4.2 (1.11×) | 4.7 → 6.5 (1.38×) |
    | 5011 | 91.13 / 19.02 | 91.23 / 18.64 | +0.10 | −0.38 pp | 3.7 → 4.4 (1.19×) | 3.4 → 5.0 (1.47×) |

    Buffer predicted-attack share at the end: 0.51–0.55.
- **Done-when (dev proxy, binding cap):** A5 within ±0.5 F1 and ±1 pp FPR of A4 → max |ΔF1| 0.16, max |ΔFPR| 0.69 pp → **PASS**. Last-round time ≤ 1.2× first → 1.12 / 1.11 / 1.19 → **PASS** (wall-clock on a shared CPU, noisy).
- **Spec issue — timing criterion vs N_max = 3·|X0|:** on the full NSL stream about 1,500 samples are accepted per round, so the reservoir reaches 3·|X0| ≈ 75.6k only around round 50 of 51. The last-round pool (≈ 4·|X0| ≈ 100k) is then ≈ 4× the first-round pool (≈ 26.7k), and per-round cost scales with the pool, so "last ≤ 1.2× first" cannot hold at the spec cap; A5 ≈ A4 for almost the whole stream. The grid values {2, 3, 4} (§7.3) have the same problem. Flat cost needs N_max ≲ 0.3·|X0| on NSL. Not changed — needs a decision.
- **Decision (user, 2026-12-06): A5 uses `buffer_mult = 0.2`** (DEVIATION; the flag default stays 3.0 = spec). Dev result files relabelled: the 0.2 runs are now the untagged A5 files, the spec-cap runs carry tag `m3` (each JSON's `config.buffer_mult` records what ran). §7.3 grid values for buffer_mult {2, 3, 4} do not bind on NSL either; if the grid is run, its buffer_mult axis needs values ≤ 0.3.

## Phase 6 — DONE (stretch): IG completeness and R² pass; the XAI gate does not help → XAI kept as analyst-queue explanations only  (2026-12-06)
- **Started by user decision.** Dependency: `lightgbm` 4.7.0 installed (user choice: lightgbm only, **no `shap` package**).
- **What changed:** `ueft/xai.py` (SPEC §4.7):
  - F(x) = z(x), differentiable through the backbone in float64; straight-through max over prototypes.
  - IG: baseline = mean of the X0-normal inputs, 32 steps, trapezoid rule, completeness check per sample.
  - Surrogate: LightGBM regressor for z on ≤ 20k pool rows, R² on a 10 % hold-out; if R² < 0.8, A_XAI = NaN, so agree_lo = 0.
  - TreeSHAP: LightGBM's exact `pred_contrib`.
  - A_XAI as in §4.7.
  - Explained set: the Review tier plus a random 5 % of each batch (RNG seed + 404).
- **Wiring:**
  - Flag `--xai {off,explain,gate}`; `xai` requires triage.
  - `explain` logs only and leaves routing unchanged.
  - `gate` re-runs triage with agree_lo; samples with no A_XAI get agree_lo = 0. Preset **A6** = A5 + `xai gate`.
  - Per-round JSON fields: `xai_n`, `xai_n_review`, `xai_r2`, `xai_ig_complete`, `xai_A_mean`, `xai_A_wrong`, `xai_A_right`, `xai_sec`, `xai_rerouted`.
- **Implementation choices (spec silent), recorded as deviations:**
  - (a) TreeSHAP comes from LightGBM `pred_contrib`, not the `shap` package. Both compute exact TreeSHAP.
  - (b) Each |attribution| vector is L1-normalised before computing A_XAI, so A_XAI compares the importance pattern. IG and SHAP use different baselines, so their raw magnitudes are not comparable.
  - (c) The completeness tolerance is max(5 % · |F(x) − F(x′)|, 1e-3).
  - (d) A6 builds on A5, so it carries A5's deviations (classwise T, `psi_ref pred_normal`, `drift_scope both`, buffer_mult 0.2).
- **Tests:** `pytest -q` → 36 passed in 44 s. New `test_xai.py`:
  - z_torch matches the head's z.
  - IG converges to completeness (K = 1 toy; the toy's very sharp decoder mixture needs 128 steps; real runs pass at 32).
  - A_XAI is bounded, scale-free and sign-free.
  - R² < 0.8 gives NaN.
  - The surrogate fits, TreeSHAP is additive and finds the informative features.
- **Dev runs (NSL, seeds 5009–5011, 20k stream), A6 vs A5:**

  | seed | A5 F1 / FPR | A6 F1 / FPR | IG complete (weighted; worst round) | surrogate R² (min) | A_XAI wrong / right pseudo-labels | rerouted per round | XAI s per round |
  |---|---|---|---|---|---|---|---|
  | 5009 | 90.82 / 21.07 | 90.83 / 21.05 | 0.993; 0.982 | 0.996 | 0.180 / 0.272 | 72 | 2.0 |
  | 5010 | 89.17 / 26.76 | 89.18 / 26.75 | 0.991; 0.978 | 0.997 | 0.134 / 0.223 | 75 | 2.3 |
  | 5011 | 91.23 / 18.64 | 91.33 / 18.30 | 0.973; 0.954 | 0.991 | 0.149 / 0.238 | 80 | 1.5 |
  | mean ± SD | 90.41 ± 1.09 / 22.16 ± 4.17 | 90.45 ± 1.12 / 22.03 ± 4.31 | | | | | |

  - The accept rate drops by about 3.5 pp (0.755 → 0.718 mean). Accept precision is unchanged (min ≥ 0.986).
- **Done-when (dev proxy):**
  - IG completeness on ≥ 95 % of explained samples: 97.3–99.3 % per seed, and ≥ 95.4 % in every round → **PASS**.
  - Surrogate R² is logged: 0.991–0.998, so no NaN rounds.
  - A6 vs A5 is reported: ΔF1 +0.04, ΔFPR −0.13 pp, both well within seed SD → **no meaningful gain**.
- **Reading:** A_XAI is informative. It is consistently lower on wrong pseudo-labels than on right ones (≈ 0.15 vs 0.24). But the samples it reroutes, about 75 per round and taken out of Accept, are a small share of each batch, and Accept was already about 99 % precise. So there is almost nothing left for this signal to clean.
- **Fallback applied (SPEC §6 Phase 6):** XAI is kept as **analyst-queue explanations only** (`--xai explain` on the core/full arms). A6 (`xai gate`) stays as the reported ablation arm.
- **Open issues for Phase 7 / Kaggle:** XAI adds about 2 s per round on CPU; it is not run on UNSW yet; confirm A6 ≈ A5 on the full 5-seed runs.

## Phase 7 — pipeline READY; final runs pending on Kaggle  (2026-12-06)
- **Scope locally (user decision: full runs on Kaggle):** build and test the final-run and aggregation pipeline on the dev results. The numbers in `results/tables/main.md` and the Done-when verdicts come only from the Kaggle full runs.
- **`scripts/run_arms.sh`** — stages (`STAGES=`):
  - `repro`: A0 NSL; A0 UNSW at e800 and e300.
  - `arms`: A0 A1 A3 A4 A5 A6 × {nsl, unsw} × 5009–5013.
  - `shift`: S1 for NSL and UNSW, S2 for NSL; arms A0 A3 A4 A5.
  - `analyst`: A4 + rb0.10 on S1; uses labels.
  - `sweep`: A0 flip sweep.
  - `aggregate`.
  - Env: `SEEDS`, `CUDA`, `UNSW_EPOCHS` (default 800), `ARMS`, `SHIFT_ARMS`. A2 is left out by default because its flags equal A3's after the K = 1 fallback.
  - New `run.py --skip_existing` makes the script resumable after a Kaggle timeout.
- **`scripts/aggregate.py`** writes `--out`, a markdown file with seven sections:
  1. Test metrics, mean ± SD (acc, prec, rec, F1, FPR, TNR, FPR@95TPR, AUROC, ECE, seconds).
  2. Per-family recall for NSL.
  3. Stream table: PL precision in round 1 and the last round, with slope; Accept precision mean, min and slope; accept rate; last/first seconds.
  4. Paired comparisons (A1/A2/A3/A5 vs A0, A4 vs A3, A5 vs A4, A6 vs A5): Δ ± SD, Cohen's d_z, Wilcoxon p.
  5. §9 success-criteria check, PASS/FAIL per row.
  6. Shift streams: stream measure after injection plus the test measure.
  7. Other tagged runs: repro epochs, flip sweep, deviations.
  - `--plots DIR` writes the §8 plots 1–6 (single y-axis panels; palette from the dataviz reference).
  - `--smoke`/`--filter` select subsets.
- **Logging addition (no effect on predictions):** `final.reliability` holds the 15 test-set bins behind the ECE, used by plot 4.
  - Re-ran the A0 and A3 dev runs to add these bins. The confusion counts are identical to the earlier runs on all 6 runs (determinism check).
- **Other files:**
  - `README.md` gains a UEFT-IDS section with one command per arm (§12).
  - `results/REPRO.md` is rewritten: stages, the G9 procedure, frozen hyperparameters, deviations, and hardware fields for Kaggle.
  - `requirements.txt` adds lightgbm, matplotlib and pytest.
- **Tests:** `pytest -q` → 36 passed in 62 s.
- **Dev aggregate** is in `results/tables/dev.md` and `results/plots/dev/` (NSL, 3 seeds, 20k stream). §9 check on dev:

  | criterion | result |
  |---|---|
  | NSL test FPR ≤ 15 % (A3, A5) | FAIL: 21.65 / 22.16 |
  | F1 ≥ paper − 0.5 | PASS: 90.48 / 90.41 |
  | F1 drop vs A0 ≤ 1.0 | PASS |
  | Accept-precision trend non-decreasing | PASS: ≈ 99.3 %, slope +0.02 pp/round |
  | ECE < A0 | PASS: 8.8 vs 61.4 |
  | A5 cost flat | PASS: 1.13 |

  The S1 mode FPR is 100 % for every label-free arm.
- **Open items for the Kaggle run:**
  - Fill in REPRO.md: A0 reproduction, the G9 epoch choice, hardware and runtime.
  - Re-run UNSW if 300 epochs wins.
  - The §7.3 grid was not run (accept rate was always ≥ 40 %), so SPEC defaults are frozen. `scripts/grid.py` does not exist.
  - Seen vs unseen recall stays a TODO(spec): no attack-name column.
  - UNSW has never been run locally for A1–A6, so the first UNSW numbers will come from Kaggle.

## Close-out before the Kaggle run  (2026-12-06)
Loose ends from Phases 0–7 fixed; everything below is ready for the full runs.
- **§7.3 grid: `scripts/grid.py` (new).**
  - Runs A5 × 27 configs + A0 on NSL, tuning seeds 101/102.
  - Grid axes: tau_acc {0.4, 0.5, 0.6} × conf_hi_a {0.5, 0.6, 0.7} × buffer_mult {0.1, 0.2, 0.3}.
  - Selection: lowest pooled **stream** FPR among configs with stream F1 ≥ A0's stream F1, using stream ground truth only. If no config qualifies, the defaults are kept.
  - Writes `results/grid/winner.json` and `results/tables/grid.md` (the table only for the full grid).
  - `run_arms.sh` has a new first stage `grid` and applies the winner's flags to every later run.
  - After Kaggle: freeze the winner in the `ueft/config.py` presets (§7.3).
  - **DEVIATION:** buffer_mult uses {0.1, 0.2, 0.3} instead of the spec's {2, 3, 4}, which never bind on NSL (Phase 5).
  - Smoke-tested locally (4k stream rows, 2 rounds): all 56 runs completed and selection worked. With only 2 rounds the configs barely differ, so the defaults were kept.
  - Expectation: dev PL precision of A3/A5 (73–76 %) is below A0's (≈ 80 %), so the full grid may also keep the defaults. That is a valid, reportable outcome.
- **Deviation evidence:** new `run_arms.sh` stage `deviations` runs the spec setting next to each choice:
  - A1 `--prototypes auto` (NSL and UNSW; closes the Phase 1 "confirm on Kaggle" item);
  - A3 `--calib single`;
  - A3 `--fix_pi 0.5`;
  - A5 `--buffer_mult 3`.
  - These appear in table §7 of `main.md`.
- **Zero-day recall (§9):** a true seen/unseen split is impossible because the files have labels5 only. `aggregate.py` §5 now reports a **proxy**: R2L test recall on the S2 family-holdout stream, ≥ 90 % and paired drop vs A0 ≤ 2 pp. The TODO comments are replaced by this note.
  - Dev result: A3 74.85 %, −4.03 pp vs A0 → FAIL (3 seeds, 10 rounds).
- **Stale local file:** `results/A0_nsl_5009.json` (local CPU full run) and `results/logs/` moved to `results/local_cpu/`. They are no longer picked up by `--skip_existing` or by the aggregator, so they won't mix with the Kaggle GPU runs.
- **GPU readiness (checked by reading, not run — no CUDA here):** stream labels and predictions stay on CPU, and model inputs are moved to the device. Every numpy conversion either goes through `.cpu()` or uses a CPU tensor (predictions, stream labels). The XAI path moves pool tensors to CPU before LightGBM.
- **Tests:** `pytest -q` → 36 passed in 46 s. The dev aggregate was regenerated.
- **Left for the Kaggle run (needs the full data or a GPU, not code):**
  - Phase 0 reproduction numbers and the UNSW epochs choice (G9).
  - The grid winner.
  - All Done-when verdicts.
  - Hardware and runtime in REPRO.md.
- **Recorded decisions that stay as they are:** Phase 1's operating-point question (π / threshold beyond the spec) was answered by the π = 0.5 test in Phase 3 (not adopted). The Phase 3 and 4 FAILs are recorded negative results.

## Kaggle notebook  (2026-12-06)
- **`kaggle/UEFT-IDS_kaggle.ipynb`**, generated by `scripts/make_kaggle_notebook.py`. Its cells, in order:
  1. Settings.
  2. Get the code: an uploaded dataset, otherwise git clone.
  3. Environment and per-GPU check, with CPU fallback (P100 is unsupported by recent PyTorch).
  4. Resume from an earlier session's output.
  5. pytest.
  6. Run.
  7. Tables and plots.
  8. Headline: original vs modified.
  9. Full tables.
  10. Plots.
  11. Status and zip.
- **`scripts/kaggle_runner.py`**: one job per (arm, dataset, seed), run in phases.
  - 3 parallel workers, round-robin over usable GPUs, 1 BLAS thread each. The two unmodified-script runs get their own slots.
  - Jobs that would build the same initial checkpoint never run together.
  - Time budget: no job starts if it would end after 10.6 h; running jobs are killed at 11.3 h. Run-time estimates are learned per dataset, separately for full-stream and reduced runs.
  - A failed job is retried once. State is kept in `runner_state.json`, and finished result files are skipped, so a later session resumes.
  - The UNSW epochs choice (G9) is made automatically after the A0 runs. The untagged A0 UNSW files are copies of the chosen runs.
  - The grid winner is applied to all later runs. The grid uses 20k-row streams by default.
- **`scripts/report.py`** writes `results/tables/headline.md`, `headline.csv` and `per_seed.csv`:
  - a summary;
  - for each dataset: paper vs unmodified original code vs A0 vs A3 vs A5, with paired Δ A5 − A0 and Wilcoxon p;
  - a per-seed check that the original code and A0 give identical confusion counts;
  - the G9 choice and the grid winner.
- **`scripts/make_kaggle_bundle.py`** writes `kaggle/ueft_ids_code.zip` (17 MB: code + data) for upload as a Kaggle Dataset.
- **Tests:** new `tests/test_runner.py` covers the original-log parser, the phase job lists (grid ignores the winner flags; explicit flags beat the grid's), one job per new checkpoint, and budget deferral. `pytest -q` → 39 passed in 49 s.
- **Local end-to-end check:** the notebook was executed with nbclient in test mode (1 seed, 5,568-row streams, UNSW initial epochs 2/1, 2,000-row grid, no original-script runs).
  - All 8 phases ran: 93 jobs in 15 min on CPU. One transient Windows import error led to adding the retry.
  - Tables, the 6 plots, the headline and the zip were all produced.
  - A second execution skipped the 92 finished runs and ran only the missing one (resume works).
  - Not tested here: GPUs, and the unmodified-script runs on full data (their log parser is unit-tested).

## Kaggle fix: checkpoint RNG restore on GPU (2026-12-06)
- **First Kaggle run:** the baseline phase finished. A0 5 seeds NSL + UNSW at both epoch options, and the unmodified script on NSL. G9 chose **800** epochs for UNSW (acc 89.51 / F1 90.07, vs 88.44 / 89.61 at 300).
- **Bug:** every run that *loads* a cached initial-model checkpoint crashed with `TypeError: RNG state must be a torch.ByteTensor`. That covers the grid, A1/A3–A6, and every second run sharing a checkpoint. `torch.load(map_location="cuda")` moves the saved CPU RNG state onto the GPU. This never happened on CPU, which is why local tests missed it.
- **Fix:** `ueft/loop.py::_set_rng_state` moves the states back to the CPU, and restores CUDA states per visible device. The fix is RNG plumbing only; it does not change results.
- **Tests:** new `tests/test_rng_restore.py` (CPU round trip; non-CPU state gets moved; GPU round trip runs only where CUDA exists). `pytest -q` → 41 passed, 1 skipped.
- **Side effect of the failed run:** the grid selected "defaults, 0 configs". This is recomputed when the grid phase reruns.

## Kaggle run 1 finished (2026-12-07)
- Interactive session after the fix: 207 runs done, 20 already there, 0 failed, **16 deferred** (the time budget ran out). The deferred runs still need one more session.
- **Notebook fix:** `ueft_results.zip` now holds `results/` + `ckpt/`. The resume cell also accepts that zip's layout (`results/runner_state.json`), so a downloaded results zip, uploaded as a Kaggle Dataset, works as resume input. Before, the zip had no checkpoints and the resume cell would not find its files.

## Kaggle plan trimmed to ~4 h (2026-12-07)
- **Why:** the first full plan needed ~10.5 h plus a second session. The interactive session holding its 7 h of results was reset before download, so those results are lost.
- **New default plan:** about 140 runs, ~4 h on T4 x2.
  - **No `baseline` phase.** G9 is fixed at 800 epochs from the Kaggle log (`results/unsw_epochs.json`). The unmodified-script runs are dropped; A0 is bit-exact with that script on CPU.
  - **Core:** A0/A3/A5 × NSL + UNSW × 5 seeds. UNSW A0 is queued first, because it trains the 800-epoch initial models.
  - **3 seeds:** ablation (A1/A4/A6 on NSL, A1/A4 on UNSW), shift (S1 + S2 on NSL, arms A0/A3/A4), analyst (NSL) and flip sweep {0, 0.1, 0.3}. Flip 0.2 is the core A0 run.
  - **2 seeds:** deviations.
- **Scheduler:**
  - Only the grid is a barrier. All later phases form one priority queue, so workers no longer idle at phase tails.
  - 4 workers instead of 3.
  - The plan is sized to finish by itself in ~3.2–3.5 h. The estimate is calibrated on the 2026-12-06 log: 761 worker-min with 4 workers. The 11/11.5 h budget is only a safety net for Kaggle's 12 h limit.
- **Report:** the "original code" column is shown only when that run exists.
- **Tests:** `test_default_plan_size` pins the job counts.

## Crash-safe Kaggle runs (2026-12-07)
- **Snapshots:** after every finished run (at most once a minute) and at the end, the runner atomically rewrites `/kaggle/working/ueft_resume.zip`. It holds `results/`, `ckpt/` and `runner_state.json`.
- **Off-machine backup:** if the Kaggle API secrets are set, the same zip is uploaded as a new version of a **private** dataset `<user>/ueft-results`. This happens every 20 min and at the end, in a non-blocking subprocess, and the run waits for the last upload. This is the only protection against a full session reset (what lost the 7 h run).
- **Detached runner:** the runner runs as its own process (`--settings runner_settings.json`, `runner.pid`), so kernel restarts and browser disconnects do not stop it. Cell 6 starts it or re-attaches, and tails `runner.log`. Stopping the cell does not stop the runs.
- **Session clock:** the time budget is kept in `/kaggle/working/.nb_t0`, so re-running the settings cell does not reset it.
- **Resume:** the resume cell also extracts snapshot zips found in the inputs, or left in `/kaggle/working`.
- **Tests:** new tests cover the snapshot contents, the upload throttle, and the settings-file round trip.

### 2026-12-07 — Kaggle run 2 finished (3.77 h, 139 done, 0 failed); report crash fixed
- `scripts/aggregate.py` `load()` crashed with `KeyError: 'config'` on `results/unsw_epochs.json` (not a run file). It now skips JSON without `config`/`final`. On Kaggle the same patch was applied in the notebook cell.
- Grid: no config reached A0's stream F1 → SPEC defaults kept (tau_acc 0.5, conf_hi_a 0.6, buffer_mult 0.2).

### 2026-12-07 — Kaggle run 2 results: UNSW collapse diagnosed (decision head C1)
- Results extracted to `kaggle_results/` (from `ueft_results.zip`). Headline: NSL A0 88.91 / F1 90.78 / FPR 20.34 (matches paper); A3 F1 87.87 ± 4.70, FPR 17.19 ± 5.62; A5 F1 89.53, FPR 22.61. UNSW A3/A5 collapse: recall 100 %, test FPR ≈ 51 %, F1 ≈ 82.5. AUROC ≥ A0 on both datasets; ECE much lower; Accept-tier precision 99.6 % (NSL) / 91.7 % (UNSW).
- **Cause: the free-π EM head (C1), not the gate.** A1 UNSW (head only, no gate) collapses too: test FPR 55–64 %, stream pseudo-label FPR already 22 % at round 0 (A0: 0.1 %). UNSW normal scores are bimodal (≈ 25 % of normals sit at cos ≈ 0.78–0.84, overlapping attacks). Free-π EM converges to a narrow normal component (σ_n ≈ 0.0007, normal region cos ≥ 0.995) and labels the other normals as attacks. Legacy Nelder–Mead (0.5/0.5) finds σ ≈ 0.096 for both.
- Offline round-0 check (initial Kaggle checkpoint, pool = X0, stream ground truth only, no test data), stream F1 / FPR:
  - UNSW 5009: A1 head 94.6 / 24.1 · π = 0.5 84.7 / 0.2 · tied σ 89.6 / 1.0 · legacy 84.8 / 0.3
  - NSL 5009: A1 head 84.1 / 31.2 · π = 0.5 84.9 / 29.3 · tied σ 87.6 / 0.5 (recall 78) · legacy 84.9 / 29.2
- Phase 1 gate also fails on full runs (A1 NSL FPR 20.6–32.9 vs A0 18.2–25.6). Fix pending a user decision.

### 2026-12-07 — Run 3 set up: decision-head fix (user decision: compare fixed π = 0.5 and shared σ)
- **New flag `--head_var {free,tied}`** (DEVIATION, default `free` = SPEC): one σ shared by both mixture components (`ueft/head.py em_two_gauss(tied=True)`, pooled M-step). Test `test_em_tied_sigma`: recovers equal-variance data, log-odds monotone in the score, lower FPR than free σ on UNSW-like bimodal normals.
- **Runner phase `headfix`** (not in the default plan): per variant (`pi05` = `--fix_pi 0.5`, `tied` = `--head_var tied`) A3 + A5 × 5 seeds and A1 × 3 seeds, both datasets (UNSW first) = 52 jobs (2 already exist: A3 NSL pi05 5009/5010). Jobs whose initial checkpoint is already on disk no longer wait for each other.
- **Selection `scripts/headfix.py`** (stream ground truth only; written before any run-3 result): arm A3, pooled stream pseudo-label counts; eligible = stream F1 ≥ A0 − 0.5 pp AND stream FPR ≤ A0 on both datasets → lowest mean stream FPR; else best worst-case balanced-accuracy margin. F1 alone is unsafe: the collapsed head has a higher UNSW stream F1 than A0 (94.5 vs 89.5, attacks are the majority). Writes `results/tables/headfix.md` + `results/headfix_choice.json`; `scripts/report.py` then reports A1/A3/A5 with the chosen head.
- **Notebook:** `PHASES = ["headfix"]`; cell 4 stops if run 2's UNSW checkpoints / A0 results are not attached as input. Estimated 1.5–2 h.
- **Caution seen in local smoke runs (NSL, 6,000-row stream, seed 5009):** shared σ is very conservative on the TEST set — A3 tied acc 69.3 / F1 63.0 / FPR 0.04; A1 tied acc 65.5 / F1 56.5 (A3 free 88.9 / 90.8 / 20.9; A3 pi05 89.0 / 90.9 / 20.7). The selection rule was NOT changed after seeing this (that would be test-set tuning); open decision for the user.
- `pytest -q`: 46 passed, 1 skipped.
- **User decision (2026-12-07): keep both fixes** in run 3 under the stream-only selection rule as written. Whatever it picks is reported; every variant's test numbers are listed in `results/tables/headfix.md`.

### 2026-12-07 — Run 3 redesigned: probe decision head (supersedes the pi05/tied comparison)
- **Analysis of run 2 (stream ground truth + X0 only):** the cosine scores of normal traffic are a narrow spike near 1 with a long tail; attack scores spread widely and drift away over rounds (NSL A3 seed 5009: μ_a 0.86 → 0.12, σ_n ≈ 0.002–0.006). Every 1-D two-Gaussian fit puts the boundary just under the spike (AOC-IDS legacy: NSL stream FPR ≈ 25 % at recall 98.5; free-π EM: UNSW test FPR ≈ 50 %) or near the midpoint (shared σ: recall collapse). The gate works (Accept 73–84 % of the stream, Accept precision 99.3–100 %). Round-0 score study (cached Kaggle models): stream AUROC 98–99 for every score; a logistic probe on the embeddings fit on X0 at its own threshold gives NSL stream FPR 2.8–3.2 / recall 95 / F1 95.6 (A0: 24.5 / 98.5 / 87.0). NSL has a recall cliff: the last 2–5 % of attacks sit inside the normal region, catching them costs 15–45 pp FPR (that is where AOC-IDS operates).
- **New decision `--decision probe --target_recall r`** (DEVIATION from §4.1, user decision "improve results, core changes allowed"): per-branch logistic probe on the L2-normalised embeddings, refit every round on X0 (true labels) under the current model (warm-started), threshold shifted so that the X0 attack recall = r. Evidence, calibration, triage and XAI unchanged (same logit_en/de, z). `run.py --stream_only` skips the test evaluation (tuning runs).
- **Pre-registered selection of r (written before any tuning result):** grid r ∈ {0.95, 0.97, 0.98} (detection-first range: catch ≥ 95 % of known attacks), arm A3, tuning seeds 101/102, NSL, full streams, stream ground truth only, `--stream_only` (no test evaluation). SPEC §7.3 metric: lowest pooled stream FPR among the r whose stream F1 ≥ A0's stream F1 (same seeds); ties → larger r. The winner is reused on UNSW unchanged (§7.3 transfer); UNSW tuning seeds 101/102 (local CPU checkpoints) are run only as a sanity check that the winner is not worse than A0 on the UNSW stream.
- **Tuning result (tuning/summary.md; NSL seeds 101/102, full streams, --stream_only, no test evaluation):**
  | config | stream F1 | stream FPR | stream recall | last 5 rounds F1 / FPR | Accept frac / prec |
  |---|---|---|---|---|---|
  | A0 | 86.30 | 25.72 | 98.34 | 83.36 / 31.97 | – |
  | A3 probe r 0.95 | 96.93 | 0.86 | 94.97 | 97.37 / 0.17 | 94.6 / 99.65 |
  | A3 probe r 0.97 | 96.57 | 3.34 | 96.96 | 98.03 / 0.75 | 92.9 / 99.41 |
  | A3 probe r 0.98 | 95.04 | 7.08 | 97.92 | 98.00 / 1.60 | 90.6 / 99.38 |
  Pre-registered rule → **r = 0.95**, frozen in `ueft/config.py` (`PROBE`, used by A1–A6). The probe's FPR falls over the rounds (r 0.97, seed 101: X0 FPR at the threshold 13.9 % → 0.9 %, stream FPR 14 % → ~1 %) while A0's rises (24 % → 31 %): training on gated labels sharpens the separation, the AOC-IDS pseudo-label decay does not happen.
- UNSW sanity check: the local 800-epoch CPU models for tuning seeds 101/102 were stopped before finishing, so the UNSW check is the round-0 study on the run-2 Kaggle model (seed 5009, stream only): probe at X0 recall 0.95 → stream FPR 7.3 / recall 94.2 / F1 95.3 (A0 over its whole run 2 stream: 1.5 / 81.5 / 89.5). Expect UNSW: much higher recall and F1, FPR somewhat above A0's.
- Known risk, stated before run 3: KDDTest+ contains attack types absent from training (stream recall does not see them), so NSL test recall will be below the stream's 95 %; the stricter operating point may cost NSL test F1 even though FPR drops sharply.
- **Kaggle run 3 plan:** phases core, ablation (now 5 seeds), shift, analyst, deviations (m3, t1); A0, the flip sweep and all initial models are imported from run 2 (`kaggle_runner.import_results`; the rest of run 2 under `results/previous/run2/`); no grid on Kaggle. 64 new runs ≈ 470 worker-min / 4 ≈ 2.0 h + setup/report ≈ 2.25 h. `report.py` adds a "run 2 (SPEC head) → run 3 (probe)" table. Removed: the superseded `headfix` phase/script.
- `pytest -q`: 48 passed, 1 skipped.

### 2026-12-07 — UNSW-only (user decision: drop NSL-KDD from consideration)
- **Target dataset: UNSW-NB15 only.** NSL work stays in the repo/history but is not run or reported in run 3.
- UNSW A0 (run 2, stream pseudo-labels, per seed 5009–5013): FPR 0.37 / 1.54 / 3.76 / 0.84 / 1.10, recall 73.9 / 83.9 / 87.7 / 80.3 / 81.7; its test FPR / recall are a few points higher on every seed. So beating A0 on test FPR **and** F1 needs a stream FPR no higher than A0's at a much higher recall.
- **New option `--target_fpr f`** (probe only): threshold so that the false-positive rate on the X0 normals = f (an FPR budget, controls the thesis's main metric directly); alternative to `--target_recall`.
- **Pre-registered UNSW selection (written before any UNSW tuning result):** arm A5 (the full method, the headline arm), seeds 5009/5010 with the run-2 Kaggle initial models, full streams, `--stream_only` (stream ground truth only, the test set is never evaluated; the UNSW tuning-seed models could not be trained locally in time, so the reporting seeds' STREAMS are used: their labels are training-file labels, disjoint from the test set). Candidates: target_recall ∈ {0.90, 0.95}, target_fpr ∈ {0.005, 0.01, 0.02}. Rule: among candidates whose pooled stream FPR ≤ A0's pooled stream FPR (same seeds), the highest pooled stream F1; if none, SPEC §7.3 (lowest stream FPR among those with stream F1 ≥ A0's).

### 2026-12-07 — C5 drift lock-up fix + UNSW operating point (run 3, final before Kaggle)
- **Bug found by the first UNSW A5 tuning pass:** the EMA reference of the predicted-normal PSI absorbed only *accepted* normals (SPEC §4.5 step 4). With the probe head, Accept leaves the novel / low-confidence tail to Quarantine, so the EMA reference became a biased sample: PSI_frozen 0.03–0.05 every round (no drift; the stream is a random split) but PSI_ema 0.03 → 0.19 in 5 rounds, drift_hi switched on, Accept fell 86 % → 0 % from round 6 to the end, and with nothing accepted the reference never updated again (lock-up). Those 4 runs are kept in `tuning/invalid_drift_lockup/` and not used.
- **DEVIATION `--psi_absorb pred_normal`** (default `accepted` = SPEC; used by A4–A6): the EMA reference absorbs all of the batch's predicted normals, the same population it is compared with. D_t still only routes to Review; the anchor reservoir (which moves the prototypes) still takes only gated, confident, non-novel accepted normals. Test: `tests/test_drift_shift.py::test_absorbing_a_biased_subset_locks_up_but_pred_normal_absorb_does_not`. After the fix, Accept is 78–85 % in every round and D_t peaks at round 0 (≤ 0.155, contamination of predicted normals by missed attacks) and decays to ~0.01.
- **UNSW tuning (pre-registered rule above; A5, seeds 5009/5010, full streams, `--stream_only`, test set never evaluated)**, pooled stream metrics (`tuning/summary.md`):

| config | stream F1 | stream FPR | stream recall | per-seed F1 / FPR | Accept | Accept precision |
|---|---|---|---|---|---|---|
| A0 | 88.01 | 0.96 | 78.94 | 84.92 / 0.37, 90.92 / 1.54 | — | — |
| A5 target_fpr 0.005 | **89.66** | **0.89** | 81.59 | 89.51 / 0.86, 89.81 / 0.91 | 78.5 % | 99.69 % |
| A5 target_fpr 0.01 | 91.40 | 1.55 | 84.77 | 91.25 / 1.52, 91.54 / 1.58 | 81.1 % | 99.51 % |
| A5 target_fpr 0.02 | 93.07 | 2.84 | 88.20 | 92.92 / 2.78, 93.22 / 2.91 | 82.9 % | 99.28 % |
| A5 target_recall 0.90 | 93.62 | 3.45 | 89.44 | 93.51 / 3.44, 93.73 / 3.47 | 83.5 % | 99.20 % |
| A5 target_recall 0.95 | 95.33 | 7.58 | 94.32 | 95.26 / 7.37, 95.40 / 7.79 | 85.2 % | 98.87 % |

  Rule → **target_fpr = 0.005** (the only candidate with pooled stream FPR ≤ A0's), frozen in `ueft/config.py` `PROBE` for A1–A6. On the stream it beats A0 on all three metrics at once (F1 +1.65, FPR −0.07 pp, recall +2.65) and is much more stable across seeds. Caveat, stated before the Kaggle run: UNSW's test FPR is several points above its stream FPR for A0 on every seed (per-split scaling, SPEC G7), so the test gap may differ from the stream gap; the higher-recall points trade FPR for F1 and were not selected, because the thesis's main claim is FPR at equal or better F1.
- Smoke (A5, seed 5009, `--stream_limit 8000`, run-2 initial model): runs end to end; final `{tp 38973, fp 1975, tn 35025, fn 6359, f1 0.903, fpr 0.053, auroc 0.970, ece 0.007}` (reduced stream, not a result, not used for any choice). UNSW S1 smoke (2-epoch model) also runs end to end.
- Local note: 4 parallel UNSW runs ran out of RAM on this laptop (2 runs re-run at 2-way); not an issue on Kaggle (one run per GPU).
- `pytest -q`: 49 passed, 1 skipped.

### 2026-12-07 — Run 3 results (Kaggle) and run-4 plan
- **Run 3 (UNSW, 5 seeds, test set once per run):** A5 vs A0: acc 89.93 ± 0.42 vs 89.51 ± 1.02, F1 90.48 ± 0.45 vs 90.07 ± 1.37, FPR 6.47 ± 0.49 vs 7.14 ± 3.46, AUROC 97.00 vs 96.62, ECE 1.21 vs 34.30, 4.3 vs 53.8 min per run. Every mean moves in the better direction. The paired Wilcoxon p-values are 0.06–1.0, and with n = 5 the smallest possible two-sided p is 0.0625. Spread over seeds (paired Pitman–Morgan variance test, same initial model per seed): FPR SD 3.46 → 0.49 (p = 0.009), recall SD 4.52 → 0.99 (p = 0.028), F1 SD 1.37 → 0.45 (p = 0.084). Runner time 1.63 h.
- **SPEC §9:** A5 acc/F1 exceed the paper's fully-labelled offline ceiling (89.67 / 90.12) by 0.26 / 0.36 pp → leakage audit written: `results/AUDIT.md` (no path from test labels into any selection; caveat on adaptive iteration recorded there).
- **Where the remaining error is (stream labels / X0 only, no test set):** offline screen of decision heads on the run-2 initial UNSW models (seeds 5009/5010, threshold = X0-normal FPR 0.5 %): per-branch LR (current) stream AUROC 98.81; LR C 10/100, concatenated branches, MLP: 98.80–98.84; gradient-boosted trees on the embeddings 98.83–98.87. The head is saturated. Trees on the raw features reach 99.17, but adopting them would make the AOC-IDS backbone pointless and change the thesis, so they were not adopted. The stream (FPR 0.89 %, recall 81 %) and the test file (FPR 6.5 %, recall 87 %) differ by a global shift: on test, normals and attacks both score more attack-like. G7 (separate MinMax scaling of the test file) is a candidate cause; the side note below measures it.
- **Run 4 = no method change, more evidence** (user request: further improvements, ≤ 3 h, keep the conveniences):
  1. Seeds 5014–5016 added to core and ablation (n = 8; the smallest two-sided Wilcoxon p becomes 0.0078).
  2. SPEC §2 G7 side note (phase `g7`): A0/A5 with `--scaler train_fit`, 8 seeds. Each run also scores the same final model on the per-split test file (`final.per_split_test`). Enabled by a correctness fix: `ckpt_path` no longer adds a scaler suffix, because the training file is scaled identically under both scalers (`tests/test_runner.py::test_train_fit_scaler_keeps_training_data`). Smoke run (A5, seed 5009, 6,000 stream rows): runs end to end and reuses the checkpoint. These smoke numbers are not a result and were not used for any choice.
  3. Report: paired variance test (stability section), the G7 side-note table, and the §9 ceiling check.
  - Same `RUN_ID`, so run 3 is restored whole and only 34 new runs execute; estimate ≈ 1.5 h (REPRO.md).
- `pytest -q`: 50 passed, 1 skipped.

### 2026-12-07 — Run 4 results and the run-5 plan (test-file scaling, both protocols)
- **Run 4 (Kaggle, UNSW, 8 seeds; ran with the code on GitHub at 763a793, so phase `g7` and the new report sections did not run):** A5 vs A0 on the test set: acc 89.98 ± 0.36 vs 89.59 ± 0.79, F1 90.52 ± 0.38 vs 90.26 ± 1.08, FPR 6.31 ± 0.44 vs 8.38 ± 3.19, AUROC 97.06 vs 96.46 (p 0.008), ECE 1.20 vs 35.04 (p 0.008), 4.4 vs 51.1 min per run. A6 = A5 (ΔF1 −0.01, ΔFPR −0.06). This confirms run 3 at n = 8.
- **User request (2026-12-07):** improve the results further, major changes allowed as long as the core idea stays, ~3 h, keep the conveniences.
- **Where the remaining error is (stream labels and feature statistics only; no test labels):**
  1. *The stream is saturated for this backbone.* On the initial models, every head on the embeddings reaches stream AUROC 98.8–98.9: the current per-branch LR, and LightGBM on the embeddings. LightGBM on the raw features reaches 99.2 (+1.5–2 stream F1), but that would replace the AOC-IDS model, so it is not used. Exact label-conflicting duplicates are only 0.46 % of attacks.
  2. *Two method candidates, A5, seeds 5009/5010, full streams, `--stream_only`.* Pre-registered rule: adopt if pooled stream F1 rises ≥ 0.3 at ≤ +0.1 pp stream FPR. Pooled stream F1 / FPR: current 89.66 / 0.89; `--probe_data pool` (probe fit on X0 + Accept-tier pseudo-labels, threshold still on X0 true normals; new flag, default `x0`) 89.65 / 0.89; `--epoch_1 2` 89.69 / 0.88. **Neither is adopted.** The flag stays, off.
  3. *The test file is scaled differently from the training file (SPEC §2 G7).* Per-feature ranges differ by up to 2× (`results/AUDIT.md` §5), an artificial shift. Stream FPR is 0.9 % but test FPR 6.3 %.
- **Run 5 = protocol change for every arm, A0 included; no method change.** Every run uses `--scaler train_fit` (test file scaled with the training-file scaler) and also scores the same final model with the paper's per-file scaling (`final.per_split_test`, now with `mode_fpr` for S1). Report: headline block A (paper scaling, compare with the paper) and block B (train-fit scaling). main.md: sections 1–7 train-fit, section 8 paper scaling. Plot 2 shows both side by side.
  - New phase `operating`: A5 at X0 FPR budgets 0.01 / 0.02 (tags `fpr0.01`, `fpr0.02`), 8 seeds. It is reported as an operating-point trade-off; the headline stays at the pre-registered 0.005.
  - New `RUN_ID` `run5-trainfit`. All initial models (8 seeds + S1) and the S1 A0 runs are imported from run 4. Static A0 runs are re-run because they were scored with the paper scaling only (`import_results` checks the scaler). Run 4's analyst/deviation runs stay in `results/previous/`.
  - Runtime: A0 with a restored model takes ~10 min; the 51 min in the tables included 800-epoch initial training. 70 runs, simulated 2.2 h runner time + ~15 min setup.
- **Caveat, stated before the run:** in a reduced smoke (seed 5009, 6,000 stream rows; not a result) A0 under train-fit scaling had FPR 0.54 % with recall 73 %. A5 had FPR 3.29 % with recall 84 %, and better acc/F1. Under the train-fit protocol A5 may therefore win on F1/accuracy/recall but not on FPR.
- `pytest -q`: 51 passed, 1 skipped.

### 2026-12-08 — Run 5 results; why the frozen test numbers do not move; deployment protocol
- **Run 5 (Kaggle, UNSW, 8 seeds; 3 initial models retrained because the attached input lacked them).** Paper scaling (A) is identical to run 4, as expected (no method change). Train-fit scaling (B), A5 vs A0: acc 89.93 ± 0.39 vs 89.74 ± 1.32, F1 90.20 ± 0.43 vs 90.10 ± 1.63, FPR 2.96 ± 0.27 vs 4.64 ± 2.09, AUROC 97.30 vs 96.86 (p 0.008), ECE 1.59 vs 33.18 (p 0.008). Operating points, A5 F1 / FPR: X0 budget 0.01 → 90.69 / 9.59 (paper) and 90.83 / 5.37 (train-fit); 0.02 → 90.37 / 14.63 and 91.00 / 9.35. S1: A3 stream injected-mode FPR 3.37 ± 5.12 vs A0 0.56 ± 0.28.
- **Reading.** Every arm and operating point sits at acc ≈ 90 / F1 ≈ 90–91 on test. The threshold only trades FPR for recall. Test AUROC ≈ 97 is the limit of a frozen model on this test file; the stream reaches 98.8.
- **Proxy for the paper's scaling distortion (stream labels only):** train online on the first half of the stream, then score the second half scaled with the TEST file's own MinMaxScaler (feature min/max only; test labels never read). A5 seed 5009: AUROC 98.82 clean vs 98.73 distorted. The distortion moves the threshold (FPR 0.83 → 1.75 %, recall 81.6 → 84.9 %), not the ranking.
- **Heads under the distortion (initial model, seed 5009, AUROC clean → distorted):** LR probe 98.83 → 98.76; LightGBM on raw features 99.22 → 98.95; LightGBM on embeddings + raw 99.05 → 98.91. The raw-feature advantage shrinks to ≈ +0.2 AUROC under the paper's scaling. Not worth replacing the AOC-IDS representation; not adopted.
- **New: deployment protocol (C), `--deploy`.** After both frozen scorings, the run keeps adapting online on the paper-scaled test file, prequentially: each batch is predicted before any update, so each row is scored once; labels are used for metrics only. Proven by `tests/test_deploy.py`: shuffled labels give identical predictions. The analyst arm is refused. The row order is fixed per seed (`DEPLOY_RNG_OFFSET`). The online loop is refactored into `_rounds()`; A0 stays bit-exact (`tests/test_regression.py`).
- **Deployment proxy (seed 5009, stream labels only):** first half of the stream as the online phase, second half scaled with the test file's own scaler as "deployment". F1 / FPR / AUROC, frozen-on-distorted → deploy-on-distorted: A0 87.78 / 0.91 / 98.51 → 86.90 / 0.68 / 98.01; A3 91.73 / 1.93 / 98.73 → 91.32 / 1.69 / 98.72; A4 91.40 / 1.75 / 98.68 → 91.34 / 1.70 / 98.71; A5 91.44 / 1.75 / 98.73 → 91.51 / 1.72 / 98.74. Deploy Accept rate ≈ 0.82. Accuracy change: A0 −0.92, A3 −0.48, A4 −0.06, A5 +0.09. So adaptation helps only the bounded-buffer arm, and barely; the proxy has no real traffic shift (same distribution, only rescaled), so it bounds what C can show on a shift-free stream, not on the real test file.
- **Superseded the same day** by the plan below (log1p inputs + protocol C).
- **Open:** S1 weakness (A3 injected-mode FPR 3.37 vs A0 0.56) is unchanged; the two-sided novelty idea is untested.


### 2026-12-08 — Run 6 plan: log1p inputs for the UEFT arms (DEVIATION, user request "major changes allowed")
- **Why.** Run 5: every arm, threshold and scaling gives test acc/F1 ≈ 90, AUROC ≈ 97; the head is not the limit, the representation is. The UNSW CSVs hold raw heavy-tailed counts (`sbytes` median 430, max 1.3e7; 38 non-binary columns), so MinMax alone puts almost every flow at ≈ 0 on them.
- **Change.** `--input_tf log1p` (ueft/data.py): log(1 + x) on every raw feature before the unchanged MinMax / test-scaling protocol. All features are ≥ 0; one-hot columns come back as {0, 1}. Backbone, CRC loss, optimiser, τ, lr and batch size are unchanged. Presets A1–A6 use it; A0 keeps the paper's inputs. Initial-model checkpoints get a `_log1p` suffix.
- **Evidence (stream labels only; test labels never read).** Seed 5009, frozen initial model, probe at the 0.5 % X0 budget, stream = 80 % split; "dist" = the same stream rows scaled with the TEST file's own MinMax (paper protocol distortion; test features' min/max only).

| epochs | MinMax AUROC clean / dist | log1p AUROC clean / dist | MinMax FPR clean / dist | log1p FPR clean / dist |
|---|---|---|---|---|
| 50 | 98.00 / 98.01 | 98.32 / 98.32 | 0.52 / 0.58 | 0.55 / 0.51 |
| 100 | 98.61 / 98.58 | 98.79 / 98.77 | 0.59 / 0.91 | 0.59 / 0.79 |
| 200 | 98.66 / 98.55 | 98.87 / 98.84 | 0.70 / 1.56 | 0.70 / 0.99 |
| 400 | 98.74 / 98.64 | 98.95 / 98.93 | 0.63 / 1.49 | 0.74 / 1.05 |

  log1p is ahead at every epoch count, and it is far less sensitive to the paper's test scaling (the FPR rise under "dist" drops from about +0.9 pp to about +0.3 pp). The 800-epoch points were stopped for time. **400 initial epochs** for the UEFT arms: log1p at 400 already beats MinMax at 400, and it halves the cost of the 8 new initial models.
- **Full online loop, A5 seed 5009** (deployment proxy: online phase on the first half of the stream, second half as deployment; stream labels only). AUROC / F1 / FPR, MinMax 800 epochs (run 5) → log1p 400 epochs: clean frozen 98.82 / 89.67 / 0.83 → 98.97 / 89.95 / 0.69; paper-scaling distortion, frozen 98.73 / 91.44 / 1.75 → 98.93 / 90.71 / 0.99; distortion + deployment adaptation 98.74 / 91.51 / 1.72 → 98.95 / 90.92 / 1.02. Ranking (AUROC) and FPR improve everywhere. F1 is higher on the clean stream but lower under the distortion: there, the MinMax model's threshold drifts toward "attack" (+0.9 pp FPR), which buys recall; log1p barely drifts.
- **Run 6 plan.** core A0/A3/A5 × 8 seeds with protocol C (`--deploy`), ablation A1/A4 × 8; 40 runs ≈ 2.9 h incl. setup. S1, operating points and A6 not rerun (time). Attribution: run 5's A5 (original inputs, same gate) is the input-transform ablation for protocols A and B.
- **Expectation, recorded before the run:** a small gain on protocols A/B (stream AUROC +0.2–0.3); the larger effect is expected where the paper's test scaling distorts inputs (protocol A). Whatever comes out is reported.

- **Added the same day: hybrid tree expert (`--hybrid lgb`, DEVIATION, user request "add more to the core code; < 3 h on Kaggle").** A LightGBM classifier on the inputs, fit ONCE on X0 (true labels; ~8 s), fused with the probe's log-odds (each standardised on X0, averaged); the same 0.5 % X0-normal FPR budget sets the threshold, on X0's 5-fold out-of-fold tree scores. The gate, calibration (T on X0, out-of-fold), online fine-tuning and deployment are unchanged; branch-disagreement signals stay the probe's. A5 seed 5009, stream deployment proxy (stream labels only), acc / F1 / FPR / AUROC: run 5 (MinMax) clean 87.22 / 89.67 / 0.83 / 98.82, distorted 89.19 / 91.44 / 1.75 / 98.73; log1p clean 87.54 / 89.95 / 0.69 / 98.97, distorted 88.39 / 90.71 / 0.99 / 98.93; **log1p + tree clean 89.21 / 91.41 / 0.57 / 99.16, distorted 89.67 / 91.82 / 1.01 / 99.05**; with deployment adaptation 89.86 / 91.98 / 1.14 / 99.06. Adopted for A1–A6 (presets). Kaggle cost: +~10 s per run. One seed only: the size of the gain on the test file is not known in advance.
