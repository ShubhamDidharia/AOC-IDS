# SPEC.md — UEFT-IDS: Trust-Gated Online Adaptation on top of AOC-IDS

> **Audience:** Claude Code (implementer). Read this file fully before writing code.
> **Goal:** Beat the AOC-IDS paper (INFOCOM 2024) mainly on **false-positive rate (FPR)** and **pseudo-label quality**, with accuracy/F1 **at least equal** to the paper. Every change must be measurable on its own (ablation toggles).
> **Base repo:** `https://github.com/xinchen930/AOC-IDS` (files: `online_training.py`, `utils.py`, `NSL_pre_data/`, `UNSW_pre_data/`).

---

## 0. How to use this spec (rules for Claude Code)

1. **Follow the phases in order (§6).** Do not start a phase until the previous phase's *Done-when* checks pass. Each phase is a separate commit or PR.
2. **Baseline first, and keep it bit-exact.** Phase 0 must reproduce the original script's predictions exactly for seed 5009. Every later change is behind a flag that defaults to the **original behaviour**.
3. **One config, one entry point.** Every component is toggled from `run.py` flags (§5). Never fork the training loop for an ablation.
4. **Never touch the test set during development or tuning.** Tune only on the stream ground truth (§7.3). The test set is used only once per final run.
5. **Share the initial model.** Cache the post-initial-training checkpoint per `(dataset, seed)` and reuse it in every arm. This is the biggest speed win and makes the arms directly comparable.
6. **Do not implement anything in §10 (out of scope).** If something seems missing, add a `TODO(spec)` comment and continue. Do not invent new components.
7. When this spec and the paper disagree, **the code (§2) wins**, then this spec, then the paper.

---

## 1. What is being changed, and why (one paragraph per change)

| ID | Change | Fixes (weakness in AOC-IDS) | Expected effect |
|---|---|---|---|
| **C1** | **Multi-prototype anchors + posterior decision** | One mean-normal vector + equal-weight two-Gaussian, density-based decision (V2). Normal traffic is clearly multimodal: in NSL train normals, `http` is 57%, `domain_u` 13%, `smtp` 10%, `ftp_data` 7% | Lower FPR: legitimate non-HTTP normals stop sitting far from a single average anchor |
| **C2** | **Evidence vector** `S(x) = [s_G, Δ_ED, d_M]` | The baseline throws away branch disagreement and keeps only `\|pdf_a − pdf_n\|` | Gives the gate real uncertainty signals |
| **C3** | **Calibration** (temperature scaling + entropy) | The baseline's "confidence" is an absolute density difference, not a probability | Thresholds that mean the same thing every round; ECE can be reported |
| **C4** | **Fuzzy pseudo-label triage** (Accept / Quarantine / Review); **RandomFlip removed** | Every prediction becomes a training label, and 20% (NSL) / 5% (UNSW) are deliberately flipped (V4) | Higher pseudo-label precision → stops the precision decay the paper's Table IV shows → lower FPR |
| **C5** | **Drift monitor (PSI) + anchor-pool tracking** | Anchor data is fixed to X₀ normals for ever (V3) | Prototypes follow benign drift. Confident-but-drifted batches go to Review |
| **C6** | **Bounded training buffer** | The training pool grows every round (V5) | Constant cost per round. Must not reduce accuracy (checked by a gate) |
| **C7** *(stretch)* | **XAI agreement** (TreeSHAP on a LightGBM surrogate vs Integrated Gradients) | Black-box decisions | Explanations for the Review queue. Optional extra gate signal, tested as the **last** ablation only |

**Main claim the thesis must support:** *At equal or better F1, UEFT-IDS reduces FPR and keeps pseudo-label precision from decaying across rounds, because only trusted pseudo-labels reach the optimiser.*

---

## 2. Ground truth from the actual code (read before Phase 0)

These facts come from `online_training.py` / `utils.py`. They override the paper and the earlier report where they differ.

| # | Fact in code | Consequence for this spec |
|---|---|---|
| G1 | `train_test_split(x_train, y_train, test_size=percent=0.8)`: **20% of the training file is labelled X₀; the other 80% is the unlabelled stream**. `KDDTest+` / `UNSWTest` are used **only once, after the stream ends**. | The stream has ground truth (`online_y_test`) that is never used for training → use it to **log pseudo-label precision every round** and to **tune hyperparameters** (§7.3). |
| G2 | The anchor `normal_temp` is **recomputed every round** as the mean of current-model embeddings of **X₀ normals only**. | "Frozen anchor" means the **anchor data is frozen**, not the vector. C5 grows the anchor data with accepted normals. |
| G3 | The mixture is fit by **Nelder–Mead** on a negative log-likelihood with **fixed 0.5/0.5 weights**, not EM. Initialisation comes from current pseudo-labels (`y_train_detection`). | C1 adds a free mixing weight π and decides by **posterior**, behind a flag. |
| G4 | Decision: `pdf_attack > pdf_normal`. Confidence: `\|pdf_attack − pdf_normal\|` (raw, unnormalised). Vote: the branch with the larger raw difference wins. | C3 replaces this with calibrated posteriors. |
| G5 | RandomFlip flips `flip_percent` of the **training** labels; `y_train_detection` (used to initialise the Gaussians) keeps the **unflipped** predictions. | Gated arms set `flip_percent=0`. |
| G6 | Every round fine-tunes for `epoch_1` epochs over the **whole accumulated pool** (`x_train_this_epoch`). | C6 bounds this. |
| G7 | `SplitData.transform` **fits a new `MinMaxScaler` on each file** (train and test scaled separately). | Known quirk. **Keep it** so results compare with the paper. Add `--scaler {per_split,train_fit}` with default `per_split`, and report `train_fit` only as a side note. |
| G8 | Encoder `in → 2^round(log2 in)/2 → /4` (NSL 121→64→32, UNSW 196→128→64). The last encoder layer is linear (no activation). The decoder mirrors it back to input size. Loss = `CRC(enc) + CRC(dec)`, τ = 0.02, SGD lr 1e-3, batch size 128. | **Do not change the backbone or the loss.** All contributions sit around them. |
| G9 | Seeds: `seed=5009`, 5 rounds (5009–5013). NSL default `epochs=4`. The README's UNSW command uses `--epochs 800 --flip_percent 0.05 --sample_interval 2784` (the report said 300). | Phase 0 runs both 300 and 800 for UNSW and keeps whichever reproduces the paper (89.19 / 90.14). Record the choice in `results/REPRO.md`. |
| G10 | Test counts confirmed: NSL 9,711 normal / 12,833 attack; UNSW 37,000 / 45,332. | FPR is computed directly from the confusion matrix. No reconstruction needed. |
| G11 | The stream is a **random** split, so it has no time order and no real drift. | Drift claims need **constructed shift streams** (§7.2). |

---

## 3. Target repository layout

```
AOC-IDS/
├── online_training.py          # ORIGINAL — never edit (regression reference)
├── utils.py                    # ORIGINAL — never edit
├── run.py                      # single entry point (argparse → Config → loop)
├── ueft/
│   ├── __init__.py
│   ├── config.py               # @dataclass Config + argparse; ablation presets (A0–A6)
│   ├── data.py                 # load, split (identical to original), shift-stream builders
│   ├── backbone.py             # AE + CRCLoss copied verbatim from utils.py
│   ├── head.py                 # GaussianHead: legacy mode (G3/G4) + posterior mode (C1)
│   ├── prototypes.py           # C1: spherical k-means, K selection, anchor pool
│   ├── evidence.py             # C2: s_G, Δ_ED, d_M
│   ├── calibration.py          # C3: temperature fit, p_cal, entropy, ECE
│   ├── drift.py                # C5: PSI monitor (frozen + EMA refs, rolling window)
│   ├── triage.py               # C4: memberships, rules, risk score, queues
│   ├── buffer.py               # C6: stratified reservoir training pool
│   ├── xai.py                  # C7 (stretch): surrogate+TreeSHAP, IG, A_XAI
│   ├── loop.py                 # online loop (one function, flags select behaviour)
│   └── metrics.py              # all metrics in §8; JSON logging
├── scripts/
│   ├── run_arms.sh             # runs A0–A6 × datasets × seeds
│   ├── sweep_flip.sh           # λ sensitivity on baseline
│   ├── grid.py                 # small hyperparameter grid (§7.3)
│   └── aggregate.py            # results/*.json → tables (mean ± SD) + plots
├── tests/                      # pytest; fast, CPU, run on small subsets
└── results/                    # json per run, REPRO.md, tables/, plots/
```

Dependencies: keep `requirements.txt` versions working. Add `lightgbm`, `shap` **only in Phase 6**. Implement IG by hand (≈20 lines, §4.7) so Captum isn't needed. Use `scikit-learn` for k-means and silhouette. Everything except the backbone runs on CPU with NumPy.

---

## 4. Component specifications (HOW)

Notation: for branch `b ∈ {en, de}`, `v_b(x)` = L2-normalised branch output. X₀ = labelled 20% split. `B_t` = stream batch at round t (size m = `sample_interval`).

### 4.1 C1 — Multi-prototype anchors + posterior decision (`prototypes.py`, `head.py`)

**Anchor pool** `P_t` = embeddings of X₀ normals ∪ accepted normals in the anchor reservoir (C5; empty until C5 is on). Recompute embeddings with the **current** model every round, as the original code does (G2).

**Prototypes (per branch):**
1. Run spherical k-means on `P_t` (L2-normalised rows; use sklearn `KMeans` on normalised vectors and re-normalise the centroids). `n_init=5`, fixed `random_state=seed`.
2. Choose **K once per seed**, after initial training, by silhouette (cosine metric) over `K ∈ {1,2,4,6,8,12,16}` on a ≤10k subsample. K=1 is allowed (silhouette undefined → treat its score as 0; pick K>1 only if silhouette > 0.10). Log every candidate's score.
3. Later rounds keep K fixed and **warm-start** from the previous centroids. Smooth: `μ_k ← normalise((1−α)·μ_k^old + α·μ_k^new)` with `α = 0.3` (flag `--proto_ema`).

**Score:** `s_b(x) = max_k cos(v_b(x), μ_k)`, plus `k*(x) = argmax_k` (a behaviour-mode tag; logged, used by d_M).

**Mixture fit (posterior mode, `--head posterior`):** fit a 2-component 1-D Gaussian mixture to the scores of the current training pool with **free mixing weight π** (EM, ≤200 iterations, tol 1e-6, σ floor 1e-4). Initialise from the current pseudo-label split, as in G3. The normal component is the one with the larger mean.
`P_b(attack | x) = π_a N(s; μ_a, σ_a) / (π_a N_a + π_n N_n)` computed in log-space.

**Legacy mode (`--head legacy`, default):** exactly G3 + G4 (Nelder–Mead, 0.5/0.5, density compare, raw-difference vote). Required for A0.

**Branch fusion (posterior mode):** `logit_b = log P_b(a|x) − log P_b(n|x)`, then `z(x) = (logit_en + logit_de)/2`. The prediction is `z > 0`. (This replaces the raw-difference vote.)

### 4.2 C2 — Evidence vector (`evidence.py`)

| Signal | Definition | Range normalisation |
|---|---|---|
| `s_G` | `z(x)` from 4.1 (log-likelihood ratio, attack vs normal). In legacy mode use `log pdf_a − log pdf_n` of the winning branch. | Used by C3 |
| `Δ_ED` | `\|σ(logit_en) − σ(logit_de)\|` (σ = logistic). Also a binary flag `branch_conflict = sign(logit_en) ≠ sign(logit_de)` | Already in [0,1] |
| `d_M` | Mahalanobis distance of the **encoder** embedding to its nearest prototype `k*`, using that cluster's covariance with **Ledoit–Wolf shrinkage** (`sklearn.covariance.LedoitWolf`, refit each round on the anchor pool) | Convert to `n(x)` = empirical CDF of `d_M` over the anchor pool → [0,1] |

When K=1 (or C1 is off), `d_M` uses the single anchor cloud. Mahalanobis per cluster is required so the novelty signal doesn't reintroduce the single-centroid flaw.

### 4.3 C3 — Calibration (`calibration.py`)

- `p_cal(x) = σ(z(x) / T)`. Fit T > 0 each round by minimising NLL on **X₀** scores with their true labels (bounded 1-D search, T ∈ [0.05, 20]). Log T per round.
  *Why X₀:* the Gaussians are fit without labels, so X₀ scores are not directly overfit. This also avoids removing any labelled data, which would make the arms incomparable.
- `conf(x) = |2·p_cal − 1| ∈ [0,1]`; entropy `H(x) = −p log p − (1−p) log(1−p)` (natural log, max ln 2).
- **ECE:** 15 equal-width bins on `p_cal`. Report it on the test set at the end of every arm (A0 uses the min-max-normalised raw difference as its "confidence", for comparison).

### 4.4 C4 — Fuzzy triage (`triage.py`)

**Membership helpers:** `ramp(x;a,b) = clip((x−a)/(b−a), 0, 1)`; `tri(x;a,b,c)` is the standard triangle.

| Fuzzy set | Definition (defaults; the grid in §7.3 may change marked ✱ values) |
|---|---|
| `conf_hi` | `ramp(conf; 0.6✱, 0.9)` |
| `conf_med` | `tri(conf; 0.3, 0.55, 0.8)` |
| `conf_lo` | `1 − ramp(conf; 0.2, 0.5)` |
| `nov_hi` | `ramp(n(x); 0.95, 0.99)` |
| `dis_hi` | `max(ramp(Δ_ED; 0.3, 0.6), branch_conflict)` |
| `drift_hi` | `ramp(D_t; 0.10, 0.25)` (batch scalar from C5; 0 if C5 off) |
| `agree_lo` | `1 − ramp(A_XAI; 0.4, 0.7)` (only if C7 on; else 0) |

**Rules** (AND = min, OR = max, NOT = 1−·). `ŷ` = predicted class (`z>0`).

```
Accept     = min(conf_hi, 1−drift_hi, 1−dis_hi, 1−agree_lo, (ŷ==normal ? 1−nov_hi : 1))
Quarantine = max( min(conf_med, nov_hi),
                  min(conf_hi, nov_hi, ŷ==normal) )
Review     = max( min(conf_hi, drift_hi),
                  min(conf_lo, max(nov_hi, dis_hi)),
                  min(conf_hi, agree_lo) )
```

**Routing:** `tier = argmax(Accept, Quarantine, Review)`. Accept also requires `Accept ≥ τ_acc` (default 0.5✱). If every strength is below 0.2, the tier is **Quarantine** (default-deny).

Note: high novelty is expected for predicted **attacks** (they are far from normal), so it only penalises predicted normals. This fixes an ambiguity in the slides.

**Queues:**
- **Accept** → `(x, ŷ)` goes into the training buffer (C6). Both classes can be accepted.
- **Quarantine** → kept in a queue and **re-scored next round** with the updated model. Promoted if it becomes Accept; otherwise dropped from training **permanently** after `q_max = 2` re-scores (logged).
- **Review** → appended to `review_queue`, ranked by risk `R`. Never trained on (`--review_budget 0`, default). *Optional, off by default:* `--review_budget β` lets an "analyst" (stream ground truth) label the top-β fraction of R per round. Report this only as a separate, clearly labelled arm.

**Risk score (ranking only; does not route):**
`R = 0.4·(1−conf) + 0.2·drift_hi + 0.2·nov_hi + 0.2·dis_hi` (+ `0.2·agree_lo` if C7 is on; then renormalise the weights to sum to 1). Higher means more suspicious. *(This fixes the sign error on the slides, where high confidence raised risk.)*

**RandomFlip:** forced to 0 whenever triage is on.

### 4.5 C5 — Drift monitor + anchor tracking (`drift.py`, `prototypes.py`)

**PSI (per round, encoder space):**
1. Reference bins: for each latent dimension j, 10 quantile bin edges from the **X₀-normal embeddings under the current model**. Both reference and current batch use the same model, so the signal measures data shift, not model change.
2. `PSI_j = Σ_i (c_i − r_i)·ln(c_i / r_i)` with ε = 1e-4 added to the proportions. `PSI = mean_j PSI_j`.
3. Computed on **predicted-normal** samples of `B_t` only. Otherwise ordinary changes in attack mix register as drift.
4. Two references: `PSI_frozen` (X₀-normal bins) and `PSI_ema` (bin proportions updated as an EMA, β = 0.2, from **accepted normals** of each round).
5. `D_t = rolling_mean_3(PSI_ema)` feeds triage. `PSI_frozen` is **logged only**: it shows total drift since day 1, while `D_t` shows drift that hasn't been absorbed yet. This keeps the monitor from firing forever after one permanent shift.

**Anchor tracking:** accepted normals with `conf ≥ 0.9` and `nov_hi = 0` enter an **anchor reservoir**, FIFO, capped at `0.5·|X₀ normals|`. The anchor pool `P_t` (4.1) = X₀ normals ∪ anchor reservoir. This makes the prototypes follow benign drift, while the gate guards the reservoir against poisoning.

### 4.6 C6 — Bounded buffer (`buffer.py`)

The training pool = **all of X₀ (always kept, true labels)** ∪ an accepted-sample reservoir capped at `N_max = 3·|X₀|`✱. The reservoir uses class-stratified reservoir sampling, preserving the predicted class ratio of accepted samples. Fine-tune `epoch_1` epochs over this pool. Flag `--buffer {unbounded,reservoir}`; default `unbounded` until Phase 5 passes its gate.

### 4.7 C7 — XAI agreement (stretch, `xai.py`; Phase 6 only)

- **Model score explained:** `F(x) = z(x)` (differentiable through the backbone. Use a straight-through approximation for `max_k` — the gradient of the argmax prototype's cosine).
- **IG:** baseline `x′` = mean of X₀ normals (inputs); 32 steps; Riemann-trapezoid; `IG_i = (x_i−x′_i)·mean_α ∂F/∂x_i`. Check completeness: `ΣIG ≈ F(x)−F(x′)` within 5%; log violations.
- **SHAP:** LightGBM regressor surrogate trained each round on ≤20k pool samples to predict `z(x)`. Log surrogate R² on a held-out 10%; if R² < 0.8, set `A_XAI = NaN` and treat `agree_lo = 0`, so a bad surrogate can't pollute the gate. Then run TreeSHAP.
- `A_XAI = 1 − ‖r_IG − r_SHAP‖₁ / (‖r_IG‖₁ + ‖r_SHAP‖₁ + 1e-8)`, computed on absolute attributions.
- **Cost control:** compute on **Review queue + a random 5% of each batch** only. As a gate signal (A6), samples without A_XAI get `agree_lo = 0`.

---

## 5. Config and ablation presets (`ueft/config.py`)

Flags (defaults = original behaviour): `--dataset`, `--epochs`, `--epoch_1`, `--percent`, `--flip_percent`, `--sample_interval`, `--seeds`, `--head {legacy,posterior}`, `--prototypes {1,auto}`, `--proto_ema`, `--evidence/--no-evidence`, `--calibrate`, `--triage`, `--tau_acc`, `--conf_hi_a`, `--drift`, `--anchor_track`, `--buffer {unbounded,reservoir}`, `--buffer_mult`, `--xai`, `--review_budget`, `--scaler`, `--shift {none,benign_holdout,family_holdout}`, `--ckpt_dir`, `--out`.

| Arm | Description | Key flags |
|---|---|---|
| **A0** | AOC-IDS reproduced | `legacy, K=1, flip on` |
| **A1** | + multi-prototype + posterior head (decision head only) | `posterior, K=auto, flip on` |
| **A2** | Gate only, single centroid | `posterior, K=1, evidence, calibrate, triage, flip 0` |
| **A3** | **Core method** = A1 + gate | `posterior, K=auto, evidence, calibrate, triage, flip 0` |
| **A4** | A3 + drift monitor + anchor tracking | `+ drift, anchor_track` |
| **A5** | **Full UEFT-IDS** = A4 + bounded buffer | `+ buffer reservoir` |
| **A6** *(stretch)* | A5 + XAI agreement in the gate | `+ xai` |

A1 vs A0 isolates the decision-head fix. A2 vs A0 isolates the gate. A3 shows the two combined. A4 and A5 must **not hurt** on the static streams; their value is shown on the shift streams (§7.2).

---

## 6. Implementation phases (each = one commit/PR)

### Phase 0 — Refactor + reproduce (no behaviour change)
- Move the original logic into `ueft/` + `run.py` with legacy defaults. Copy `AE` and `CRCLoss` verbatim.
- Add per-round JSON logging (§8) and checkpoint caching after initial training (`ckpt/{dataset}_{seed}_e{epochs}.pt`).
- **Tests:** `tests/test_regression.py` runs the original script and `run.py --preset A0` on NSL with seed 5009 and a reduced stream (first 6,000 stream rows) and asserts **identical predictions**. `test_crc_loss.py`: loss on a fixed tensor equals the original implementation.
- **Done-when:** full A0 runs on both datasets, 5 seeds, land within ±1.0 accuracy of the paper (NSL 88.90 / F1 90.81; UNSW 89.19 / 90.14). Test FPR is logged (expect ≈ 20.7% NSL, ≈ 11.3% UNSW). UNSW epochs choice recorded (G9). Write `results/REPRO.md`.
- Also run `scripts/sweep_flip.sh`: A0 with `flip_percent ∈ {0, 0.05, 0.1, 0.2, 0.3}`, NSL, 5 seeds. Save the table; it is motivation evidence for C4.

### Phase 1 — C1 (arm A1)
- Implement `prototypes.py` and posterior mode in `head.py`. Log the silhouette curve and chosen K per seed, plus mode-tag histograms against `service_*` columns of X₀ normals (sanity check: modes should line up with services).
- **Tests:** EM recovers known parameters on synthetic 1-D data (±0.02). With K=1 + posterior + π fixed at 0.5, predictions match legacy density decisions on ≥99% of samples.
- **Done-when (gate):** A1 test FPR < A0 FPR on NSL (mean over 5 seeds) with F1 ≥ A0 − 0.5. **If it fails:** keep the posterior head, set K=1, record the finding (also a valid result), and continue.

### Phase 2 — C2 + C3 (no routing yet)
- Compute and log `S(x)`, `p_cal`, `H`, ECE every round. Behaviour must not change yet (predictions = A1).
- **Tests:** T fit lowers NLL on X₀ versus T=1. Mahalanobis matches a NumPy reference. `n(x)` is in [0,1].
- **Done-when:** test ECE(p_cal) < ECE(A0 confidence). On the stream, pseudo-label error rate rises as `conf` falls (log a reliability table: error rate per conf decile). **This table justifies the gate; it must be monotone-ish before Phase 3.**

### Phase 3 — C4 triage (arms A2, A3)
- Implement memberships, rules, queues and the risk score. Force flip to 0.
- Log per round: tier fractions, **precision of the Accept tier against the stream ground truth**, class mix of Accept, Quarantine promotion rate, review-queue size.
- **Tests:** a unit test per rule with hand-built inputs; default-deny branch; Quarantine expiry after `q_max`.
- **Done-when (main gate):** A3 vs A0 on NSL and UNSW, 5 seeds:
  - Accept-tier pseudo-label precision ≥ A0 pseudo-label precision every round (A0's are measured before flipping).
  - Test FPR: A3 < A0 by **≥ 3 pp on NSL** (target; see §9).
  - Test F1: A3 ≥ A0 − 0.5.
  - Accept rate ≥ 40% of the stream (otherwise the model stops adapting). **If it's below:** run the grid (§7.3) before changing any logic.

### Phase 4 — C5 drift + anchor tracking (arm A4)
- Implement PSI (two references, rolling window) and the anchor reservoir.
- Build the shift streams (§7.2).
- **Done-when:** on static streams, A4 is within ±0.5 F1 of A3. On the benign-holdout stream, A4's FPR on the injected mode in the rounds after injection is below A3's, and `D_t` rises at injection and falls back (EMA absorption) while `PSI_frozen` stays high.

### Phase 5 — C6 bounded buffer (arm A5)
- **Done-when:** A5 is within ±0.5 F1 / ±1 pp FPR of A4, and the wall-clock of the last round is ≤ 1.2× the first (A4's grows roughly linearly). Log seconds per round.

### Phase 6 — C7 XAI (arm A6, stretch; only if Phases 0–5 are done)
- **Done-when:** IG completeness holds on ≥ 95% of explained samples. Surrogate R² logged. A6 vs A5 is reported whatever the outcome. If it doesn't help, keep XAI as **analyst-queue explanations only** and report that.

### Phase 7 — Final runs + aggregation
- `scripts/run_arms.sh` runs A0–A5 (A6 if done) × {nsl, unsw} × 5 seeds (5009–5013) with frozen hyperparameters, plus the shift streams.
- `scripts/aggregate.py` writes `results/tables/main.md` (mean ± SD) and the plots listed in §8.

---

## 7. Experimental protocol

### 7.1 Datasets
Use the provided preprocessed CSVs unchanged (`--scaler per_split`, G7). NSL: binary label `labels2`; `labels5` is used only to build shift streams and for per-family recall. UNSW: `label`.

### 7.2 Shift streams (`data.py`) — the evidence for C5
Built from the training file only. The test set is untouched.
- **S1 benign-mode holdout:** remove all normals with a chosen service (NSL: `service_domain_u`; UNSW: `service_dns`) from **X₀**. Re-order the stream so those samples appear **only in the second half**. Measure FPR on that mode per round.
- **S2 attack-family holdout (NSL):** remove `R2L` from X₀ and the first half of the stream; inject it in the second half. Measure recall on R2L per round and Accept-tier precision.
- Also run S1/S2 for A0 and A3 so the comparison is direct.

### 7.3 Hyperparameter selection (small grid; replaces PSO/GA)
- **Data:** tuning seeds **{101, 102}** (not reporting seeds), NSL only. Selection metric: **stream** FPR at stream F1 ≥ A0's stream F1, computed from stream ground truth. **Never the test set.**
- **Grid (27 configs max):** `tau_acc ∈ {0.4, 0.5, 0.6}` × `conf_hi_a ∈ {0.5, 0.6, 0.7}` × `buffer_mult ∈ {2, 3, 4}` (the last only from Phase 5).
- Freeze the winner in `ueft/config.py` with a comment, and reuse it for UNSW unchanged (this shows the settings transfer across datasets).

### 7.4 Reporting
Mean ± SD over 5 seeds for every metric. Paired comparison A3 vs A0 and A5 vs A0: a Wilcoxon signed-rank test over seeds. Note that n = 5 gives little power, so report effect sizes alongside.

---

## 8. Metrics and logging (`metrics.py`)

**Per run (test set, end of stream):** accuracy, precision, recall, F1, **FPR**, TNR, **FPR @ 95% TPR** (from ROC on `p_cal`, or on the legacy score for A0), AUROC, ECE, per-family recall (NSL `labels5`: DoS / Probe / R2L / U2R; seen vs unseen if derivable), total wall-clock.

**Per round (stream):** pseudo-label precision / recall / FPR (ground truth from `online_y_test`), tier fractions, Accept precision, Accept class mix, Quarantine promotions, review-queue size, T, K, `D_t`, `PSI_frozen`, seconds, pool size.

**Format:** `results/{arm}_{dataset}_{seed}[_{shift}].json` holding `{"config":…, "rounds":[…], "final":{…}}`.

**Plots (aggregate.py):**
1. Pseudo-label precision vs round, A0 vs A3 vs A5. *This is the headline plot.*
2. Test FPR bar chart by arm, with SD error bars.
3. Abstention (Quarantine + Review) rate vs FPR reduction.
4. Reliability diagram, A0 vs A3.
5. S1: injected-mode FPR vs round, plus `D_t` / `PSI_frozen` over it.
6. Seconds per round, A4 vs A5.

---

## 9. Success criteria (what "improves over the paper" means)

| Metric | Paper / A0 | Target for A3 / A5 | Must not happen |
|---|---|---|---|
| NSL test FPR | ≈ 20.7% | **≤ 15%** | — |
| UNSW test FPR | ≈ 11.3% | **≤ 9%** | — |
| NSL / UNSW F1 | 90.81 / 90.14 | ≥ paper − 0.5 (aim ≥ paper) | F1 drop > 1.0 |
| Pseudo-label precision trend | decays (Table IV) | non-decreasing across rounds | — |
| ECE | not reported | report; A3 < A0 | — |
| Zero-day (unseen) recall, NSL | > 91% | ≥ 90% | Drop > 2 pp |
| Cost per round | grows linearly | flat (A5) | — |

**Do not promise accuracy above the fully-labelled ceiling** (NSL 91.02 / 92.36, UNSW 89.67 / 90.12 offline). If a result exceeds it, check for test-set leakage before reporting.

These targets are hypotheses. If a gate fails, the fallback written in that phase applies, and the negative result is reported, not hidden.

---

## 10. Out of scope — do NOT implement

- Conformal prediction / `q_conformal` (dropped from the evidence and uncertainty vectors).
- Rare-attack augmentation / synthetic (GAN or otherwise) data generation.
- PSO / GA or any metaheuristic tuning. Only the grid in §7.3.
- Cross-family robustness screening / shortcut-feature audits.
- Any change to the encoder/decoder architecture, CRC loss, optimiser, τ, lr or batch size.
- Multi-class (attack-family) prediction.
- New datasets, PCAP parsing, feature selection.

---

## 11. Decisions that settle earlier ambiguities (do not re-litigate)

| Ambiguity (slides / report) | Decision |
|---|---|
| "Frozen" core vs "fine-tune AOC-IDS" | Architecture and loss are fixed. **Weights are fine-tuned, on Accept-tier samples (+X₀) only.** |
| What `z` is in `softmax(z/T)` | `z` = fused log-likelihood ratio (§4.1). Latent vectors are called `v`, never `z`. |
| Single-cloud Mahalanobis | Per-prototype Mahalanobis with shrinkage (§4.2). |
| Risk score sign | R uses `1 − conf`. R ranks only; the rules route. |
| Unbounded `D_{t+1} = D_t ∪ A_t` | Bounded reservoir (C6). X₀ is always kept. |
| Drift as a label-flipper | Never. Drift only routes samples to Review. |
| RandomFlip | Removed whenever triage is on. Kept in A0/A1 for comparability. |
| "Autoencoder" naming | Code and docs say "encoder/decoder contrastive branches". The decoder has no reconstruction loss. |

---

## 12. Definition of done (whole project)

- [ ] Phases 0–5 merged; every *Done-when* box checked or its fallback documented.
- [ ] `results/tables/main.md` with A0–A5 × 2 datasets, mean ± SD, all §8 metrics.
- [ ] Plots 1–6 in `results/plots/`.
- [ ] `results/REPRO.md`: commands, UNSW epochs choice, hardware, runtime.
- [ ] `pytest -q` passes on CPU in < 2 minutes.
- [ ] README section: one command per arm.
