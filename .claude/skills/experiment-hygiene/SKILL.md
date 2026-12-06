---
name: experiment-hygiene
description: Rules for writing or editing any experiment, training-loop, metric or logging code in this IDS research repo (ueft/, run.py, scripts/). Use whenever touching code that affects reported numbers.
---

# Experiment hygiene (UEFT-IDS)

Apply these rules to any code that can change a reported number.

## Reproducibility
- Call `setup_seed(seed)` exactly where the original does, and in the same order, before the split and before model init. Any new randomness (k-means, reservoir sampling, LightGBM, quarantine shuffles) gets its own `np.random.default_rng(seed + offset)` with a fixed documented offset. **Never** use the global RNG, which would shift the original code's random stream and break the A0 regression test.
- k-means: `random_state=seed`, `n_init=5`. LightGBM: `seed=seed`, `deterministic=True`.
- Log the config, git commit hash, seed, dataset and wall-clock in every results JSON.

## Data discipline
- The test set is evaluated **once**, after the stream ends. No function in the online loop takes test arrays as an argument.
- Stream ground truth is for logging pseudo-label metrics only (and for `scripts/grid.py`).
- Keep the per-split MinMaxScaler behaviour (SPEC §2 G7) unless `--scaler train_fit` is set.

## Correctness traps in this codebase
- `F.normalize` before any cosine operation. Prototypes must be re-normalised after averaging or EMA.
- Do Gaussian and posterior maths in **log space** (`logsumexp`). With τ = 0.02 the scores cluster tightly and densities can under- or overflow.
- Floor σ at 1e-4 in every mixture fit. Floor PSI proportions at 1e-4.
- Run the model in `torch.no_grad()` + `model.eval()` for scoring, and switch back to `model.train()` before fine-tuning. Note that the original code never calls `eval()`. Since the network has no dropout or batchnorm this is harmless, but don't introduce layers that change that.
- Embeddings used for anchors, PSI references and prototypes must be recomputed with the **current** model each round (SPEC §2 G2).
- Process big tensors in batches of ≤ 8192 rows to bound memory on CPU.

## Logging schema
Each run writes `results/{arm}_{dataset}_{seed}[_{shift}].json` with keys:
- `config`, `git` (commit hash)
- `rounds`: a list of per-round dicts: `t, n_stream, pl_precision, pl_fpr, tier_frac{accept,quarantine,review}, accept_precision, T, K, D_t, psi_frozen, pool_size, sec`
- `final`: `tp, fp, tn, fn, acc, prec, rec, f1, fpr, fpr_at_95tpr, auroc, ece, per_family_recall, sec_total`

Always store raw confusion counts so metrics can be recomputed.

## Before saying "done"
Run `pytest -q` and a 1-seed smoke run, and paste the smoke run's `final` block.
