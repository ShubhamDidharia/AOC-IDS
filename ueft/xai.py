"""C7 (stretch): XAI agreement between Integrated Gradients and TreeSHAP on a surrogate (SPEC §4.7).

* Explained score F(x) = z(x), the fused log-odds, differentiable through the backbone. The max over
  prototypes passes the gradient of the arg-max prototype's cosine (straight-through, as specified).
* IG: baseline x′ = mean of X0 normals (inputs); 32 steps, trapezoid rule;
  IG_i = (x_i − x′_i) · mean_α ∂F/∂x_i. Completeness: |Σ IG − (F(x) − F(x′))| ≤ 5 % of |F(x) − F(x′)|.
* SHAP: LightGBM regressor surrogate trained each round on ≤ 20k pool samples to predict z(x);
  R² on a held-out 10 %. If R² < 0.8 → A_XAI = NaN (agree_lo = 0). TreeSHAP values come from
  LightGBM's own `pred_contrib=True` (exact TreeSHAP; the `shap` package is not needed — user decision
  2026-12-06).
* A_XAI = 1 − ‖r_IG − r_SHAP‖₁ / (‖r_IG‖₁ + ‖r_SHAP‖₁ + 1e-8) on absolute attributions.
  Implementation choice (spec silent): each |attribution| vector is L1-normalised first, so A_XAI compares
  the *pattern* of feature importance; IG and SHAP use different baselines, so raw magnitudes differ.
* Completeness uses an absolute floor of 1e-3 for |F(x) − F(x′)| (implementation choice).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

IG_STEPS = 32
IG_TOL = 0.05
IG_ABS_FLOOR = 1e-3
SURROGATE_MAX = 20_000
SURROGATE_HOLDOUT = 0.10
R2_MIN = 0.8
EXPLAIN_RANDOM_FRAC = 0.05
XAI_RNG_OFFSET = 404
LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _log_normal(s: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    return -0.5 * ((s - mu) / sd) ** 2 - np.log(sd) - LOG_SQRT_2PI


def z_torch(model, x: torch.Tensor, protos, fits: dict) -> torch.Tensor:
    """Differentiable z(x) = (logit_en + logit_de) / 2 in float64 (matches head.apply_posterior)."""
    e, d = model(x)
    out = []
    for b, v in (("en", e), ("de", d)):
        v = F.normalize(v, p=2, dim=1).double()
        c = torch.as_tensor(protos.cents[b], dtype=torch.float64, device=v.device)
        s = (v @ c.T).max(dim=1).values          # gradient of the arg-max prototype (straight-through)
        f = fits[b]
        if f.get("kind") == "probe":                 # run-3 probe decision: linear in the embedding
            out.append(v @ torch.as_tensor(f["w"], dtype=torch.float64, device=v.device) + f["c"])
            continue
        out.append(np.log(f["pi_a"]) + _log_normal(s, f["mu_a"], f["sd_a"])
                   - np.log(f["pi_n"]) - _log_normal(s, f["mu_n"], f["sd_n"]))
    return (out[0] + out[1]) / 2.0


def integrated_gradients(model, x: torch.Tensor, baseline: torch.Tensor, protos, fits: dict,
                         steps: int = IG_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Returns (IG (n, d), completeness ok (n,))."""
    was = model.training
    model.eval()
    x = x.detach().float()
    x0 = baseline.detach().float().view(1, -1).expand_as(x)
    alphas = torch.linspace(0.0, 1.0, steps + 1)
    w = torch.full((steps + 1,), 1.0 / steps)
    w[0] = w[-1] = 0.5 / steps                      # trapezoid weights, Σ w = 1
    g_avg = torch.zeros_like(x, dtype=torch.float64)
    for a, wt in zip(alphas, w):
        xi = (x0 + a * (x - x0)).clone().requires_grad_(True)
        zi = z_torch(model, xi, protos, fits)
        g, = torch.autograd.grad(zi.sum(), xi)
        g_avg += wt.double() * g.double()
    ig = ((x - x0).double() * g_avg).cpu().numpy()
    with torch.no_grad():
        delta = (z_torch(model, x, protos, fits) - z_torch(model, x0, protos, fits)).cpu().numpy()
    if was:
        model.train()
    err = np.abs(ig.sum(axis=1) - delta)
    ok = err <= np.maximum(IG_TOL * np.abs(delta), IG_ABS_FLOOR)
    return ig, ok


def fit_surrogate(x_pool: np.ndarray, z_pool: np.ndarray, seed: int):
    """LightGBM regressor for z on ≤ 20k pool rows; returns (model, held-out R²)."""
    import lightgbm as lgb
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(seed + XAI_RNG_OFFSET)
    n = len(x_pool)
    idx = rng.permutation(n)[:min(n, SURROGATE_MAX)]
    n_ho = max(1, int(SURROGATE_HOLDOUT * len(idx)))
    ho, tr = idx[:n_ho], idx[n_ho:]
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed,
                          deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
    m.fit(x_pool[tr], z_pool[tr])
    return m, float(r2_score(z_pool[ho], m.predict(x_pool[ho])))


def tree_shap(surrogate, x: np.ndarray) -> np.ndarray:
    """Exact TreeSHAP per feature (drops LightGBM's bias column)."""
    return surrogate.predict(x, pred_contrib=True)[:, :-1]


def agreement(ig: np.ndarray, shap: np.ndarray) -> np.ndarray:
    a = np.abs(ig); a = a / (a.sum(axis=1, keepdims=True) + 1e-12)
    b = np.abs(shap); b = b / (b.sum(axis=1, keepdims=True) + 1e-12)
    return 1.0 - np.abs(a - b).sum(axis=1) / (a.sum(axis=1) + b.sum(axis=1) + 1e-8)


def explain(model, protos, fits: dict, x_explain: torch.Tensor, baseline: torch.Tensor,
            x_pool: torch.Tensor, z_pool: np.ndarray, seed: int) -> dict:
    """A_XAI for x_explain (NaN everywhere if the surrogate is poor) + diagnostics."""
    t0 = time.time()
    if len(x_explain) == 0:
        return {"A": np.zeros(0), "ig_ok": np.zeros(0, bool), "r2": None, "sec": 0.0}
    sur, r2 = fit_surrogate(x_pool.detach().cpu().numpy(), np.asarray(z_pool, float), seed)
    ig, ok = integrated_gradients(model, x_explain, baseline, protos, fits)
    sh = tree_shap(sur, x_explain.detach().cpu().numpy())
    A = agreement(ig, sh)
    if r2 < R2_MIN:
        A = np.full(len(A), np.nan)                # bad surrogate must not pollute the gate (§4.7)
    return {"A": A, "ig_ok": ok, "r2": r2, "sec": time.time() - t0}
