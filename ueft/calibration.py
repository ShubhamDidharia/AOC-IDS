"""C3: temperature scaling + entropy + ECE (SPEC §4.3).

p_cal = σ(z / T); T > 0 fit each round by minimising NLL on X0 scores with their true labels
(bounded search, T ∈ [0.05, 20]). conf = |2 p_cal − 1|, H = binary entropy (nats, max ln 2).

DEVIATION (user decision 2026-12-06, `--calib classwise`; default `single` = SPEC): one temperature per
side of the decision boundary, p_cal = σ(z / T_n) for z ≤ 0 and σ(z / T_a) for z > 0, each fit by NLL on
the X0 samples on that side. Needed because z is bounded for predicted normals (≈ [−4, 0]) but reaches
thousands for predicted attacks, so a single T saturates at its bound (results/PROGRESS.md, Phase 2).
Sign-preserving and monotone in z, so predictions never change. T_a gets a wider bound.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

T_BOUNDS = (0.05, 20.0)
T_BOUNDS_ATTACK = (0.05, 1e4)   # classwise only: z on the attack side reaches ~1e3
EPS = 1e-12


def nll(z, y, T: float) -> float:
    """Mean binary NLL of σ(z/T), computed stably (log-sigmoid)."""
    z, y = np.asarray(z, float) / T, np.asarray(y, float)
    return float(np.mean(np.logaddexp(0.0, -z) * y + np.logaddexp(0.0, z) * (1 - y)))


def fit_temperature(z, y) -> float:
    r = minimize_scalar(lambda t: nll(z, y, t), bounds=T_BOUNDS, method="bounded",
                        options={"xatol": 1e-4})
    return float(r.x)


def p_cal(z, T: float) -> np.ndarray:
    return expit(np.asarray(z, float) / T)


def _fit_log_t(z, y, bounds) -> float:
    """Bounded NLL search over log T (scale-free; needed for the wide attack-side range)."""
    if len(z) == 0:
        return 1.0
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    r = minimize_scalar(lambda lt: nll(z, y, float(np.exp(lt))), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-4})
    return float(np.exp(r.x))


def fit_temperature_classwise(z, y) -> tuple[float, float]:
    """(T_n, T_a): T_n on X0 samples with z ≤ 0, T_a on those with z > 0."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    neg = z <= 0
    return _fit_log_t(z[neg], y[neg], T_BOUNDS), _fit_log_t(z[~neg], y[~neg], T_BOUNDS_ATTACK)


def p_cal_classwise(z, T_n: float, T_a: float) -> np.ndarray:
    z = np.asarray(z, float)
    return expit(np.where(z <= 0, z / T_n, z / T_a))


def nll_classwise(z, y, T_n: float, T_a: float) -> float:
    z = np.asarray(z, float)
    return nll(np.where(z <= 0, z / T_n, z / T_a), y, 1.0)


def confidence(p) -> np.ndarray:
    return np.abs(2.0 * np.asarray(p, float) - 1.0)


def entropy(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def ece_prob(p, y, n_bins: int = 15) -> float:
    """ECE with 15 equal-width bins on p_cal (probability of attack vs observed attack rate)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean())
                     for i in range(n_bins) if (b == i).any()))


def reliability_by_conf_decile(conf, correct) -> list[dict]:
    """Pseudo-label error rate per conf decile (quantile bins, low conf first) — SPEC §6 Phase 2."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    if len(conf) == 0:
        return []
    order = np.argsort(conf, kind="stable")
    rows = []
    for i, idx in enumerate(np.array_split(order, 10)):
        if len(idx):
            rows.append({"decile": i, "conf_lo": float(conf[idx].min()), "conf_hi": float(conf[idx].max()),
                         "n": int(len(idx)), "err": float(1.0 - correct[idx].mean())})
    return rows
