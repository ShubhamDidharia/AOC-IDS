"""C5: PSI drift monitor in encoder space (SPEC §4.5).

Per round t:
  1. Reference bins: per latent dim j, 10 quantile bins from the X0-normal embeddings under the
     CURRENT model (reference and batch share the model, so PSI measures data shift).
  2. PSI_j = Σ_i (c_i − r_i) ln(c_i / r_i), proportions floored at ε = 1e-4; PSI = mean_j PSI_j.
  3. Only predicted-normal samples of B_t are used.
  4. PSI_frozen uses the X0-normal proportions; PSI_ema uses proportions updated as an EMA (β = 0.2)
     from each round's ACCEPTED normals.
  5. D_t = rolling mean over the last 3 PSI_ema values → triage. PSI_frozen is logged only.

Implementation notes (spec silent): the EMA proportions are kept per (dim, bin) and re-applied to the
current round's edges (the bins move with the model; their quantile definition does not). A round with
no predicted normals gives PSI = NaN and is left out of the rolling mean.

DEVIATION (user decision 2026-12-06, `--psi_ref pred_normal`; default `all_x0n` = SPEC): the reference
(bins + frozen proportions) uses only the X0 normals the current model predicts as normal, so both sides
of the PSI are the same subset. With all X0 normals, PSI on an UNSHIFTED stream was 0.16-0.39 (and 1.37
on S1), which blocked every Accept; with the matched subset it is 0.012-0.013 (results/PROGRESS.md).

DEVIATION (user request 2026-12-06, `--drift_scope both`; default `pred_normal` = SPEC): a second channel
runs the same PSI on the WHOLE batch against all X0 embeddings, with an EMA reference that absorbs every
batch (not only accepted normals). D_t = max(D_t predicted-normal, D_t whole-batch). Reason: a new benign
mode that the model labels 100 % attack never appears among predicted normals, so step 3 cannot see it
(S1: domain_u rows predicted attack 100 %, D_t flat at ≈0.02). Whole-batch PSI on S1 measured 0.004
before injection and 0.089 at injection, decaying to 0.013 as the EMA absorbs it.

DEVIATION (run 3, 2026-12-07, `--psi_absorb pred_normal`; default `accepted` = SPEC step 4): the EMA reference
absorbs ALL of the batch's predicted normals, i.e. the same population step() compares against it. With only
accepted normals the reference is a biased sample (Accept excludes the novel / low-confidence tail that
Quarantine takes), so PSI_ema grows on an UNSHIFTED stream; once drift_hi blocks Accept, nothing is absorbed
and the gate locks shut for good. Measured with the probe head (UNSW A5, seed 5009, tuning/results):
PSI_frozen 0.03-0.05 every round, PSI_ema 0.03 -> 0.19 in 5 rounds, Accept 86 % -> 0 % from round 6 to the
end. Safety is unchanged: D_t only routes to Review, and the anchor reservoir (which moves the prototypes)
still takes only gated, confident, non-novel accepted normals.
"""
from __future__ import annotations

from collections import deque

import numpy as np

N_BINS = 10
EPS = 1e-4
BETA = 0.2
WINDOW = 3


def quantile_edges(ref: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Interior edges (dims, n_bins − 1) from per-dim quantiles of the reference."""
    q = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.quantile(np.asarray(ref, float), q, axis=0).T


def proportions(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(dims, n_bins) bin proportions of v under per-dim edges."""
    v = np.asarray(v, float)
    d, nb = edges.shape[0], edges.shape[1] + 1
    out = np.zeros((d, nb))
    if len(v) == 0:
        return out
    for j in range(d):
        idx = np.searchsorted(edges[j], v[:, j], side="right")
        out[j] = np.bincount(idx, minlength=nb) / len(v)
    return out


def psi(cur: np.ndarray, ref: np.ndarray, eps: float = EPS) -> float:
    """Mean over dims of Σ (c − r) ln(c / r), with ε added to both proportions."""
    c, r = np.asarray(cur) + eps, np.asarray(ref) + eps
    return float(np.mean(np.sum((c - r) * np.log(c / r), axis=1)))


class DriftMonitor:
    def __init__(self, beta: float = BETA, window: int = WINDOW, n_bins: int = N_BINS):
        self.beta, self.n_bins = beta, n_bins
        self.ema: np.ndarray | None = None
        self.hist: deque = deque(maxlen=window)
        self.edges: np.ndarray | None = None

    def step(self, x0_normal_v: np.ndarray, batch_pred_normal_v: np.ndarray) -> dict:
        """PSI of this batch's predicted normals vs the frozen and EMA references; updates D_t."""
        self.edges = quantile_edges(x0_normal_v, self.n_bins)
        r_frozen = proportions(x0_normal_v, self.edges)
        if self.ema is None:
            self.ema = r_frozen.copy()
        if len(batch_pred_normal_v) == 0:
            p_f = p_e = float("nan")
        else:
            c = proportions(batch_pred_normal_v, self.edges)
            p_f, p_e = psi(c, r_frozen), psi(c, self.ema)
        if np.isfinite(p_e):
            self.hist.append(p_e)
        d_t = float(np.mean(self.hist)) if self.hist else 0.0
        return {"psi_frozen": p_f, "psi_ema": p_e, "D_t": d_t, "n_pred_normal": int(len(batch_pred_normal_v))}

    def absorb(self, accepted_normal_v: np.ndarray) -> None:
        """EMA update of the reference proportions with this round's accepted normals."""
        if self.edges is None or len(accepted_normal_v) == 0:
            return
        self.ema = (1 - self.beta) * self.ema + self.beta * proportions(accepted_normal_v, self.edges)


class AnchorReservoir:
    """FIFO of accepted normals (raw inputs) with conf ≥ 0.9 and nov_hi = 0, capped (SPEC §4.5)."""

    def __init__(self, cap: int):
        self.cap = int(cap)
        self.x = None

    def add(self, x):
        import torch
        if len(x) == 0:
            return 0
        self.x = x if self.x is None else torch.cat((self.x, x))
        if len(self.x) > self.cap:
            self.x = self.x[len(self.x) - self.cap:]
        return int(len(x))

    def __len__(self):
        return 0 if self.x is None else len(self.x)
