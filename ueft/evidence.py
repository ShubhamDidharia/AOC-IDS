"""C2: evidence vector S(x) = [s_G, Δ_ED, d_M] (SPEC §4.2).

* s_G  = z(x), the fused log-likelihood ratio from the head (attack vs normal).
* Δ_ED = |σ(logit_en) − σ(logit_de)|, plus branch_conflict = sign(logit_en) ≠ sign(logit_de).
* d_M  = Mahalanobis distance of the (L2-normalised) encoder embedding to its nearest prototype k*,
         using that cluster's Ledoit–Wolf covariance, refit each round on the anchor pool.
         n(x) = empirical CDF of d_M over the anchor pool, in [0, 1].
With K = 1 the single cluster is the whole anchor cloud.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.covariance import LedoitWolf

MIN_CLUSTER = 10   # clusters smaller than this use the pooled anchor covariance


def branch_disagreement(logit_en, logit_de) -> tuple[np.ndarray, np.ndarray]:
    d = np.abs(expit(np.asarray(logit_en, float)) - expit(np.asarray(logit_de, float)))
    conflict = np.sign(logit_en) != np.sign(logit_de)
    return d, conflict


class MahalanobisNovelty:
    """Per-prototype Mahalanobis with Ledoit–Wolf shrinkage, fit on the anchor pool (§4.2)."""

    def __init__(self, anchor_v: np.ndarray, cents: np.ndarray):
        self.cents = np.asarray(cents, float)
        lab = (anchor_v @ self.cents.T).argmax(axis=1)
        pooled = LedoitWolf().fit(anchor_v - self.cents[lab])
        self.prec = []
        for k in range(len(self.cents)):
            m = lab == k
            if m.sum() >= MIN_CLUSTER:
                self.prec.append(LedoitWolf().fit(anchor_v[m] - self.cents[k]).precision_)
            else:
                self.prec.append(pooled.precision_)
        self.ref = np.sort(self.distance(anchor_v)[0])

    def distance(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(d_M, k*) for rows of v. Centre = the prototype μ_k*; covariance = cluster k*."""
        v = np.asarray(v, float)
        k = (v @ self.cents.T).argmax(axis=1)
        d = np.empty(len(v))
        for j in np.unique(k):
            m = k == j
            diff = v[m] - self.cents[j]
            d[m] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, self.prec[j], diff), 0.0))
        return d, k

    def novelty(self, d: np.ndarray) -> np.ndarray:
        """n(x) = fraction of anchor-pool distances ≤ d(x)."""
        return np.searchsorted(self.ref, d, side="right") / len(self.ref)


def evidence_vector(out: dict, nov: MahalanobisNovelty) -> dict:
    """S(x) for a scored batch (`out` from head.apply_posterior)."""
    d_ed, conflict = branch_disagreement(out["logit_en"], out["logit_de"])
    d_m, _ = nov.distance(out["v_en"])
    return {"s_G": out["z"], "d_ED": d_ed, "branch_conflict": conflict, "d_M": d_m, "n": nov.novelty(d_m)}
