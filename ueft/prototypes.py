"""C1: multi-prototype anchors (SPEC §4.1).

Per branch b ∈ {en, de}: spherical k-means on the L2-normalised anchor-pool embeddings
(anchor pool P_t = X0 normals; the C5 anchor reservoir joins in Phase 4).
K is chosen once per seed after initial training by cosine silhouette; later rounds keep K,
warm-start k-means from the previous centroids and smooth with an EMA (α = --proto_ema).

Randomness: KMeans uses random_state=seed; the silhouette subsample uses its own RandomState
(seed + SIL_OFFSET). The global RNG is never touched, so the RandomFlip stream stays as in A0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

K_CANDIDATES = (1, 2, 4, 6, 8, 12, 16)
SIL_MIN = 0.10          # pick K > 1 only if its silhouette exceeds this (SPEC §4.1 step 2)
SIL_SAMPLE = 10_000     # silhouette computed on ≤ 10k rows
SIL_OFFSET = 101        # documented RNG offset for the silhouette subsample
N_INIT = 5
CHUNK = 8192            # max rows per forward pass (hygiene: bound CPU memory)
BRANCHES = ("en", "de")


def l2n(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def embed(model, x: torch.Tensor) -> dict[str, np.ndarray]:
    """L2-normalised branch outputs v_en, v_de (float64 numpy), in chunks of ≤ 8192 rows."""
    was = model.training
    model.eval()
    en, de = [], []
    for i in range(0, len(x), CHUNK):
        e, d = model(x[i:i + CHUNK])
        en.append(F.normalize(e, p=2, dim=1).cpu().numpy())
        de.append(F.normalize(d, p=2, dim=1).cpu().numpy())
    if was:
        model.train()
    return {"en": np.concatenate(en).astype(np.float64), "de": np.concatenate(de).astype(np.float64)}


def spherical_kmeans(v: np.ndarray, k: int, seed: int, init: np.ndarray | None = None) -> np.ndarray:
    """Unit-norm centroids (k, d). K=1 is the normalised mean (= legacy anchor direction)."""
    if k == 1:
        return l2n(v.mean(axis=0, keepdims=True))
    if init is None:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(v)
    else:
        km = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(v)
    return l2n(km.cluster_centers_)


def select_k(v: np.ndarray, seed: int, candidates=K_CANDIDATES) -> tuple[int, dict, np.ndarray]:
    """Cosine-silhouette K selection (SPEC §4.1 step 2). Returns (K, {K: score}, centroids)."""
    scores, cents = {}, {}
    for k in candidates:
        if k == 1:
            scores[1], cents[1] = 0.0, spherical_kmeans(v, 1, seed)
            continue
        if k >= len(v):
            continue
        c = spherical_kmeans(v, k, seed)
        lab = assign(v, c)[1]
        if len(np.unique(lab)) < 2:
            scores[k] = float("nan")
        else:
            scores[k] = float(silhouette_score(v, lab, metric="cosine",
                                               sample_size=min(SIL_SAMPLE, len(v)),
                                               random_state=seed + SIL_OFFSET))
        cents[k] = c
    multi = {k: s for k, s in scores.items() if k > 1 and np.isfinite(s)}
    best = max(multi, key=multi.get) if multi else 1
    k_star = best if multi and multi[best] > SIL_MIN else 1
    return k_star, scores, cents[k_star]


def assign(v: np.ndarray, cents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """s_b(x) = max_k cos(v, μ_k) and the mode tag k*(x) = argmax_k."""
    sims = v @ cents.T
    return sims.max(axis=1), sims.argmax(axis=1)


@dataclass
class Prototypes:
    """Per-branch prototype state carried across rounds."""
    k: dict = field(default_factory=dict)           # branch -> K
    cents: dict = field(default_factory=dict)       # branch -> (K, d) unit-norm
    silhouette: dict = field(default_factory=dict)  # branch -> {K: score}
    seed: int = 0
    ema: float = 0.3

    @classmethod
    def init(cls, anchor_v: dict, seed: int, mode: str, ema: float) -> "Prototypes":
        p = cls(seed=seed, ema=ema)
        for b in BRANCHES:
            if mode == "auto":
                k, sc, c = select_k(anchor_v[b], seed)
            else:
                k, sc, c = int(mode), {}, None
                c = spherical_kmeans(anchor_v[b], k, seed)
            p.k[b], p.silhouette[b], p.cents[b] = k, sc, c
        return p

    def update(self, anchor_v: dict) -> dict:
        """Warm-start refit on the current anchor pool + EMA (SPEC §4.1 step 3).
        Returns per-branch mean cosine between old and new smoothed centroids (logging)."""
        moved = {}
        for b in BRANCHES:
            old = self.cents[b]
            new = spherical_kmeans(anchor_v[b], self.k[b], self.seed, init=old)
            sm = l2n((1.0 - self.ema) * old + self.ema * new)
            moved[b] = float(np.mean(np.sum(old * sm, axis=1)))
            self.cents[b] = sm
        return moved


def mode_service_table(mode_tag: np.ndarray, x0_normal: np.ndarray, feature_names: list[str], top: int = 3) -> dict:
    """Sanity check (SPEC §6 Phase 1): do encoder modes line up with services of X0 normals?"""
    svc_idx = [i for i, n in enumerate(feature_names) if n.startswith("service_")]
    if not svc_idx:
        return {}
    oh = x0_normal[:, svc_idx]
    names = np.array([feature_names[i][len("service_"):] for i in svc_idx])
    svc = np.where(oh.max(axis=1) > 0.5, names[oh.argmax(axis=1)], "none")
    table = {}
    for k in np.unique(mode_tag):
        m = mode_tag == k
        vals, cnt = np.unique(svc[m], return_counts=True)
        o = np.argsort(-cnt)[:top]
        table[int(k)] = {"n": int(m.sum()), "top_services": {str(vals[i]): int(cnt[i]) for i in o}}
    return {"nmi_mode_vs_service": float(normalized_mutual_info_score(svc, mode_tag)), "modes": table}
