"""Metrics and JSON logging (SPEC §8). Positive class = attack (1)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _np(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def confusion(y, pred) -> dict:
    y, pred = _np(y).astype(int).ravel(), _np(pred).astype(int).ravel()
    return {
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
    }


def from_counts(tp, fp, tn, fn) -> dict:
    """All count-based metrics, recomputable from the stored confusion counts."""
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"acc": (tp + tn) / n if n else 0.0, "prec": prec, "rec": rec, "f1": f1,
            "fpr": fpr, "tnr": 1.0 - fpr if fp + tn else 0.0}


def fpr_at_tpr(y, score, tpr_target=0.95) -> float:
    """Lowest FPR at which TPR >= target (score: higher = more attack-like)."""
    fpr, tpr, _ = roc_curve(_np(y), _np(score))
    ok = tpr >= tpr_target
    return float(fpr[ok].min()) if ok.any() else 1.0


def ece_confidence(conf, correct, n_bins: int = 15) -> float:
    """Top-label ECE: 15 equal-width bins on the confidence of the predicted class."""
    conf, correct = _np(conf).astype(float), _np(correct).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(conf, correct, n_bins: int = 15) -> list[dict]:
    """The bins behind ece_confidence (logging only; reliability diagram, SPEC §8 plot 4)."""
    conf, correct = _np(conf).astype(float), _np(correct).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return [{"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int((bins == b).sum()),
             "conf": float(conf[bins == b].mean()), "acc": float(correct[bins == b].mean())}
            for b in range(n_bins) if (bins == b).any()]


def minmax(a):
    a = _np(a).astype(float)
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def finite_score(s):
    """Replace ±inf (log-pdf underflow) by finite extremes so ROC is defined."""
    s = _np(s).astype(float).copy()
    fin = np.isfinite(s)
    if fin.any():
        lo, hi = s[fin].min(), s[fin].max()
        s[np.isposinf(s)] = hi + 1.0
        s[np.isneginf(s)] = lo - 1.0
        s[np.isnan(s)] = 0.0
    return s


def final_metrics(y, pred, score, conf, family=None) -> dict:
    """End-of-stream test metrics (SPEC §8). `score` ranks attack-likeness; `conf` is the
    confidence of the predicted class in [0, 1] (A0: min-max-normalised raw difference, §4.3)."""
    y, pred = _np(y).astype(int).ravel(), _np(pred).astype(int).ravel()
    cm = confusion(y, pred)
    out = {**cm, **from_counts(**cm)}
    s = finite_score(score)
    out["auroc"] = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None
    out["fpr_at_95tpr"] = fpr_at_tpr(y, s) if len(np.unique(y)) == 2 else None
    out["ece"] = ece_confidence(conf, pred == y)
    out["reliability"] = reliability_bins(conf, pred == y)
    if family is not None:
        fam = np.asarray(family)
        out["per_family_recall"] = {
            str(f): float((pred[fam == f] == 1).mean()) for f in sorted(set(fam)) if f != "normal"
        }
        # "Seen vs unseen" (§8) cannot be split: the PKDD files carry labels5 only (no attack names).
        # scripts/aggregate.py reports a proxy instead: R2L recall on the S2 family-holdout stream.
    return out


def pseudo_label_metrics(y_true, pred) -> dict:
    """Per-round pseudo-label quality against stream ground truth (logging only, SPEC §2 G1)."""
    cm = confusion(y_true, pred)
    m = from_counts(**cm)
    return {"pl_precision": m["prec"], "pl_recall": m["rec"], "pl_fpr": m["fpr"],
            "pl_acc": m["acc"], "pl_counts": cm}


def git_hash() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
