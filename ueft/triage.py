"""C4: fuzzy pseudo-label triage — Accept / Quarantine / Review (SPEC §4.4).

AND = min, OR = max, NOT = 1 − x. ŷ = predicted class (z > 0 → attack).

Accept     = min(conf_hi, 1−drift_hi, 1−dis_hi, 1−agree_lo, (ŷ==normal ? 1−nov_hi : 1))
Quarantine = max(min(conf_med, nov_hi), min(conf_hi, nov_hi, ŷ==normal))
Review     = max(min(conf_hi, drift_hi), min(conf_lo, max(nov_hi, dis_hi)), min(conf_hi, agree_lo))

Routing: tier = argmax(Accept, Quarantine, Review); Accept additionally needs Accept ≥ τ_acc.
Default-deny: every strength < 0.2 → Quarantine. Implementation choices (spec is silent):
  * argmax winner Accept but below τ_acc → Quarantine (default-deny direction);
  * ties are broken conservatively: Review > Quarantine > Accept.
Risk R ranks the Review queue only; it never routes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACCEPT, QUARANTINE, REVIEW = 0, 1, 2
TIER_NAMES = ("accept", "quarantine", "review")


@dataclass
class TriageParams:
    conf_hi_a: float = 0.6     # ✱ grid (§7.3)
    conf_hi_b: float = 0.9
    tau_acc: float = 0.5       # ✱ grid (§7.3)
    deny_floor: float = 0.2
    q_max: int = 2


def ramp(x, a, b):
    return np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)


def tri(x, a, b, c):
    x = np.asarray(x, float)
    return np.clip(np.minimum((x - a) / (b - a), (c - x) / (c - b)), 0.0, 1.0)


def memberships(conf, n, d_ed, conflict, drift: float = 0.0, agree=None,
                p: TriageParams = TriageParams()) -> dict:
    """Fuzzy sets of SPEC §4.4. `drift` is the batch scalar D_t (0 when C5 is off);
    `agree` is A_XAI (None when C7 is off → agree_lo = 0; NaN entries → 0)."""
    conf = np.asarray(conf, float)
    m = {
        "conf_hi": ramp(conf, p.conf_hi_a, p.conf_hi_b),
        "conf_med": tri(conf, 0.3, 0.55, 0.8),
        "conf_lo": 1.0 - ramp(conf, 0.2, 0.5),
        "nov_hi": ramp(n, 0.95, 0.99),
        "dis_hi": np.maximum(ramp(d_ed, 0.3, 0.6), np.asarray(conflict, float)),
        "drift_hi": np.full(conf.shape, float(ramp(drift, 0.10, 0.25))),
    }
    if agree is None:
        m["agree_lo"] = np.zeros(conf.shape)
    else:
        a = np.asarray(agree, float)
        m["agree_lo"] = np.where(np.isnan(a), 0.0, 1.0 - ramp(np.nan_to_num(a), 0.4, 0.7))
    return m


def rule_strengths(m: dict, pred) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_n = (np.asarray(pred) == 0).astype(float)
    accept = np.minimum.reduce([
        m["conf_hi"], 1 - m["drift_hi"], 1 - m["dis_hi"], 1 - m["agree_lo"],
        np.where(is_n == 1, 1 - m["nov_hi"], 1.0),
    ])
    quarantine = np.maximum(np.minimum(m["conf_med"], m["nov_hi"]),
                            np.minimum.reduce([m["conf_hi"], m["nov_hi"], is_n]))
    review = np.maximum.reduce([
        np.minimum(m["conf_hi"], m["drift_hi"]),
        np.minimum(m["conf_lo"], np.maximum(m["nov_hi"], m["dis_hi"])),
        np.minimum(m["conf_hi"], m["agree_lo"]),
    ])
    return accept, quarantine, review


def route(accept, quarantine, review, p: TriageParams = TriageParams()) -> np.ndarray:
    """Tier per sample (ACCEPT / QUARANTINE / REVIEW)."""
    s = np.stack([review, quarantine, accept], axis=1)        # conservative tie order
    tier = np.array([REVIEW, QUARANTINE, ACCEPT])[s.argmax(axis=1)]
    tier[(tier == ACCEPT) & (accept < p.tau_acc)] = QUARANTINE
    tier[s.max(axis=1) < p.deny_floor] = QUARANTINE           # default-deny
    return tier


def risk(conf, m: dict, use_agree: bool = False) -> np.ndarray:
    """R = 0.4(1−conf) + 0.2 drift_hi + 0.2 nov_hi + 0.2 dis_hi (+0.2 agree_lo, renormalised)."""
    r = (0.4 * (1 - np.asarray(conf, float)) + 0.2 * m["drift_hi"] + 0.2 * m["nov_hi"]
         + 0.2 * m["dis_hi"])
    if use_agree:
        r = (r + 0.2 * m["agree_lo"]) / 1.2
    return r


def triage(conf, n, d_ed, conflict, pred, drift: float = 0.0, agree=None,
           p: TriageParams = TriageParams()) -> dict:
    m = memberships(conf, n, d_ed, conflict, drift, agree, p)
    a, q, r = rule_strengths(m, pred)
    return {"tier": route(a, q, r, p), "accept": a, "quarantine": q, "review": r,
            "risk": risk(conf, m, agree is not None), "m": m}
