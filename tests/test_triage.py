"""SPEC §6 Phase 3 tests: one per rule with hand-built inputs, default-deny, quarantine expiry."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.triage import ACCEPT, QUARANTINE, REVIEW, TriageParams, memberships, ramp, risk, route, rule_strengths, tri, triage  # noqa: E402


def T(conf, n=0.0, d=0.0, c=False, pred=0, drift=0.0, agree=None, p=TriageParams()):
    arr = lambda v: np.array([v], dtype=float)  # noqa: E731
    out = triage(arr(conf), arr(n), arr(d), np.array([c]), np.array([pred]), drift,
                 None if agree is None else arr(agree), p)
    return int(out["tier"][0]), out


def test_helpers():
    assert ramp(0.75, 0.6, 0.9) == 0.5 and ramp(0.1, 0.6, 0.9) == 0 and ramp(1.0, 0.6, 0.9) == 1
    assert tri(0.55, 0.3, 0.55, 0.8) == 1 and tri(0.3, 0.3, 0.55, 0.8) == 0 and abs(tri(0.425, 0.3, 0.55, 0.8) - 0.5) < 1e-12


def test_accept_rule():
    # confident, close to normal, branches agree -> Accept (both classes)
    assert T(0.98, n=0.5, pred=0)[0] == ACCEPT
    assert T(0.98, n=1.0, pred=1)[0] == ACCEPT          # novelty does not penalise predicted attacks
    # each Accept antecedent can veto it
    assert T(0.98, n=0.5, pred=0, c=True)[1]["accept"][0] == 0           # branch conflict
    assert T(0.98, n=0.5, pred=0, d=0.6)[1]["accept"][0] == 0            # Δ_ED high
    assert T(0.98, n=0.5, pred=0, drift=0.25)[1]["accept"][0] == 0       # drift high
    assert T(0.98, n=0.5, pred=0, agree=0.4)[1]["accept"][0] == 0        # XAI disagreement
    assert T(0.98, n=0.99, pred=0)[1]["accept"][0] == 0                  # novel predicted normal
    assert abs(T(0.75, n=0.5, pred=0)[1]["accept"][0] - 0.5) < 1e-12     # = conf_hi


def test_quarantine_rule():
    # clause 1: medium confidence + novel
    tier, o = T(0.55, n=0.99, pred=1)
    assert o["quarantine"][0] == 1 and tier == QUARANTINE
    # clause 2: confident predicted normal that is novel
    tier, o = T(0.98, n=0.99, pred=0)
    assert o["quarantine"][0] == 1 and tier == QUARANTINE
    assert T(0.98, n=0.99, pred=1)[1]["quarantine"][0] == 0              # clause 2 needs ŷ = normal


def test_review_rule():
    # clause 2: low confidence and (novel or disagreeing)
    assert T(0.05, n=1.0, pred=1)[0] == REVIEW
    assert T(0.05, n=0.2, c=True, pred=0)[0] == REVIEW
    # clause 1: confident but drifted batch
    tier, o = T(0.98, n=0.2, pred=0, drift=0.3)
    assert o["review"][0] == 1 and tier == REVIEW
    # clause 3: confident but XAI disagreement
    tier, o = T(0.98, n=0.2, pred=0, agree=0.1)
    assert o["review"][0] == 1 and tier == REVIEW


def test_default_deny_and_tau():
    # low confidence, nothing else -> all strengths < 0.2 -> Quarantine
    tier, o = T(0.05, n=0.2, pred=0)
    assert max(o["accept"][0], o["quarantine"][0], o["review"][0]) < 0.2 and tier == QUARANTINE
    # Accept wins argmax but is below τ_acc -> Quarantine
    tier, o = T(0.72, n=0.2, pred=0, p=TriageParams(tau_acc=0.5))
    assert 0.2 <= o["accept"][0] < 0.5 and tier == QUARANTINE
    assert T(0.72, n=0.2, pred=0, p=TriageParams(tau_acc=0.3))[0] == ACCEPT
    # ties broken conservatively (Review > Quarantine > Accept)
    assert route(np.array([0.7]), np.array([0.7]), np.array([0.7]))[0] == REVIEW
    assert route(np.array([0.7]), np.array([0.7]), np.array([0.0]))[0] == QUARANTINE


def test_risk_sign():
    m = memberships(np.array([0.95, 0.1]), np.zeros(2), np.zeros(2), np.zeros(2, bool))
    r = risk(np.array([0.95, 0.1]), m)
    assert r[1] > r[0]                     # lower confidence = riskier (fixes the slide's sign)
    m2 = memberships(np.ones(1), np.ones(1), np.ones(1), np.ones(1, bool), drift=1.0)
    assert abs(risk(np.ones(1), m2)[0] - 0.6) < 1e-12


def test_quarantine_expiry_after_qmax(monkeypatch):
    """Items quarantined every round are re-scored q_max times, then dropped; never trained on."""
    from ueft import loop
    from ueft.config import parse_config

    cfg = parse_config(["--preset", "A3", "--q_max", "2"])
    n = 4
    tiers = {"call": 0}

    def fake_predict(cfg_, st_, x):
        k = len(x)
        z = np.zeros(k)
        return ({"pred": torch.zeros(k, dtype=torch.int32), "z": z, "conf": np.full(k, 0.05),
                 "p_cal": np.full(k, 0.5), "H": np.zeros(k), "T": 1.0, "p_attack": np.full(k, 0.5),
                 "ev": {"n": np.zeros(k), "d_ED": np.zeros(k), "branch_conflict": np.zeros(k, bool),
                        "s_G": z, "d_M": np.zeros(k)}}, {})

    monkeypatch.setattr(loop, "_predict", fake_predict)
    x0 = torch.zeros(3, 5)
    st = loop.OnlineState(model=None, x0=x0, y0=torch.zeros(3, dtype=torch.long), x_pool=x0.clone(),
                          y_pool=torch.zeros(3, dtype=torch.long), y_det=torch.zeros(3, dtype=torch.long))
    sizes, dropped, pools = [], [], []
    for r in range(4):
        xb, yb = torch.rand(n, 5), torch.zeros(n, dtype=torch.long)
        _, _, tl = loop._triage_round(cfg, st, xb, yb, "cpu")
        sizes.append(tl["quarantine_size"]); dropped.append(tl["quarantine_dropped"])
        pools.append(len(st.x_pool))
        tiers["call"] += 1
    # round 0: 4 in; round 1: 4 re-scored once + 4 new; round 2: first 4 hit q_max=2 and drop
    assert sizes == [4, 8, 8, 8] and dropped == [0, 0, 4, 4]
    assert pools == [3, 3, 3, 3]           # nothing quarantined ever reaches the training pool
