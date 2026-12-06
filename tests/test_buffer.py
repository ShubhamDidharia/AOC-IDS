"""SPEC §6 Phase 5 tests: stratified reservoir (C6)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.buffer import StratifiedReservoir  # noqa: E402


def _batch(start, n, frac_attack, rng):
    x = torch.arange(start, start + n, dtype=torch.float32).view(-1, 1)
    y = torch.as_tensor((rng.random(n) < frac_attack).astype(int))
    return x, y


def test_identical_to_unbounded_before_cap():
    rng = np.random.default_rng(0)
    r = StratifiedReservoir(cap=1000, seed=1)
    xs, ys = [], []
    for t in range(4):
        x, y = _batch(t * 200, 200, 0.4, rng)
        r.add(x, y)
        xs.append(x); ys.append(y)
    assert torch.equal(r.x, torch.cat(xs)) and torch.equal(r.y, torch.cat(ys))   # same rows, same order
    assert r.evicted == 0


def test_cap_ratio_and_uniformity():
    rng = np.random.default_rng(2)
    cap = 500
    r = StratifiedReservoir(cap=cap, seed=3)
    total = 0
    for t in range(40):
        x, y = _batch(total, 250, 0.3, rng)
        r.add(x, y)
        total += 250
        assert len(r) <= cap
        assert torch.equal(r.y, r.y.long())
    assert len(r) >= cap - 2                                  # full (floor of the two quotas)
    assert abs(float(r.y.float().mean()) - 0.3) < 0.03         # predicted class ratio preserved
    # Algorithm R: kept items are spread over the whole history, not just the newest
    ids = r.x.view(-1).numpy()
    assert ids.min() < total * 0.25 and ids.max() > total * 0.75
    assert abs(np.median(ids) - total / 2) < total * 0.12
    assert r.evicted == total - len(r)


def test_class_mix_shift_rebalances():
    rng = np.random.default_rng(4)
    r = StratifiedReservoir(cap=300, seed=5)
    for t in range(10):
        r.add(*_batch(t * 100, 100, 0.1, rng))
    for t in range(10, 40):
        r.add(*_batch(t * 100, 100, 0.9, rng))
    seen_ratio = r.seen[1] / (r.seen[0] + r.seen[1])
    assert len(r) <= 300 and abs(float(r.y.float().mean()) - seen_ratio) < 0.03


def test_pool_keeps_all_of_x0(monkeypatch):
    """Pool = X0 (always kept, true labels) ∪ reservoir; X0 never evicted."""
    from ueft import loop
    from ueft.config import parse_config

    cfg = parse_config(["--preset", "A3", "--buffer", "reservoir", "--buffer_mult", "1"])

    def fake_predict(cfg_, st_, x):
        k = len(x)
        z = -np.ones(k)
        return ({"pred": torch.zeros(k, dtype=torch.int32), "z": z, "conf": np.full(k, 0.99),
                 "p_cal": np.full(k, 0.01), "H": np.zeros(k), "T": 1.0, "p_attack": np.full(k, 0.01),
                 "v_en": np.zeros((k, 2)),
                 "ev": {"n": np.zeros(k), "d_ED": np.zeros(k), "branch_conflict": np.zeros(k, bool),
                        "s_G": z, "d_M": np.zeros(k)}}, {})

    monkeypatch.setattr(loop, "_predict", fake_predict)
    x0 = torch.full((20, 3), -1.0)
    y0 = torch.cat((torch.zeros(10), torch.ones(10))).long()
    st = loop.OnlineState(model=None, x0=x0, y0=y0, x_pool=x0.clone(), y_pool=y0.clone(), y_det=y0.clone())
    st.buffer = StratifiedReservoir(cap=20, seed=0)
    for r in range(6):
        loop._triage_round(cfg, st, torch.rand(15, 3), torch.zeros(15, dtype=torch.long), "cpu")
    assert len(st.x_pool) == 40 and torch.equal(st.x_pool[:20], x0) and torch.equal(st.y_pool[:20], y0)
