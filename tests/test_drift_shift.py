"""SPEC §6 Phase 4 tests: PSI, EMA absorption, rolling D_t, anchor reservoir, shift streams."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.drift import AnchorReservoir, DriftMonitor, proportions, psi, quantile_edges  # noqa: E402


def test_psi_basics():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(20000, 4))
    e = quantile_edges(ref)
    r = proportions(ref, e)
    assert e.shape == (4, 9) and np.allclose(r.sum(1), 1) and np.allclose(r, 0.1, atol=1e-3)
    same = proportions(rng.normal(size=(20000, 4)), e)
    shifted = proportions(rng.normal(1.0, 1.0, size=(20000, 4)), e)
    assert psi(same, r) < 0.01 and psi(shifted, r) > 0.25
    # ε keeps empty bins finite
    empty = np.zeros_like(r); empty[:, 0] = 1.0
    assert np.isfinite(psi(empty, r))


def test_ema_absorbs_shift_but_frozen_stays_high():
    """§4.5 step 5: after a permanent shift D_t falls back once absorbed; PSI_frozen stays high."""
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(5000, 3))
    mon = DriftMonitor(beta=0.2, window=3)
    out = [mon.step(ref, rng.normal(size=(1000, 3)))]
    mon.absorb(rng.normal(size=(1000, 3)))
    for _ in range(25):                        # permanent shift, every batch accepted
        b = rng.normal(1.0, 1.0, size=(1000, 3))
        out.append(mon.step(ref, b))
        mon.absorb(b)
    assert out[0]["D_t"] < 0.05
    assert max(o["D_t"] for o in out[1:4]) > 0.25          # rises at injection
    assert out[-1]["D_t"] < 0.05 and out[-1]["psi_frozen"] > 0.25   # absorbed vs frozen
    # rolling window: D_t is the mean of the last 3 PSI_ema values
    assert len(mon.hist) == 3 and abs(out[-1]["D_t"] - np.mean(list(mon.hist))) < 1e-12


def test_absorbing_a_biased_subset_locks_up_but_pred_normal_absorb_does_not():
    """--psi_absorb (DEVIATION 2026-12-07): on an UNSHIFTED stream, absorbing only the 'accepted' core
    (|v| small, tails sent to Quarantine) drives PSI_ema past drift_hi's ramp, and once Accept stops nothing is
    absorbed again; absorbing all predicted normals keeps D_t at sampling noise."""
    rng = np.random.default_rng(4)
    ref = rng.normal(size=(10000, 4))
    for mode, expect_lock in (("accepted", True), ("pred_normal", False)):
        mon, d = DriftMonitor(), []
        locked = False
        for _ in range(20):
            b = rng.normal(size=(900, 4))              # same distribution every round: no drift
            o = mon.step(ref, b)
            d.append(o["D_t"])
            locked = locked or o["D_t"] > 0.10         # drift_hi > 0 -> Accept strength capped
            acc = b[np.abs(b).max(1) < 1.5] if not locked else b[:0]
            mon.absorb(acc if mode == "accepted" else b)
        assert (max(d[5:]) > 0.10) == expect_lock, (mode, d)
        if not expect_lock:
            assert max(d) < 0.05


def test_no_predicted_normals_is_skipped():
    mon = DriftMonitor()
    o = mon.step(np.random.default_rng(2).normal(size=(500, 2)), np.zeros((0, 2)))
    assert np.isnan(o["psi_ema"]) and o["D_t"] == 0.0


def test_anchor_reservoir_fifo_cap():
    r = AnchorReservoir(cap=5)
    r.add(torch.arange(3.0).view(3, 1))
    r.add(torch.arange(3.0, 7.0).view(4, 1))
    assert len(r) == 5 and r.x.view(-1).tolist() == [2, 3, 4, 5, 6]   # oldest dropped first
    assert r.add(torch.zeros(0, 1)) == 0


@pytest.fixture(scope="module")
def nsl():
    from ueft.data import load_dataset
    return load_dataset("nsl")


@pytest.mark.parametrize("kind", ["benign_holdout", "family_holdout"])
def test_shift_streams(nsl, kind):
    from ueft.data import build_shift, mode_mask, split_indices, split_labelled_stream
    seed, limit = 5009, 20000
    x0, xs, y0, ys = split_labelled_stream(nsl.x_train, nsl.y_train, 0.8, seed, limit)
    i0, i_s = split_indices(len(nsl.x_train), 0.8, seed, limit)
    assert torch.equal(nsl.x_train[torch.as_tensor(i_s)], xs)   # index split = tensor split
    x0b, y0b, xsb, ysb, tag = build_shift(kind, nsl, "nsl", x0, y0, xs, ys, i0, i_s, seed)
    if kind == "benign_holdout":
        assert not mode_mask(x0b, y0b, nsl.feature_names, "nsl").any()
        assert np.array_equal(tag, mode_mask(xsb, ysb, nsl.feature_names, "nsl"))
    else:
        assert not (nsl.train_family[i0][(nsl.train_family[i0] != "R2L")] == "R2L").any()
        assert len(x0b) == int((nsl.train_family[i0] != "R2L").sum())
    assert tag.sum() > 0 and not tag[: len(tag) // 2].any()       # injected only in the 2nd half
    # the stream is a permutation of the original stream
    assert len(xsb) == len(xs) and torch.equal(torch.sort(ysb)[0], torch.sort(ys)[0])


def test_whole_batch_channel_sees_mode_hidden_from_predicted_normals():
    """DEVIATION --drift_scope both: a new mode that is never predicted normal still moves D_t."""
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(5000, 3))
    pn, allc = DriftMonitor(), DriftMonitor()
    d = []
    for t in range(12):
        normals = rng.normal(size=(800, 3))
        attacks = rng.normal(3.0, 1.0, size=(800, 3))
        mode = rng.normal(-2.5, 0.5, size=(400 if t >= 4 else 0, 3))   # injected, predicted attack
        a = pn.step(ref, normals)                    # predicted-normal channel never sees `mode`
        pn.absorb(normals)
        batch = np.r_[normals, attacks, mode]
        b = allc.step(np.r_[ref, rng.normal(3.0, 1.0, size=(5000, 3))], batch)
        allc.absorb(batch)
        d.append((a["D_t"], b["D_t"], b["psi_frozen"]))
    assert max(x[0] for x in d) < 0.05                       # spec channel stays flat
    assert d[5][1] > 3 * d[2][1]                             # whole-batch D_t rises at injection
    assert d[-1][1] < 0.5 * max(x[1] for x in d)             # ...and falls back as the EMA absorbs
    assert d[-1][2] > 3 * d[2][2]                            # frozen PSI stays high
