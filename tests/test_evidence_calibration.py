"""SPEC §6 Phase 2 tests: temperature lowers NLL, Mahalanobis matches NumPy, n(x) ∈ [0, 1]."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import mahalanobis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft import calibration as cal  # noqa: E402
from ueft.evidence import MahalanobisNovelty, branch_disagreement  # noqa: E402
from ueft.prototypes import l2n  # noqa: E402


def test_temperature_lowers_nll():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.5).astype(int)
    true_logit = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 1.5, 5000)
    z = 6.0 * true_logit                      # over-confident scores
    T = cal.fit_temperature(z, y)
    assert 0.05 <= T <= 20 and T > 2
    assert cal.nll(z, y, T) < cal.nll(z, y, 1.0)
    # huge logits stay finite
    assert np.isfinite(cal.nll(np.array([1e6, -1e6]), np.array([0, 1]), 1.0))


def test_entropy_confidence_ece():
    p = np.array([0.0, 0.5, 1.0, 0.9])
    assert np.allclose(cal.confidence(p), [1, 0, 1, 0.8])
    H = cal.entropy(p)
    assert H.max() <= np.log(2) + 1e-12 and abs(H[1] - np.log(2)) < 1e-12 and H[0] < 1e-9
    assert cal.ece_prob(np.full(100, 0.3), np.r_[np.ones(30), np.zeros(70)]) < 1e-12
    rows = cal.reliability_by_conf_decile(np.linspace(0, 1, 100), np.linspace(0, 1, 100) > 0.5)
    assert len(rows) == 10 and rows[0]["err"] == 1.0 and rows[-1]["err"] == 0.0


def test_mahalanobis_matches_numpy_reference():
    rng = np.random.default_rng(1)
    cents = l2n(rng.normal(size=(3, 8)))
    anchor = l2n(np.repeat(cents, 400, axis=0) + 0.1 * rng.normal(size=(1200, 8)))
    nov = MahalanobisNovelty(anchor, cents)
    x = l2n(rng.normal(size=(50, 8)))
    d, k = nov.distance(x)
    for i in range(len(x)):
        ref = mahalanobis(x[i], cents[k[i]], nov.prec[k[i]])
        assert abs(d[i] - ref) < 1e-8
    assert np.array_equal(k, (x @ cents.T).argmax(1))
    n = nov.novelty(d)
    assert n.min() >= 0 and n.max() <= 1
    # far-away points are more novel than anchor points
    assert nov.novelty(nov.distance(x)[0]).mean() > nov.novelty(nov.distance(anchor[:50])[0]).mean()
    # K = 1: single anchor cloud
    nov1 = MahalanobisNovelty(anchor, l2n(anchor.mean(0, keepdims=True)))
    assert 0 <= nov1.novelty(nov1.distance(x)[0]).min() <= 1


def test_branch_disagreement():
    d, c = branch_disagreement(np.array([5.0, -5.0, 0.1]), np.array([4.0, 5.0, 0.2]))
    assert np.all((d >= 0) & (d <= 1)) and c.tolist() == [False, True, False] and d[1] > 0.9


def test_classwise_temperature():
    """Deviation `--calib classwise`: sign-preserving, continuous at 0, beats single T on asymmetric z."""
    rng = np.random.default_rng(2)
    y = (rng.random(6000) < 0.5).astype(int)
    lg = np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1.5, 6000)
    z = np.where(lg > 0, 300.0 * lg, 2.0 * lg)       # unbounded attack side, bounded normal side
    T_n, T_a = cal.fit_temperature_classwise(z, y)
    assert T_a > 20 and T_n < T_a
    p = cal.p_cal_classwise(z, T_n, T_a)
    assert np.array_equal(p > 0.5, z > 0)
    assert cal.p_cal_classwise(np.array([0.0]), T_n, T_a)[0] == 0.5
    o = np.argsort(z)
    assert np.all(np.diff(p[o]) >= 0)
    assert cal.nll_classwise(z, y, T_n, T_a) < cal.nll(z, y, cal.fit_temperature(z, y))
