"""SPEC §6 Phase 6 tests: differentiable z matches the head, IG completeness, agreement, surrogate gate."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft import xai  # noqa: E402
from ueft.backbone import AE  # noqa: E402
from ueft.head import apply_posterior, fit_posterior  # noqa: E402
from ueft.prototypes import Prototypes, embed  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    torch.manual_seed(0)
    model = AE(20)
    g = torch.Generator().manual_seed(1)
    x = torch.rand(600, 20, generator=g)
    y = (x[:, 0] > 0.5).long()
    protos = Prototypes.init(embed(model, x[y == 0]), seed=0, mode="2", ema=0.3)   # K = 2: tests the max
    fits = fit_posterior(protos, model, x, y)
    return model, x, y, protos, fits


def test_z_torch_matches_head(toy):
    model, x, y, protos, fits = toy
    z_head = apply_posterior(protos, fits, model, x[:50])["z"]
    with torch.no_grad():
        z_t = xai.z_torch(model, x[:50], protos, fits).numpy()
    assert np.allclose(z_t, z_head, rtol=1e-4, atol=1e-3)


def test_ig_completeness(toy):
    # K = 1 (the frozen A1-A6 setting): with K > 1 the arg-max prototype can switch along the IG path,
    # and the straight-through gradient misses that jump, so completeness is checked where it must hold.
    model, x, y, _, _ = toy
    protos = Prototypes.init(embed(model, x[y == 0]), seed=0, mode="1", ema=0.3)
    fits = fit_posterior(protos, model, x, y)
    base = x[y == 0].mean(0)
    # The untrained toy has a very sharp decoder mixture (sd ~ 2e-4), so z is strongly curved along the
    # path: test that the Riemann-trapezoid IG converges to completeness (runs use 32 steps and log it).
    errs = []
    for steps in (32, 128):
        ig, ok = xai.integrated_gradients(model, x[:40], base, protos, fits, steps=steps)
        assert ig.shape == (40, 20)
        with torch.no_grad():
            d = (xai.z_torch(model, x[:40], protos, fits)
                 - xai.z_torch(model, base.view(1, -1).expand(40, -1), protos, fits)).numpy()
        errs.append(np.median(np.abs(ig.sum(1) - d)))
    assert ok.mean() >= 0.95
    assert errs[1] < errs[0] / 4


def test_agreement_bounds():
    a = np.array([[1.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    assert np.allclose(xai.agreement(a, a), 1.0)
    assert np.allclose(xai.agreement(a, 5 * a), 1.0)                       # scale-free (L1-normalised)
    assert np.allclose(xai.agreement(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])), 0.0)
    assert np.allclose(xai.agreement(-a, a), 1.0)                          # absolute attributions


def test_bad_surrogate_gives_nan(toy, monkeypatch):
    model, x, y, protos, fits = toy
    monkeypatch.setattr(xai, "fit_surrogate", lambda xp, zp, seed: (None, 0.5))
    monkeypatch.setattr(xai, "tree_shap", lambda sur, xx: np.ones((len(xx), xx.shape[1])))
    res = xai.explain(model, protos, fits, x[:5], x[y == 0].mean(0), x, np.zeros(len(x)), seed=0)
    assert np.isnan(res["A"]).all() and res["r2"] == 0.5


def test_surrogate_and_treeshap_additivity():
    rng = np.random.default_rng(0)
    X = rng.random((3000, 5))
    z = 3 * X[:, 0] - 2 * X[:, 1] + 0.1 * rng.normal(size=3000)
    sur, r2 = xai.fit_surrogate(X, z, seed=0)
    assert r2 > 0.9
    contrib = sur.predict(X[:10], pred_contrib=True)
    assert np.allclose(contrib.sum(1), sur.predict(X[:10]), atol=1e-6)     # TreeSHAP is additive
    sh = xai.tree_shap(sur, X[:200])
    assert np.abs(sh[:, :2]).mean() > 5 * np.abs(sh[:, 2:]).mean()        # finds the informative features


def test_z_torch_matches_probe_head(toy):
    """Run-3 probe decision: the differentiable z used by IG equals the head's z."""
    from ueft.head import fit_probe
    model, x, y, protos, _ = toy
    fits, _ = fit_probe(embed(model, x), y, target_recall=0.97)
    z_head = apply_posterior(protos, fits, model, x[:50])["z"]
    with torch.no_grad():
        z_t = xai.z_torch(model, x[:50], protos, fits).numpy()
    assert np.allclose(z_t, z_head, rtol=1e-4, atol=1e-4)
