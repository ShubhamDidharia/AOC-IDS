"""SPEC §6 Phase 1 tests: EM recovery, K=1/π=0.5 posterior ≈ legacy, prototype mechanics."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.backbone import AE, BS, LR, TEM, CRCLoss  # noqa: E402
from ueft.head import em_two_gauss, legacy_head, log_odds_attack, posterior_head  # noqa: E402
from ueft.prototypes import Prototypes, embed, l2n, select_k, spherical_kmeans  # noqa: E402


def test_em_recovers_known_parameters():
    rng = np.random.default_rng(0)
    n = 40_000
    is_a = rng.random(n) < 0.3
    s = np.where(is_a, rng.normal(0.2, 0.05, n), rng.normal(0.8, 0.10, n))
    noisy = np.where(rng.random(n) < 0.2, ~is_a, is_a).astype(int)  # init from noisy pseudo-labels
    fit = em_two_gauss(s, noisy)
    for k, v in {"mu_a": 0.2, "sd_a": 0.05, "mu_n": 0.8, "sd_n": 0.10, "pi_a": 0.3, "pi_n": 0.7}.items():
        assert abs(fit[k] - v) < 0.02, (k, fit[k])
    # fixed π stays fixed; sigma floor holds on a degenerate component
    f2 = em_two_gauss(np.r_[np.zeros(100), np.ones(100)], np.r_[np.ones(100), np.zeros(100)], fix_pi=0.5)
    assert f2["pi_a"] == 0.5 and f2["sd_a"] >= 1e-4 and f2["sd_n"] >= 1e-4


def test_em_tied_sigma():
    """--head_var tied (DEVIATION 2026-12-07): one shared σ; recovers equal-variance data and gives a single
    threshold (log-odds monotone in the score) on UNSW-like data where free σ collapses the normal band."""
    rng = np.random.default_rng(1)
    n = 40_000
    is_a = rng.random(n) < 0.4
    s = np.where(is_a, rng.normal(0.6, 0.08, n), rng.normal(0.9, 0.08, n))
    fit = em_two_gauss(s, is_a.astype(int), tied=True)
    assert fit["sd_a"] == fit["sd_n"]
    for k, v in {"mu_a": 0.6, "mu_n": 0.9, "sd_n": 0.08, "pi_a": 0.4}.items():
        assert abs(fit[k] - v) < 0.02, (k, fit[k])
    # UNSW-like: 75 % of normals in a very tight cluster, 25 % in a wide one overlapping attacks
    m = rng.random(n)
    norm_s = np.where(m < 0.75, rng.normal(0.9975, 0.0007, n), rng.normal(0.81, 0.03, n))
    att_s = rng.normal(0.62, 0.12, n)
    s = np.r_[norm_s, att_s]
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    grid = np.linspace(0.3, 1.0, 701)
    lo = log_odds_attack(grid, em_two_gauss(s, y, tied=True))
    assert np.all(np.diff(lo) <= 1e-9)                                 # higher score -> more normal
    fpr = lambda f: float((log_odds_attack(norm_s, f) > 0).mean())     # noqa: E731
    assert fpr(em_two_gauss(s, y, tied=True)) < fpr(em_two_gauss(s, y))


def test_log_odds_matches_density_ratio():
    fit = {"mu_a": 0.3, "sd_a": 0.1, "pi_a": 0.5, "mu_n": 0.9, "sd_n": 0.05, "pi_n": 0.5}
    s = np.linspace(0, 1, 101)
    pa = np.exp(-0.5 * ((s - 0.3) / 0.1) ** 2) / 0.1
    pn = np.exp(-0.5 * ((s - 0.9) / 0.05) ** 2) / 0.05
    assert np.array_equal(log_odds_attack(s, fit) > 0, pa > pn)


def test_select_k_and_prototype_mechanics():
    rng = np.random.default_rng(1)
    centres = l2n(rng.normal(size=(4, 16)))
    v = l2n(np.repeat(centres, 500, axis=0) + 0.05 * rng.normal(size=(2000, 16)))
    k, scores, c = select_k(v, seed=0)
    assert k == 4 and scores[1] == 0.0 and scores[4] > 0.1
    assert np.allclose(np.linalg.norm(c, axis=1), 1)
    # no structure -> K = 1 (silhouette ≤ 0.10)
    noise = l2n(rng.normal(size=(2000, 16)))
    assert select_k(noise, seed=0)[0] == 1
    # K=1 prototype = direction of the legacy mean anchor
    c1 = spherical_kmeans(v, 1, 0)[0]
    assert np.allclose(c1, l2n(v.mean(0, keepdims=True))[0])
    # EMA update keeps unit norm and K
    p = Prototypes(k={"en": 4, "de": 4}, cents={"en": c, "de": c}, seed=0, ema=0.3)
    p.update({"en": v, "de": v})
    assert p.cents["en"].shape == (4, 16)
    assert np.allclose(np.linalg.norm(p.cents["en"], axis=1), 1)


@pytest.fixture(scope="module")
def small_model():
    from ueft.data import load_dataset
    torch.manual_seed(0)
    d = load_dataset("nsl")
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(d.x_train), generator=g)
    x0, y0 = d.x_train[idx[:6000]], d.y_train[idx[:6000]]
    xt = d.x_train[idx[6000:10000]]
    model = AE(x0.shape[1])
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    crit = CRCLoss("cpu", TEM)
    model.train()
    for _ in range(3):
        for xb, yb in DataLoader(TensorDataset(x0, y0), batch_size=BS, shuffle=True):
            opt.zero_grad()
            f, r = model(xb)
            (crit(f, yb) + crit(r, yb)).backward()
            opt.step()
    return model, x0, y0, xt


def test_k1_posterior_fixed_pi_matches_legacy(small_model):
    """SPEC §6 Phase 1: K=1 + posterior + π=0.5 agrees with legacy density decisions on ≥ 99%."""
    model, x0, y0, xt = small_model
    with torch.no_grad():
        xn = x0[y0 == 0]
        nt = torch.mean(F.normalize(model(xn)[0], p=2, dim=1), dim=0)
        nrt = torch.mean(F.normalize(model(xn)[1], p=2, dim=1), dim=0)
    leg = legacy_head(nt, nrt, x0, y0, xt, model)
    protos = Prototypes.init(embed(model, xn), seed=0, mode="1", ema=1.0)
    post = posterior_head(protos, model, x0, y0, xt, fix_pi=0.5)
    for b in ("en", "de"):
        agree = (leg[f"pred_{b}"] == post[f"pred_{b}"]).mean()
        assert agree >= 0.99, (b, agree)


def test_probe_target_recall_and_logging():
    """--decision probe: X0 attack recall at the threshold equals target_recall; 0 = the probe's own threshold;
    warm start reuses the models; round logs drop the weight vectors."""
    from ueft.head import branch_logit, fit_probe, loggable_fits
    rng = np.random.default_rng(3)
    n, d = 4000, 8
    y = (rng.random(n) < 0.45).astype(int)
    v = {b: l2n(rng.normal(size=(n, d)) + np.outer(y, np.ones(d)) * (0.8 if b == "en" else 0.5)) for b in ("en", "de")}
    for r in (0.95, 0.98):
        fits, models = fit_probe(v, y, target_recall=r)
        z = (branch_logit(None, v["en"], fits["en"]) + branch_logit(None, v["de"], fits["de"])) / 2
        assert abs((z[y == 1] > 0).mean() - r) < 0.005 and abs(fits["en"]["x0_recall"] - r) < 0.005
        assert fits["en"]["x0_fpr"] == fits["de"]["x0_fpr"] and fits["en"]["offset"] == fits["de"]["offset"]
    ff, _ = fit_probe(v, y, target_recall=0.95, target_fpr=0.02)          # FPR budget wins
    zf = (branch_logit(None, v["en"], ff["en"]) + branch_logit(None, v["de"], ff["de"])) / 2
    assert abs((zf[y == 0] > 0).mean() - 0.02) < 0.003 and abs(ff["en"]["x0_fpr"] - 0.02) < 0.003
    f0, m0 = fit_probe(v, y, target_recall=0.0)
    assert f0["en"]["offset"] == 0.0
    f1, m1 = fit_probe(v, y, target_recall=0.0, models=m0)
    assert m1["en"] is m0["en"]                                   # warm start: same estimator object
    lf = loggable_fits(f1)
    assert "w" not in lf["en"] and "c" not in lf["en"] and lf["en"]["kind"] == "probe"


def test_probe_threshold_on_separate_rows():
    """--probe_data pool: the probe may be fit on X0 + pseudo-labels, but the FPR budget is set on X0's TRUE normals."""
    from ueft.head import branch_logit, fit_probe
    rng = np.random.default_rng(4)
    n, d = 3000, 8
    y = (rng.random(n) < 0.4).astype(int)
    v = {b: l2n(rng.normal(size=(n, d)) + np.outer(y, np.ones(d)) * 0.7) for b in ("en", "de")}
    vt = {b: x[:1000] for b, x in v.items()}
    fits, _ = fit_probe(v, y, target_fpr=0.02, thr=(vt, y[:1000]))
    z = (branch_logit(None, vt["en"], fits["en"]) + branch_logit(None, vt["de"], fits["de"])) / 2
    assert abs((z[y[:1000] == 0] > 0).mean() - 0.02) < 0.004 and abs(fits["en"]["x0_fpr"] - 0.02) < 0.004


def test_hybrid_fusion_threshold_on_x0():
    """--hybrid lgb: the fused threshold meets the X0-normal FPR budget on X0's out-of-fold tree scores."""
    from ueft.head import TreeExpert, fuse_hybrid
    rng = np.random.default_rng(0)
    n = 4000
    y0 = (rng.random(n) < 0.6).astype(int)
    x0 = rng.normal(size=(n, 8)).astype(np.float32) + y0[:, None] * 0.8
    tree = TreeExpert(torch.from_numpy(x0), torch.from_numpy(y0), seed=1)
    assert tree.oof.shape == (n,) and np.isfinite(tree.oof).all()
    z0p = x0[:, 0] * 2.0 - 1.0                                   # a stand-in probe log-odds
    out = fuse_hybrid({"z": z0p}, z0p, tree.oof, y0, tree.oof, target_fpr=0.05)
    fpr = float(out["pred"].numpy()[y0 == 0].mean())
    assert abs(fpr - 0.05) < 0.01 and np.array_equal(out["z_probe"], z0p)
    assert np.allclose(out["p_attack"], 1 / (1 + np.exp(-out["z"])))
