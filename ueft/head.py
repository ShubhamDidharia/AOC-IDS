"""Decision head.

Legacy mode = utils.evaluate (SPEC §2 G3/G4): Nelder-Mead fit of a 0.5/0.5 two-Gaussian mixture
on cosine-to-anchor scores, density comparison, raw-difference vote between branches.
The arithmetic below mirrors utils.evaluate operation-for-operation (including separate forward
passes and the sorted score arrays) so predictions are bit-identical. Extra scores are returned
for logging/metrics only; they never change the prediction.

Posterior mode (C1, SPEC §4.1): score s_b = max_k cos(v_b, mu_k) against multi-prototype anchors,
2-component 1-D Gaussian mixture with a FREE mixing weight fit by EM on the training-pool scores,
decision by posterior; branches fused as z = (logit_en + logit_de) / 2, prediction z > 0.
All mixture maths in log space.

Probe decision (`--decision probe`, DEVIATION from §4.1, user decision 2026-12-07, results/PROGRESS.md):
the 1-D mixture is replaced by a logistic probe per branch on the L2-normalised embedding v_b, fit every
round on X0 (true labels) under the current model. Why: the cosine scores of normal traffic form a very
narrow spike with a long tail, attack scores spread widely, so every 1-D Gaussian fit put the boundary
either just under the spike (AOC-IDS: stream FPR ~25 %; free-π EM on UNSW: test FPR ~50 %) or near the
midpoint (shared σ: recall collapse). The probe threshold is shifted so that the X0 attack recall equals
`target_recall` (detection-first operating point; 0 = the probe's own p > 0.5). Same outputs as the
mixture head (logit_en/de, z, mode tags for d_M), so evidence, calibration, triage and XAI are unchanged.
"""
from __future__ import annotations

import numpy as np
import scipy.optimize as opt
import torch
import torch.distributions as dist
import torch.nn.functional as F
from scipy.special import logsumexp
from scipy.stats import norm


# --- copied verbatim from utils.py -------------------------------------------------------------
def gaussian_pdf(x, mu, sigma):
    sigma = max(abs(float(sigma)), np.finfo(np.float64).eps)
    return (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def log_likelihood(params, data):
    mu1, sigma1, mu2, sigma2 = params
    pdf1 = gaussian_pdf(data, mu1, sigma1)
    pdf2 = gaussian_pdf(data, mu2, sigma2)
    return -np.sum(np.log(0.5 * pdf1 + 0.5 * pdf2))


def make_normal(mu, sigma, reference):
    scale = max(abs(float(sigma)), 1e-6)
    return dist.Normal(
        reference.new_tensor(float(mu)),
        reference.new_tensor(scale),
    )
# -----------------------------------------------------------------------------------------------


def _legacy_branch(out_idx, anchor, model, x_train, x_train_normal, x_train_abnormal, x_test):
    """One branch of utils.evaluate. Returns (pred int32 np, raw diff float32 np, log pdf attack, log pdf normal, cos, fit)."""
    train_v = F.normalize(model(x_train)[out_idx], p=2, dim=1)
    train_v_n = F.normalize(model(x_train_normal)[out_idx], p=2, dim=1)
    train_v_a = F.normalize(model(x_train_abnormal)[out_idx], p=2, dim=1)
    test_v = F.normalize(model(x_test)[out_idx], p=2, dim=1)
    a = anchor.reshape([-1, anchor.shape[0]])

    values_all, _ = torch.sort(F.cosine_similarity(train_v, a, dim=1))
    values_n, _ = torch.sort(F.cosine_similarity(train_v_n, a, dim=1))
    values_a, _ = torch.sort(F.cosine_similarity(train_v_a, a, dim=1))
    values_all = values_all.cpu().detach().numpy()
    values_test = F.cosine_similarity(test_v, a, dim=1)

    mu_n0 = np.mean(values_n.cpu().detach().numpy())
    sd_n0 = np.std(values_n.cpu().detach().numpy())
    mu_a0 = np.mean(values_a.cpu().detach().numpy())
    sd_a0 = np.std(values_a.cpu().detach().numpy())
    init = np.array([mu_n0, sd_n0, mu_a0, sd_a0])
    res = opt.minimize(log_likelihood, init, args=(values_all,), method='Nelder-Mead')
    m1, s1, m2, s2 = res.x
    if m1 > m2:
        g_norm = make_normal(m1, s1, values_test)
        g_att = make_normal(m2, s2, values_test)
    else:
        g_att = make_normal(m1, s1, values_test)
        g_norm = make_normal(m2, s2, values_test)

    lp_n = g_norm.log_prob(values_test)
    lp_a = g_att.log_prob(values_test)
    pdf_n = lp_n.exp()
    pdf_a = lp_a.exp()
    pred = (pdf_a > pdf_n).cpu().numpy().astype("int32")
    raw = (torch.abs(pdf_a - pdf_n)).cpu().detach().numpy().astype("float32")
    fit = {"mu_n": float(g_norm.loc), "sd_n": float(g_norm.scale),
           "mu_a": float(g_att.loc), "sd_a": float(g_att.scale)}
    return pred, raw, lp_a.cpu().numpy(), lp_n.cpu().numpy(), values_test.cpu().numpy(), fit


@torch.no_grad()
def legacy_head(normal_temp, normal_recon_temp, x_train, y_train, x_test, model) -> dict:
    """Predict x_test like utils.evaluate(..., y_test=0) and return extra scores.

    Keys: pred (torch int32, cpu) - identical to utils.evaluate;
          pred_en, pred_de, raw_en, raw_de (np);
          s_G (log pdf_a - log pdf_n of the winning branch; SPEC §4.2 legacy);
          conf_raw (raw |pdf_a - pdf_n| of the winning branch); fits.
    """
    was_training = model.training
    model.eval()
    x_train_normal = x_train[(y_train == 0).squeeze()]
    x_train_abnormal = x_train[(y_train == 1).squeeze()]

    pe, re_, lpa_e, lpn_e, sc_e, fit_e = _legacy_branch(0, normal_temp, model, x_train, x_train_normal, x_train_abnormal, x_test)
    pd_, rd, lpa_d, lpn_d, sc_d, fit_d = _legacy_branch(1, normal_recon_temp, model, x_train, x_train_normal, x_train_abnormal, x_test)

    use_en = torch.from_numpy(re_) > torch.from_numpy(rd)
    pred = torch.where(use_en, torch.from_numpy(pe), torch.from_numpy(pd_))
    use_en_np = use_en.numpy()
    s_G = np.where(use_en_np, lpa_e - lpn_e, lpa_d - lpn_d)
    conf_raw = np.where(use_en_np, re_, rd)

    if was_training:
        model.train()
    return {
        "pred": pred, "pred_en": pe, "pred_de": pd_, "raw_en": re_, "raw_de": rd,
        "cos_en": sc_e, "cos_de": sc_d, "s_G": s_G, "conf_raw": conf_raw,
        "fits": {"en": fit_e, "de": fit_d},
    }


# ============================== posterior mode (C1) ===========================================
SIGMA_FLOOR = 1e-4


def em_two_gauss(s, init_labels, max_iter: int = 200, tol: float = 1e-6, floor: float = SIGMA_FLOOR,
                 fix_pi: float | None = None, tied: bool = False) -> dict:
    """EM for a 2-component 1-D Gaussian mixture (SPEC §4.1).

    Initialised from the pseudo-label split (as G3). `fix_pi` fixes pi_attack (0.5 reproduces the
    legacy equal-weight model; used in tests). The normal component is the one with the larger mean.

    `tied=True` is a DEVIATION (user decision 2026-12-07, results/PROGRESS.md): one σ shared by both
    components (pooled M-step). On UNSW the normal scores are bimodal; with a σ per component, free-π EM
    converged to a normal component ~0.0007 wide and labelled the other ~25 % of normals as attacks
    (A1/A3/A5 UNSW test FPR 50-64 %). A shared σ gives a single threshold on the score.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    a = np.asarray(init_labels).ravel() == 1
    if a.all() or (~a).all():  # degenerate split: fall back to a median split
        a = s < np.median(s)
    mu = np.array([s[~a].mean(), s[a].mean()])
    sd = np.maximum(np.array([s[~a].std(), s[a].std()]), floor)
    if tied:   # pooled within-class σ
        sd = np.full(2, max(np.sqrt(((s - np.where(a, mu[1], mu[0])) ** 2).mean()), floor))
    pi = np.array([1 - a.mean(), a.mean()]) if fix_pi is None else np.array([1 - fix_pi, fix_pi])
    prev, n_iter, cur = -np.inf, 0, -np.inf
    for n_iter in range(1, max_iter + 1):
        lp = np.log(np.maximum(pi, 1e-300)) + norm.logpdf(s[:, None], mu, sd)
        ll = logsumexp(lp, axis=1)
        cur = float(ll.mean())
        r = np.exp(lp - ll[:, None])
        nk = r.sum(axis=0) + 1e-12
        mu = (r * s[:, None]).sum(axis=0) / nk
        if tied:
            sd = np.full(2, max(np.sqrt((r * (s[:, None] - mu) ** 2).sum() / len(s)), floor))
        else:
            sd = np.maximum(np.sqrt((r * (s[:, None] - mu) ** 2).sum(axis=0) / nk), floor)
        if fix_pi is None:
            pi = nk / nk.sum()
        if abs(cur - prev) < tol:
            break
        prev = cur
    n, at = (0, 1) if mu[0] >= mu[1] else (1, 0)
    return {"mu_n": float(mu[n]), "sd_n": float(sd[n]), "pi_n": float(pi[n]),
            "mu_a": float(mu[at]), "sd_a": float(sd[at]), "pi_a": float(pi[at]),
            "n_iter": n_iter, "mean_ll": cur}


def log_odds_attack(s, fit: dict) -> np.ndarray:
    """logit_b = log P(a|s) - log P(n|s) = log pi_a N_a - log pi_n N_n (log space)."""
    s = np.asarray(s, dtype=np.float64)
    la = np.log(fit["pi_a"]) + norm.logpdf(s, fit["mu_a"], fit["sd_a"])
    ln = np.log(fit["pi_n"]) + norm.logpdf(s, fit["mu_n"], fit["sd_n"])
    return la - ln


def fit_posterior(protos, model, x_train, y_train, fix_pi: float | None = None, tied: bool = False) -> dict:
    """EM fit per branch on the training-pool scores, initialised from the pseudo-labels (G3)."""
    from .prototypes import assign, embed  # local import avoids a cycle

    v_tr = embed(model, x_train)
    y_tr = y_train.detach().cpu().numpy() if torch.is_tensor(y_train) else np.asarray(y_train)
    return {b: em_two_gauss(assign(v_tr[b], protos.cents[b])[0], y_tr, fix_pi=fix_pi, tied=tied) for b in ("en", "de")}


# ============================== probe decision (run 3) ==========================================
def fit_probe(v0: dict, y0, target_recall: float = 0.0, models: dict | None = None, C: float = 1.0,
              max_iter: int = 300, target_fpr: float = 0.0, thr: tuple | None = None) -> tuple[dict, dict]:
    """Per-branch logistic probe on X0 embeddings (true labels). `models` (previous round) warm-starts lbfgs.

    Returns (fits, models). fits[b] = {"kind": "probe", "w", "c", "offset", ...}: logit_b(v) = v @ w + c, where
    c already includes -offset. Threshold: target_fpr > 0 -> offset = (1 - target_fpr) quantile of the fused X0
    NORMAL logits (FPR budget on X0); else target_recall > 0 -> offset = (1 - target_recall) quantile of the fused
    X0 attack logits; else 0 (the probe's own p > 0.5).
    thr = (v_thr, y_thr): set the threshold on these rows instead of the fit rows (--probe_data pool: the probe is fit
    on X0 + Accept-tier pseudo-labels, the FPR budget is still taken on X0's TRUE normals).
    """
    from sklearn.linear_model import LogisticRegression

    y0 = np.asarray(y0.detach().cpu().numpy() if torch.is_tensor(y0) else y0).astype(int).ravel()
    models = dict(models or {})
    raw = {}
    for b in ("en", "de"):
        m = models.get(b)
        if m is None:
            m = LogisticRegression(C=C, max_iter=max_iter, warm_start=True)
        m.fit(v0[b], y0)
        models[b] = m
        raw[b] = (m.coef_[0].astype(np.float64), float(m.intercept_[0]))
    if thr is not None:
        v0, y0 = thr[0], np.asarray(thr[1].detach().cpu().numpy() if torch.is_tensor(thr[1]) else thr[1]).astype(int).ravel()
    z0 = sum(v0[b] @ raw[b][0] + raw[b][1] for b in ("en", "de")) / 2.0
    if target_fpr and (y0 == 0).any():
        offset = float(np.quantile(z0[y0 == 0], 1.0 - target_fpr))
    elif target_recall and (y0 == 1).any():
        offset = float(np.quantile(z0[y0 == 1], 1.0 - target_recall))
    else:
        offset = 0.0
    zc = z0 - offset
    fits = {b: {"kind": "probe", "w": raw[b][0], "c": raw[b][1] - offset, "offset": offset,
                "target_recall": target_recall, "target_fpr": target_fpr,
                "x0_recall": float((zc[y0 == 1] > 0).mean()) if (y0 == 1).any() else None,
                "x0_fpr": float((zc[y0 == 0] > 0).mean()) if (y0 == 0).any() else None} for b in ("en", "de")}
    return fits, models


def branch_logit(s, v, fit: dict) -> np.ndarray:
    """Log-odds of one branch: probe (linear in the embedding) or mixture (1-D score)."""
    if fit.get("kind") == "probe":
        return np.asarray(v, dtype=np.float64) @ fit["w"] + fit["c"]
    return log_odds_attack(s, fit)


def loggable_fits(fits: dict) -> dict:
    """Fits for the JSON round log (probe weights are dropped; only the threshold facts are kept)."""
    return {b: {k: v for k, v in f.items() if k not in ("w", "c")} for b, f in fits.items()}


def apply_posterior(protos, fits: dict, model, x) -> dict:
    """Score x with fixed prototypes + fits.

    Keys: pred (torch int32), z (fused log-odds = s_G, SPEC §4.2), logit_en, logit_de,
    p_attack = sigmoid(z) (uncalibrated; C3 adds T), mode_en/mode_de (k*), score_en/score_de,
    v_en (normalised encoder embedding, for d_M), fits.
    """
    from .prototypes import assign, embed

    v = embed(model, x)
    out, logits = {"fits": fits, "v_en": v["en"]}, {}
    for b in ("en", "de"):
        s, k = assign(v[b], protos.cents[b])
        logits[b] = branch_logit(s, v[b], fits[b])
        out[f"score_{b}"], out[f"mode_{b}"], out[f"logit_{b}"] = s, k, logits[b]
        out[f"pred_{b}"] = (logits[b] > 0).astype("int32")
    z = (logits["en"] + logits["de"]) / 2.0
    out["z"] = z
    out["s_G"] = z
    out["p_attack"] = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    out["pred"] = torch.from_numpy((z > 0).astype("int32"))
    return out


def posterior_head(protos, model, x_train, y_train, x_test, fix_pi: float | None = None,
                   tied: bool = False) -> dict:
    """C1 decision head = fit on the training pool, then apply to x_test."""
    return apply_posterior(protos, fit_posterior(protos, model, x_train, y_train, fix_pi, tied), model, x_test)


class TreeExpert:
    """--hybrid lgb (DEVIATION, run 6): a LightGBM classifier on the input features, fit ONCE on X0 (true labels),
    fused with the probe's log-odds (product of experts). The inputs do not change during the stream, so one fit is
    enough. X0's own tree scores are out-of-fold (5-fold), so the X0 FPR budget and the temperature are not set on
    overfit scores. Own seeds; the global RNG is untouched."""

    PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, deterministic=True, force_row_wise=True, verbose=-1,
                  n_jobs=2)

    def __init__(self, x0, y0, seed: int):
        import lightgbm as lgb
        from sklearn.model_selection import StratifiedKFold
        x0 = np.asarray(x0.detach().cpu().numpy() if torch.is_tensor(x0) else x0, dtype=np.float32)
        y0 = np.asarray(y0.detach().cpu().numpy() if torch.is_tensor(y0) else y0).astype(int).ravel()
        self.oof = np.zeros(len(y0))
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(x0, y0)):
            m = lgb.LGBMClassifier(random_state=seed + k, **self.PARAMS).fit(x0[tr], y0[tr])
            self.oof[va] = m.predict(x0[va], raw_score=True)
        self.model = lgb.LGBMClassifier(random_state=seed, **self.PARAMS).fit(x0, y0)

    def score(self, x) -> np.ndarray:
        x = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, dtype=np.float32)
        return np.clip(self.model.predict(x, raw_score=True), -30, 30)


def fuse_hybrid(out: dict, z0_probe: np.ndarray, t0: np.ndarray, y0, t_x: np.ndarray, target_fpr: float) -> dict:
    """Product of experts: r = (z_probe / sd_probe + t / sd_tree) / 2 (each log-odds standardised on X0), then the
    same X0-normal FPR budget as the probe sets the threshold: z = r - quantile(r_X0normal, 1 - target_fpr).
    Replaces z / s_G / p_attack / pred in `out`; branch logits (Δ_ED, conflict) stay the probe's."""
    y0 = np.asarray(y0.detach().cpu().numpy() if torch.is_tensor(y0) else y0).astype(int).ravel()
    sp, st_ = max(float(np.std(z0_probe)), 1e-6), max(float(np.std(t0)), 1e-6)
    r0 = (z0_probe / sp + t0 / st_) / 2.0
    off = float(np.quantile(r0[y0 == 0], 1.0 - target_fpr)) if target_fpr and (y0 == 0).any() else 0.0
    z = (out["z"] / sp + t_x / st_) / 2.0 - off
    out = dict(out)
    out["z_probe"] = out["z"]
    out["z"] = z
    out["s_G"] = z
    out["p_attack"] = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    out["pred"] = torch.from_numpy((z > 0).astype("int32"))
    out["hybrid"] = {"sd_probe": sp, "sd_tree": st_, "offset": off}
    return out
