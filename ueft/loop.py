"""Online loop (SPEC §3: one function, flags select behaviour).

Phase 0: legacy behaviour only. The order of every RNG-consuming call mirrors online_training.py
(setup_seed -> split -> DataLoader -> AE init -> training shuffles -> np.random.choice flips), so
A0 predictions are bit-identical to the original script (tests/test_regression.py).

The test set never enters this module's online phase: `online_phase` takes no test arrays and
`final_eval` is called once, after the stream ends (SPEC §0.4).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .backbone import AE, BS, LR, TEM, CRCLoss, setup_seed
from .config import Config
from .data import Dataset, split_labelled_stream
from . import calibration as cal
from .evidence import MahalanobisNovelty, evidence_vector
from .head import apply_posterior, fit_posterior, legacy_head
from .metrics import ece_confidence, final_metrics, minmax, pseudo_label_metrics
from .prototypes import Prototypes, assign, embed, mode_service_table


@dataclass
class OnlineState:
    model: AE
    x0: torch.Tensor            # labelled X0 (device)
    y0: torch.Tensor
    x_pool: torch.Tensor        # accumulated training pool (G6)
    y_pool: torch.Tensor        # training labels (flipped, G5)
    y_det: torch.Tensor         # unflipped labels used to initialise the Gaussians (G5)
    rounds: list = field(default_factory=list)
    round_preds: list = field(default_factory=list)   # per-round stream predictions (tests)
    ckpt_loaded: bool = False
    sec_initial: float = 0.0
    protos: Prototypes | None = None   # C1 (posterior head only)
    proto_info: dict = field(default_factory=dict)
    stream_conf: list = field(default_factory=list)      # C3 logging: conf / correctness on the stream
    stream_correct: list = field(default_factory=list)


def _train(model, optimizer, criterion, loader, n_epochs, device, log=None):
    """Same loop body as online_training.py."""
    model.train()
    for epoch in range(n_epochs):
        if log:
            log(f"epoch = {epoch}")
        for j, data in enumerate(loader, 0):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            features, recon_vec = model(inputs)
            loss = criterion(features, labels) + criterion(recon_vec, labels)
            loss.backward()
            optimizer.step()


def ckpt_path(cfg: Config, seed: int, device) -> Path:
    """ckpt/{dataset}_{seed}_e{epochs}.pt (SPEC §6 Phase 0); non-default split settings get a suffix."""
    name = f"{cfg.dataset}_{seed}_e{cfg.epochs}"
    if cfg.percent != 0.8:
        name += f"_p{cfg.percent}"
    if cfg.scaler != "per_split":
        name += f"_{cfg.scaler}"
    if cfg.shift != "none":
        name += f"_{cfg.shift}"
    name += "_cpu" if torch.device(device).type == "cpu" else ""
    return Path(cfg.ckpt_dir) / f"{name}.pt"


def _rng_state():
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["random"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _x0_normal(st: OnlineState) -> torch.Tensor:
    return st.x0[(st.y0 == 0).squeeze()]


def _predict(cfg: Config, st: OnlineState, x: torch.Tensor) -> tuple[dict, dict]:
    """Run the configured head on x (stream batch or, once, the test set). Returns (out, round_log)."""
    model = st.model
    if cfg.head == "legacy":
        with torch.no_grad():
            x0_normal = _x0_normal(st)
            normal_temp = torch.mean(F.normalize(model(x0_normal)[0], p=2, dim=1), dim=0)
            normal_recon_temp = torch.mean(F.normalize(model(x0_normal)[1], p=2, dim=1), dim=0)
        out = legacy_head(normal_temp, normal_recon_temp, st.x_pool, st.y_det, x, model)
        return out, {"K": 1}
    # posterior head (C1): prototypes follow the current model on the anchor pool (G2)
    v_anchor = embed(model, _x0_normal(st))
    moved = st.protos.update(v_anchor)
    fits = fit_posterior(st.protos, model, st.x_pool, st.y_det)
    out = apply_posterior(st.protos, fits, model, x)
    hist = np.bincount(out["mode_en"], minlength=st.protos.k["en"]).tolist()
    hlog = {"K": dict(st.protos.k), "proto_cos_old_new": moved, "fits": fits, "mode_hist_en": hist}
    if cfg.evidence:   # C2 (SPEC §4.2): logged only until triage (Phase 3) uses it
        nov = MahalanobisNovelty(v_anchor["en"], st.protos.cents["en"])
        out["ev"] = evidence_vector(out, nov)
    if cfg.calibrate:  # C3 (SPEC §4.3): T fit on X0 scores with their true labels
        z0 = apply_posterior(st.protos, fits, model, st.x0)["z"]
        y0 = st.y0.detach().cpu().numpy()
        if cfg.calib == "classwise":   # DEVIATION, see ueft/calibration.py
            T_n, T_a = cal.fit_temperature_classwise(z0, y0)
            T = {"n": T_n, "a": T_a}
            out["p_cal"] = cal.p_cal_classwise(out["z"], T_n, T_a)
            nll_T = cal.nll_classwise(z0, y0, T_n, T_a)
        else:
            T = cal.fit_temperature(z0, y0)
            out["p_cal"] = cal.p_cal(out["z"], T)
            nll_T = cal.nll(z0, y0, T)
        out["T"] = T
        out["conf"] = cal.confidence(out["p_cal"])
        out["H"] = cal.entropy(out["p_cal"])
        hlog.update(T=T, nll_x0_T1=cal.nll(z0, y0, 1.0), nll_x0_T=nll_T)
    return out, hlog


def _signal_log(out: dict, y_true) -> dict:
    """Per-round C2/C3 summaries against stream ground truth (logging only, SPEC §2 G1)."""
    y = np.asarray(y_true.detach().cpu().numpy() if torch.is_tensor(y_true) else y_true).astype(int)
    pred = out["pred"].numpy().astype(int)
    wrong = pred != y
    rec = {}
    if "ev" in out:
        ev = out["ev"]
        c, n = ev["branch_conflict"], ev["n"]
        hi_nov_n = (n >= 0.95) & (pred == 0)
        rec["evidence"] = {
            "d_ED_mean": float(ev["d_ED"].mean()), "conflict_rate": float(c.mean()),
            "err_conflict": float(wrong[c].mean()) if c.any() else None,
            "err_no_conflict": float(wrong[~c].mean()) if (~c).any() else None,
            "n_p50": float(np.median(n)), "n_p95": float(np.quantile(n, 0.95)),
            "frac_predN_nov95": float(hi_nov_n.mean()),
            "err_predN_nov95": float(wrong[hi_nov_n].mean()) if hi_nov_n.any() else None,
            "err_predN_nov_lo": float(wrong[(pred == 0) & ~hi_nov_n].mean()) if ((pred == 0) & ~hi_nov_n).any() else None,
        }
    if "p_cal" in out:
        p = out["p_cal"]
        rec["calib"] = {
            "ece_stream": float(cal.ece_prob(p, y)), "conf_mean": float(out["conf"].mean()),
            "H_mean": float(out["H"].mean()),
            "reliability": cal.reliability_by_conf_decile(out["conf"], ~wrong),
        }
    return rec


def online_phase(cfg: Config, x_train, y_train, seed: int, device, log=print,
                 feature_names: list[str] | None = None) -> OnlineState:
    """Initial training on X0 (cached) + the online stream. Takes the TRAINING file only."""
    vlog = log if cfg.verbose else None
    setup_seed(seed)
    x0, xs, y0, ys = split_labelled_stream(x_train, y_train, cfg.percent, seed, cfg.stream_limit or None)

    train_loader = DataLoader(dataset=TensorDataset(x0, y0), batch_size=BS, shuffle=True)
    model = AE(x_train.shape[1]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    criterion = CRCLoss(device, TEM)

    t0 = time.time()
    path = ckpt_path(cfg, seed, device)
    loaded = False
    if cfg.use_ckpt and path.exists():
        ck = torch.load(path, map_location=device, weights_only=False)
        assert ck["n_x0"] == len(x0), f"checkpoint {path} does not match this split"
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        _set_rng_state(ck["rng"])  # continue the RNG stream exactly as if we had trained
        loaded = True
        log(f"[seed {seed}] loaded initial checkpoint {path}")
    else:
        log(f"[seed {seed}] initial training: {cfg.epochs} epochs on |X0|={len(x0)}")
        _train(model, optimizer, criterion, train_loader, cfg.epochs, device, vlog)
        if cfg.use_ckpt:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": _rng_state(), "n_x0": len(x0), "seed": seed,
                        "config": cfg.to_dict()}, path)
    sec_initial = time.time() - t0

    x0, y0 = x0.to(device), y0.to(device)
    x_pool, x_left, y_pool = x0.clone(), xs.clone().to(device), y0.clone()
    y_left = ys.clone()
    st = OnlineState(model=model, x0=x0, y0=y0, x_pool=x_pool, y_pool=y_pool, y_det=y_pool,
                     ckpt_loaded=loaded, sec_initial=sec_initial)

    if cfg.head == "posterior":
        t_p = time.time()
        v0 = embed(model, _x0_normal(st))
        st.protos = Prototypes.init(v0, seed, cfg.prototypes, cfg.proto_ema)
        _, tag = assign(v0["en"], st.protos.cents["en"])
        st.proto_info = {"K": dict(st.protos.k), "silhouette": st.protos.silhouette,
                         "sec": time.time() - t_p}
        if feature_names is not None:
            st.proto_info["mode_vs_service_en"] = mode_service_table(
                tag, _x0_normal(st).cpu().numpy(), feature_names)
        log(f"[seed {seed}] prototypes: K={st.protos.k} silhouette={st.protos.silhouette}")

    m = cfg.sample_interval
    t = 0
    while len(x_left) > 0:
        t_round = time.time()
        if len(x_left) < m:
            xb, yb = x_left.clone(), y_left.clone()
            x_left, y_left = x_left[:0], y_left[:0]
        else:
            xb, yb = x_left[:m].clone(), y_left[:m].clone()
            x_left, y_left = x_left[m:], y_left[m:]

        # anchors recomputed with the current model, from X0 normals only (G2)
        out, head_log = _predict(cfg, st, xb)
        pred = out["pred"]                                   # torch int32 (cpu)
        st.round_preds.append(pred.clone())

        predicted_labels = torch.as_tensor(pred, device=device, dtype=torch.long)
        st.y_det = torch.cat((st.y_det, predicted_labels))
        pl = pseudo_label_metrics(yb, pred)                  # logging only; measured before flipping
        sig = _signal_log(out, yb)
        if "conf" in out:
            st.stream_conf.append(out["conf"])
            st.stream_correct.append(pred.numpy() == yb.numpy())

        # RandomFlip (G5); always draws from the global RNG exactly like the original
        train_lbl = pred.clone()
        num_zero = int(cfg.flip_percent * train_lbl.shape[0])
        zero_indices = np.random.choice(train_lbl.shape[0], num_zero, replace=False)
        train_lbl[zero_indices] = 1 - train_lbl[zero_indices]

        st.x_pool = torch.cat((st.x_pool.to(device), xb.to(device)))
        st.y_pool = torch.cat((st.y_pool.clone(), torch.as_tensor(train_lbl, device=device, dtype=torch.long)))

        loader = DataLoader(dataset=TensorDataset(st.x_pool, st.y_pool), batch_size=BS, shuffle=True)
        _train(model, optimizer, criterion, loader, cfg.epoch_1, device, vlog)

        rec = {"t": t, "n_stream": int(len(xb)), **pl, "flip_n": num_zero,
               "tier_frac": None, "accept_precision": None, "T": None, **head_log, **sig,
               "D_t": None, "psi_frozen": None, "pool_size": int(len(st.x_pool)),
               "sec": time.time() - t_round}
        st.rounds.append(rec)
        log(f"[seed {seed}] round {t}: n={rec['n_stream']} pl_prec={pl['pl_precision']:.4f} "
            f"pl_fpr={pl['pl_fpr']:.4f} pool={rec['pool_size']} {rec['sec']:.1f}s")
        t += 1
    return st


def final_eval(cfg: Config, st: OnlineState, x_test, y_test, device, family=None) -> tuple[dict, dict]:
    """The single end-of-stream test evaluation (SPEC §0.4, §8)."""
    out, head_log = _predict(cfg, st, x_test.to(device))
    y = np.asarray(y_test.detach().cpu().numpy() if torch.is_tensor(y_test) else y_test).astype(int)
    if cfg.head == "legacy":
        # A0 "confidence" for ECE = min-max-normalised raw density difference (SPEC §4.3)
        score, conf = out["s_G"], minmax(out["conf_raw"])
    elif "p_cal" in out:
        # calibrated posterior; top-label confidence max(p, 1-p) for the ECE comparable with A0
        score, conf = out["p_cal"], np.maximum(out["p_cal"], 1.0 - out["p_cal"])
    else:
        score, conf = out["s_G"], np.maximum(out["p_attack"], 1.0 - out["p_attack"])
    fm = final_metrics(y_test, out["pred"], score, conf, family)
    if cfg.head == "posterior":
        fm["ece_uncal"] = ece_confidence(np.maximum(out["p_attack"], 1.0 - out["p_attack"]),
                                         out["pred"].numpy() == y)
        fm["ece_p_uncal"] = cal.ece_prob(out["p_attack"], y)
    if "p_cal" in out:
        fm["ece_p"] = cal.ece_prob(out["p_cal"], y)   # 15 bins on p_cal (SPEC §4.3)
        fm["T"] = out["T"]
    if "ev" in out:
        fm["evidence"] = _signal_log(out, y).get("evidence")
    if st.stream_conf:  # pooled stream reliability table (SPEC §6 Phase 2 Done-when)
        fm["stream_reliability"] = cal.reliability_by_conf_decile(
            np.concatenate(st.stream_conf), np.concatenate(st.stream_correct))
    fm["head"] = {k: v for k, v in head_log.items() if k != "proto_cos_old_new"}
    return fm, out
