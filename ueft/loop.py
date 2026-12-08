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
from .data import Dataset, build_shift, split_indices, split_labelled_stream
from . import xai as xai_mod
from .buffer import StratifiedReservoir
from .drift import AnchorReservoir, DriftMonitor
from . import calibration as cal
from .evidence import MahalanobisNovelty, evidence_vector
from .head import TreeExpert, apply_posterior, fit_posterior, fit_probe, fuse_hybrid, legacy_head, loggable_fits
from .metrics import confusion, ece_confidence, final_metrics, from_counts, minmax, pseudo_label_metrics
from .prototypes import Prototypes, assign, embed, mode_service_table
from .triage import ACCEPT, QUARANTINE, REVIEW, TriageParams, triage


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
    probe_models: dict | None = None   # --decision probe: per-branch logistic models (warm start)
    tree: object = None                # --hybrid lgb: TreeExpert fit once on X0 (head.py)
    proto_info: dict = field(default_factory=dict)
    stream_conf: list = field(default_factory=list)      # C3 logging: conf / correctness on the stream
    stream_correct: list = field(default_factory=list)
    # C4 queues (SPEC §4.4). q_y / review_y hold stream ground truth for LOGGING only.
    q_x: torch.Tensor | None = None
    q_y: np.ndarray | None = None
    q_count: np.ndarray | None = None
    review_risk: list = field(default_factory=list)
    review_y: list = field(default_factory=list)
    review_pred: list = field(default_factory=list)
    # C5 (SPEC §4.5)
    drift: DriftMonitor | None = None
    reservoir: AnchorReservoir | None = None
    v_x0n_en: np.ndarray | None = None      # X0-normal encoder embeddings, current model (this round)
    v_x0n_pred_en: np.ndarray | None = None # ... of those the current model predicts as normal
    v_x0_en: np.ndarray | None = None       # all X0 embeddings (whole-batch drift channel)
    drift_all: DriftMonitor | None = None   # DEVIATION --drift_scope both
    buffer: StratifiedReservoir | None = None  # C6 (SPEC §4.6)
    optimizer: object = None
    criterion: object = None
    deploy_rounds: list = field(default_factory=list)   # --deploy: rounds on the deployment (test) traffic
    seed: int = 0
    t: int = 0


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
    # no scaler suffix: per_split and train_fit scale the TRAINING file identically (a MinMaxScaler fit on it), so
    # X0 and the initial model are the same; only the test file differs (SPEC §2 G7). The G7 side note reuses them.
    if cfg.shift != "none":
        name += f"_{cfg.shift}"
    if cfg.input_tf != "none":   # other inputs -> another initial model
        name += f"_{cfg.input_tf}"
    name += "_cpu" if torch.device(device).type == "cpu" else ""
    return Path(cfg.ckpt_dir) / f"{name}.pt"


def _rng_state():
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    # RNG states must be CPU ByteTensors; torch.load(map_location="cuda") moves them to the GPU, so bring them back.
    torch.set_rng_state(st["torch"].cpu())
    np.random.set_state(st["numpy"])
    random.setstate(st["random"])
    if "cuda" in st and torch.cuda.is_available():
        cuda = [s.cpu() for s in st["cuda"]][:torch.cuda.device_count()]
        for i, s in enumerate(cuda):
            torch.cuda.set_rng_state(s, i)


def _loggable(head_log: dict) -> dict:
    """Round log without probe weight vectors (JSON-friendly)."""
    return {**head_log, "fits": loggable_fits(head_log["fits"])} if "fits" in head_log else head_log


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
    x0n = _x0_normal(st)
    x_anchor = x0n if not st.reservoir or len(st.reservoir) == 0 else torch.cat((x0n, st.reservoir.x))
    v_anchor = embed(model, x_anchor)       # anchor pool P_t = X0 normals ∪ anchor reservoir (§4.1, §4.5)
    st.v_x0n_en = v_anchor["en"][:len(x0n)]
    moved = st.protos.update(v_anchor)
    if cfg.decision == "probe":   # DEVIATION (run 3): logistic probe per branch on X0 (true labels), see head.py
        v_x0 = embed(model, st.x0)
        if cfg.probe_data == "pool" and len(st.x_pool) > len(st.x0):   # DEVIATION (run 5): trusted pseudo-labels
            fits, st.probe_models = fit_probe(embed(model, st.x_pool), st.y_pool, cfg.target_recall, st.probe_models,
                                                target_fpr=cfg.target_fpr, thr=(v_x0, st.y0))
        else:
            fits, st.probe_models = fit_probe(v_x0, st.y0, cfg.target_recall, st.probe_models,
                                                target_fpr=cfg.target_fpr)
    else:
        fits = fit_posterior(st.protos, model, st.x_pool, st.y_det, fix_pi=cfg.fix_pi, tied=cfg.head_var == "tied")
    out = apply_posterior(st.protos, fits, model, x)
    hyb = None
    if st.tree is not None and cfg.decision == "probe":   # DEVIATION (run 6): probe x LightGBM product of experts
        z0p = sum(v_x0[b] @ fits[b]["w"] + fits[b]["c"] for b in ("en", "de")) / 2.0
        hyb = lambda o, t: fuse_hybrid(o, z0p, st.tree.oof, st.y0, t, cfg.target_fpr)   # noqa: E731
        out = hyb(out, st.tree.score(x))
    hist = np.bincount(out["mode_en"], minlength=st.protos.k["en"]).tolist()
    hlog = {"K": dict(st.protos.k), "proto_cos_old_new": moved, "fits": fits, "mode_hist_en": hist}
    if cfg.evidence:   # C2 (SPEC §4.2): logged only until triage (Phase 3) uses it
        nov = MahalanobisNovelty(v_anchor["en"], st.protos.cents["en"])
        out["ev"] = evidence_vector(out, nov)
    if cfg.calibrate:  # C3 (SPEC §4.3): T fit on X0 scores with their true labels
        out0 = apply_posterior(st.protos, fits, model, st.x0)
        if hyb is not None:
            out0 = hyb(out0, st.tree.oof)              # X0's tree scores are out-of-fold
        z0 = out0["z"]
        y0 = st.y0.detach().cpu().numpy()
        # PSI reference = X0 normals the current model predicts as normal (DEVIATION --psi_ref pred_normal)
        st.v_x0n_pred_en = out0["v_en"][(y0 == 0) & (z0 <= 0)]
        st.v_x0_en = out0["v_en"]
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


def _slice(out: dict, idx) -> dict:
    """Rows `idx` of every per-sample array in a head output (recurses into 'ev')."""
    n = len(out["pred"])
    res = {}
    for k, v in out.items():
        if k == "ev":
            res[k] = _slice({**v, "pred": out["pred"]}, idx)
            res[k].pop("pred")
        elif torch.is_tensor(v) and v.ndim and len(v) == n:
            res[k] = v[torch.as_tensor(idx)]
        elif isinstance(v, np.ndarray) and v.ndim and len(v) == n:
            res[k] = v[idx]
        else:
            res[k] = v
    return res


def _label_metrics(y_true, pred) -> dict:
    """Precision (attack class), label accuracy and class mix of a set of pseudo-labels (logging)."""
    y_true, pred = np.asarray(y_true).astype(int), np.asarray(pred).astype(int)
    if len(pred) == 0:
        return {"n": 0, "precision": None, "acc": None, "frac_attack": None}
    tp, fp = int(((pred == 1) & (y_true == 1)).sum()), int(((pred == 1) & (y_true == 0)).sum())
    return {"n": int(len(pred)), "precision": tp / (tp + fp) if tp + fp else None,
            "acc": float((pred == y_true).mean()), "frac_attack": float(pred.mean())}


def _xai_step(cfg: Config, st: OnlineState, out_all: dict, head_log: dict, x_all, tier_b, nb, nq, yb):
    """Explain Review items + a random 5 % of the batch (SPEC §4.7 cost control). Returns (log, agree)."""
    rng = np.random.default_rng(st.seed + xai_mod.XAI_RNG_OFFSET + 1000 * (st.t + 1))
    rev = np.flatnonzero(tier_b == REVIEW)
    rnd = rng.choice(nb, size=max(1, int(round(xai_mod.EXPLAIN_RANDOM_FRAC * nb))), replace=False)
    idx = np.union1d(rev, rnd)
    model = st.model
    z_pool = apply_posterior(st.protos, head_log["fits"], model, st.x_pool)["z"]
    baseline = _x0_normal(st).mean(dim=0)
    res = xai_mod.explain(model, st.protos, head_log["fits"], x_all[torch.as_tensor(idx)], baseline,
                          st.x_pool, z_pool, st.seed + st.t)
    agree = np.full(nb + nq, np.nan)
    agree[idx] = res["A"]
    A = res["A"]
    wrong = out_all["pred"].numpy()[idx] != yb.numpy()[idx]          # stream ground truth: logging only
    fin = np.isfinite(A)
    log = {"xai_n": int(len(idx)), "xai_n_review": int(len(rev)), "xai_r2": res["r2"],
           "xai_ig_complete": float(res["ig_ok"].mean()) if len(idx) else None,
           "xai_A_mean": float(np.nanmean(A)) if fin.any() else None,
           "xai_A_wrong": float(A[fin & wrong].mean()) if (fin & wrong).any() else None,
           "xai_A_right": float(A[fin & ~wrong].mean()) if (fin & ~wrong).any() else None,
           "xai_sec": res["sec"]}
    return log, agree


def _triage_round(cfg: Config, st: OnlineState, xb, yb, device):
    """C4 (SPEC §4.4): score batch + quarantine queue, route, update pool and queues.

    Pool = X0 (true labels) ∪ accepted (x, ŷ). Ground truth (yb, q_y) is used only for logging,
    except for the explicitly labelled --review_budget arm.
    """
    nb = len(xb)
    nq = 0 if st.q_x is None else len(st.q_x)
    x_all = xb if nq == 0 else torch.cat((xb.to(device), st.q_x))
    out_all, head_log = _predict(cfg, st, x_all)
    pred_all = out_all["pred"].numpy()
    b_idx, q_idx = np.arange(nb), np.arange(nb, nb + nq)

    # --- C5 drift: PSI of the batch's predicted normals (batch only, not the queue)
    dlog = {}
    D_t = 0.0
    if st.drift is not None:
        pn = b_idx[pred_all[b_idx] == 0]
        ref = st.v_x0n_pred_en if cfg.psi_ref == "pred_normal" else st.v_x0n_en
        dlog = st.drift.step(ref, out_all["v_en"][pn])
        dlog["n_ref"] = int(len(ref))
        D_t = dlog["D_t"]
        if st.drift_all is not None:   # whole-batch channel, absorbs every batch
            da = st.drift_all.step(st.v_x0_en, out_all["v_en"][b_idx])
            st.drift_all.absorb(out_all["v_en"][b_idx])
            dlog.update(D_t_pred_normal=D_t, psi_frozen_all=da["psi_frozen"], psi_ema_all=da["psi_ema"],
                        D_t_all=da["D_t"])
            D_t = max(D_t, da["D_t"])
            dlog["D_t"] = D_t
    tri = triage(out_all["conf"], out_all["ev"]["n"], out_all["ev"]["d_ED"],
                 out_all["ev"]["branch_conflict"], pred_all, drift=D_t,
                 p=TriageParams(conf_hi_a=cfg.conf_hi_a, tau_acc=cfg.tau_acc, q_max=cfg.q_max))
    tier = tri["tier"]

    # --- C7 (SPEC §4.7): A_XAI on this round's Review items + a random 5 % of the batch
    xlog = {}
    if cfg.xai != "off":
        xlog, agree = _xai_step(cfg, st, out_all, head_log, x_all, tier[:nb], nb, nq, yb)
        if cfg.xai == "gate":       # A6: agreement enters the rules; rows without A_XAI get agree_lo = 0
            tri = triage(out_all["conf"], out_all["ev"]["n"], out_all["ev"]["d_ED"],
                         out_all["ev"]["branch_conflict"], pred_all, drift=D_t, agree=agree,
                         p=TriageParams(conf_hi_a=cfg.conf_hi_a, tau_acc=cfg.tau_acc, q_max=cfg.q_max))
            xlog["xai_rerouted"] = int((tri["tier"][:nb] != tier[:nb]).sum())
            tier = tri["tier"]
    tb, tq = tier[b_idx], tier[q_idx]
    yb_np = yb.numpy().astype(int)

    # --- Accept: batch items + promoted quarantine items join the pool with ŷ
    acc_b = b_idx[tb == ACCEPT]
    acc_q = q_idx[tq == ACCEPT]
    acc = np.concatenate([acc_b, acc_q])
    x_add = [x_all[torch.as_tensor(acc)]] if len(acc) else []
    y_add = [torch.as_tensor(pred_all[acc], dtype=torch.long)] if len(acc) else []

    # --- optional analyst budget (OFF by default; separate, clearly labelled arm)
    rev_b = b_idx[tb == REVIEW]
    n_budget = 0
    if cfg.review_budget > 0 and len(rev_b):
        n_budget = min(len(rev_b), int(np.ceil(cfg.review_budget * nb)))
        top = rev_b[np.argsort(-tri["risk"][rev_b], kind="stable")[:n_budget]]
        x_add.append(x_all[torch.as_tensor(top)])
        y_add.append(torch.as_tensor(yb_np[top], dtype=torch.long))   # analyst label = ground truth
    if x_add and st.buffer is not None:   # C6: pool = X0 (always) ∪ bounded stratified reservoir
        st.buffer.add(torch.cat([x.to(device) for x in x_add]), torch.cat([y.to(device) for y in y_add]))
        st.x_pool = torch.cat((st.x0, st.buffer.x))
        st.y_pool = torch.cat((st.y0, st.buffer.y))
    elif x_add:
        st.x_pool = torch.cat([st.x_pool.to(device)] + [x.to(device) for x in x_add])
        st.y_pool = torch.cat([st.y_pool] + [y.to(device) for y in y_add])
    st.y_det = st.y_pool       # no RandomFlip with triage: training labels = detection labels

    # --- C5: EMA reference absorbs accepted normals; anchor reservoir takes the safest of them
    acc_n = acc[pred_all[acc] == 0] if len(acc) else acc
    if st.drift is not None:   # --psi_absorb pred_normal (DEVIATION, ueft/drift.py): same population as step()
        st.drift.absorb(out_all["v_en"][pn] if cfg.psi_absorb == "pred_normal" else out_all["v_en"][acc_n])
    n_anchor = 0
    if st.reservoir is not None and len(acc_n):
        safe = acc_n[(out_all["conf"][acc_n] >= 0.9) & (tri["m"]["nov_hi"][acc_n] == 0)]
        if len(safe):
            n_anchor = st.reservoir.add(x_all[torch.as_tensor(safe)].to(device))

    # --- Quarantine: re-scored next round; dropped after q_max re-scores
    keep_old = q_idx[tq != ACCEPT] - nb
    counts_old = (st.q_count[keep_old] + 1) if nq else np.zeros(0, int)
    alive = counts_old < cfg.q_max
    n_dropped = int((~alive).sum())
    new_q = b_idx[tb == QUARANTINE]
    if nq:
        old_x, old_y = st.q_x[torch.as_tensor(keep_old[alive])], st.q_y[keep_old[alive]]
    else:
        old_x, old_y = x_all[:0], np.zeros(0, int)
    st.q_x = torch.cat((old_x.to(device), x_all[torch.as_tensor(new_q)].to(device))) if len(new_q) else old_x.to(device)
    st.q_y = np.concatenate([old_y, yb_np[new_q]])
    st.q_count = np.concatenate([counts_old[alive], np.zeros(len(new_q), int)])

    # --- Review queue (never trained on unless --review_budget > 0)
    st.review_risk.append(tri["risk"][rev_b])
    st.review_y.append(yb_np[rev_b])
    st.review_pred.append(pred_all[rev_b])

    out_b = _slice(out_all, b_idx)
    tlog = {
        "tier_frac": {name: float((tb == k).mean()) for k, name in enumerate(("accept", "quarantine", "review"))},
        "accept": _label_metrics(yb_np[acc_b], pred_all[acc_b]),
        "accept_precision": _label_metrics(yb_np[acc_b], pred_all[acc_b])["precision"],
        "quarantine_in": int(len(new_q)), "quarantine_rescored": nq,
        "quarantine_promoted": int(len(acc_q)), "quarantine_dropped": n_dropped,
        "quarantine_size": int(len(st.q_count)),
        "review_in": int(len(rev_b)), "review_queue_size": int(sum(len(r) for r in st.review_risk)),
        "review_err": float((pred_all[rev_b] != yb_np[rev_b]).mean()) if len(rev_b) else None,
        "quarantine_err": float((pred_all[new_q] != yb_np[new_q]).mean()) if len(new_q) else None,
        "review_budget_labelled": n_budget,
        "accept_mean_strength": float(tri["accept"][b_idx].mean()),
        **dlog,
        "anchor_added": n_anchor, "anchor_size": len(st.reservoir) if st.reservoir is not None else 0,
        **({"buffer_size": len(st.buffer), "buffer_cap": st.buffer.cap, "buffer_evicted": st.buffer.evicted,
            "buffer_frac_attack": float(st.buffer.y.float().mean()) if len(st.buffer) else None}
           if st.buffer is not None else {}),
        "_tier": tb,
        **xlog,
    }
    return out_b, head_log, tlog


def online_phase(cfg: Config, x_train, y_train, seed: int, device, log=print,
                 feature_names: list[str] | None = None, data: Dataset | None = None) -> OnlineState:
    """Initial training on X0 (cached) + the online stream. Takes the TRAINING file only."""
    vlog = log if cfg.verbose else None
    setup_seed(seed)
    x0, xs, y0, ys = split_labelled_stream(x_train, y_train, cfg.percent, seed, cfg.stream_limit or None)
    tag = np.zeros(len(xs), bool)
    if cfg.shift != "none":   # SPEC §7.2; own RNG (seed + offset), global RNG untouched
        i0, i_s = split_indices(len(x_train), cfg.percent, seed, cfg.stream_limit or None)
        x0, y0, xs, ys, tag = build_shift(cfg.shift, data, cfg.dataset, x0, y0, xs, ys, i0, i_s, seed)
        log(f"[seed {seed}] shift {cfg.shift}: |X0|={len(x0)}, injected rows={int(tag.sum())} (2nd half)")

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
    tag_left = tag.copy()
    st = OnlineState(model=model, x0=x0, y0=y0, x_pool=x_pool, y_pool=y_pool, y_det=y_pool,
                     ckpt_loaded=loaded, sec_initial=sec_initial)

    if cfg.drift:
        st.drift = DriftMonitor()
        if cfg.drift_scope == "both":
            st.drift_all = DriftMonitor()
    st.seed = seed
    if cfg.hybrid == "lgb":   # DEVIATION (run 6): fit once on X0, own seeds (head.TreeExpert)
        t_t = time.time()
        st.tree = TreeExpert(st.x0, st.y0, seed + TREE_SEED_OFFSET)
        log(f"[seed {seed}] tree expert fit on |X0|={len(st.x0)} in {time.time() - t_t:.1f}s")
    if cfg.buffer == "reservoir":
        st.buffer = StratifiedReservoir(cap=int(cfg.buffer_mult * len(st.x0)), seed=seed)   # SPEC §4.6
    if cfg.anchor_track:
        st.reservoir = AnchorReservoir(cap=int(0.5 * len(_x0_normal(st))))   # SPEC §4.5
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

    st.optimizer, st.criterion = optimizer, criterion
    _rounds(cfg, st, x_left, y_left, tag_left, device, log)
    return st


def _scores(cfg: Config, out: dict) -> tuple:
    """(pred, score, conf) of one batch, as final_eval scores the test set (for prequential metrics)."""
    if cfg.head == "legacy":
        return out["pred"].numpy().copy(), np.asarray(out["s_G"]), minmax(out["conf_raw"])
    if "p_cal" in out:
        return out["pred"].numpy().copy(), out["p_cal"], np.maximum(out["p_cal"], 1.0 - out["p_cal"])
    return out["pred"].numpy().copy(), out["s_G"], np.maximum(out["p_attack"], 1.0 - out["p_attack"])


def _rounds(cfg: Config, st: OnlineState, x_left, y_left, tag_left, device, log=print, phase: str = "stream",
            collect: list | None = None) -> None:
    """Online rounds over x_left in batches of sample_interval: predict -> (triage | pseudo-label + RandomFlip) ->
    fine-tune. Labels y_left are used for LOGGING only (pseudo-label metrics), never for training."""
    m = cfg.sample_interval
    t = len(st.rounds) + len(st.deploy_rounds)
    seed, model = st.seed, st.model
    optimizer, criterion = st.optimizer, st.criterion
    vlog = log if cfg.verbose else None
    while len(x_left) > 0:
        t_round = time.time()
        if len(x_left) < m:
            xb, yb = x_left.clone(), y_left.clone()
            x_left, y_left = x_left[:0], y_left[:0]
            tagb, tag_left = tag_left, tag_left[:0]
        else:
            xb, yb = x_left[:m].clone(), y_left[:m].clone()
            x_left, y_left = x_left[m:], y_left[m:]
            tagb, tag_left = tag_left[:m], tag_left[m:]

        st.t = t
        if cfg.triage:
            out, head_log, tlog = _triage_round(cfg, st, xb, yb, device)
            pred = out["pred"]
            num_zero = 0                                     # RandomFlip removed with triage (§4.4)
        else:
            tlog = {"tier_frac": None, "accept_precision": None}
            # anchors recomputed with the current model, from X0 normals only (G2)
            out, head_log = _predict(cfg, st, xb)
            pred = out["pred"]                               # torch int32 (cpu)

            predicted_labels = torch.as_tensor(pred, device=device, dtype=torch.long)
            st.y_det = torch.cat((st.y_det, predicted_labels))

            # RandomFlip (G5); always draws from the global RNG exactly like the original
            train_lbl = pred.clone()
            num_zero = int(cfg.flip_percent * train_lbl.shape[0])
            zero_indices = np.random.choice(train_lbl.shape[0], num_zero, replace=False)
            train_lbl[zero_indices] = 1 - train_lbl[zero_indices]

            st.x_pool = torch.cat((st.x_pool.to(device), xb.to(device)))
            st.y_pool = torch.cat((st.y_pool.clone(), torch.as_tensor(train_lbl, device=device, dtype=torch.long)))
        st.round_preds.append(pred.clone())
        if collect is not None:
            collect.append(_scores(cfg, out))
        pl = pseudo_label_metrics(yb, pred)                  # logging only; measured before flipping
        sig = _signal_log(out, yb)
        if "conf" in out:
            st.stream_conf.append(out["conf"])
            st.stream_correct.append(pred.numpy() == yb.numpy())

        loader = DataLoader(dataset=TensorDataset(st.x_pool, st.y_pool), batch_size=BS, shuffle=True)
        _train(model, optimizer, criterion, loader, cfg.epoch_1, device, vlog)

        tier_b = tlog.pop("_tier", None)
        shift_log = {}
        if cfg.shift != "none":   # injected rows: S1 -> FPR on the mode, S2 -> recall on the family
            p_np = pred.numpy()
            shift_log = {"tag_n": int(tagb.sum()),
                         "tag_pred_attack": float(p_np[tagb].mean()) if tagb.any() else None}
            if tier_b is not None and tagb.any():
                ta = tagb & (tier_b == ACCEPT)
                shift_log["tag_accept_frac"] = float(ta.sum() / tagb.sum())
                shift_log["tag_accept_acc"] = float((p_np[ta] == yb.numpy()[ta]).mean()) if ta.any() else None
        rec = {"t": t, "phase": phase, "n_stream": int(len(xb)), **pl, "flip_n": num_zero,
               "D_t": None, "psi_frozen": None,
               **tlog, "T": None, **_loggable(head_log), **sig, **shift_log,
               "pool_size": int(len(st.x_pool)),
               "sec": time.time() - t_round}
        (st.rounds if phase == "stream" else st.deploy_rounds).append(rec)
        tmsg = ""
        if cfg.triage:
            tf, ap = tlog["tier_frac"], tlog["accept_precision"]
            tmsg = (f" A/Q/R={tf['accept']:.2f}/{tf['quarantine']:.2f}/{tf['review']:.2f}"
                    f" acc_prec={ap if ap is None else round(ap, 4)}")
            if st.drift is not None:
                tmsg += f" D_t={tlog['D_t']:.3f} psi_frozen={tlog['psi_frozen']:.3f} anchors={tlog['anchor_size']}"
                if "D_t_all" in tlog:
                    tmsg += f" D_all={tlog['D_t_all']:.3f} psi_frozen_all={tlog['psi_frozen_all']:.3f}"
        if shift_log.get("tag_n"):
            tmsg += f" tag_n={shift_log['tag_n']} tag_pred_attack={shift_log['tag_pred_attack']:.3f}"
        log(f"[seed {seed}] {phase} round {t}: n={rec['n_stream']} pl_prec={pl['pl_precision']:.4f} "
            f"pl_fpr={pl['pl_fpr']:.4f}{tmsg} pool={rec['pool_size']} {rec['sec']:.1f}s")
        t += 1


TREE_SEED_OFFSET = 8001    # documented offset: LightGBM / fold seeds of --hybrid lgb
DEPLOY_RNG_OFFSET = 7001   # documented offset: order of the deployment traffic (own RNG; global RNG untouched)


def deploy_phase(cfg: Config, st: OnlineState, x_dep, y_dep, device, log=print) -> dict:
    """--deploy (DEVIATION, run 6): keep adapting online on the deployment traffic, here the test file.

    Prequential ("test-then-train"): each batch of `sample_interval` rows is predicted by the CURRENT model before
    the same loop as the stream (triage + bounded buffer, or A0's pseudo-labels + RandomFlip) may adapt on it. The
    metrics are computed on those predictions, so every test row is scored exactly once, before any update that
    could have used it. y_dep is used ONLY for the metrics and per-round logging, never for training. The analyst arm
    (--review_budget > 0) would use labels and is refused. The order of the rows is a fixed random permutation
    (seed + DEPLOY_RNG_OFFSET), the same for every arm of a seed."""
    if cfg.review_budget > 0:
        raise ValueError("--deploy with --review_budget > 0 would train on test labels")
    n = len(x_dep)
    order = np.random.default_rng(st.seed + DEPLOY_RNG_OFFSET).permutation(n)
    xd = x_dep[torch.from_numpy(order)].to(device)
    yd = (y_dep.detach().cpu() if torch.is_tensor(y_dep) else torch.as_tensor(y_dep))[torch.from_numpy(order)]
    collect: list = []
    t0 = time.time()
    _rounds(cfg, st, xd, yd.clone(), np.zeros(n, bool), device, log, phase="deploy", collect=collect)
    pred = np.concatenate([c[0] for c in collect])
    score = np.concatenate([np.asarray(c[1], float) for c in collect])
    conf = np.concatenate([np.asarray(c[2], float) for c in collect])
    fm = final_metrics(yd.numpy(), pred, score, conf)
    fm.pop("reliability", None)
    # first vs second half of the deployment traffic: does adaptation help as it goes?
    h = n // 2
    for k, sl in (("first_half", slice(0, h)), ("second_half", slice(h, n))):
        cm = {**confusion(yd.numpy()[sl], pred[sl])}
        fm[k] = {**cm, **from_counts(**cm)}
    fm["rounds"] = len(st.deploy_rounds)
    fm["sec"] = time.time() - t0
    return fm


def final_eval(cfg: Config, st: OnlineState, x_test, y_test, device, family=None,
               mode_mask=None) -> tuple[dict, dict]:
    """The single end-of-stream test evaluation (SPEC §0.4, §8).
    mode_mask (S1 only): test normals of the held-out service; their FPR is reported as `mode_fpr`."""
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
    if mode_mask is not None and mode_mask.any():
        fm["mode_n"] = int(mode_mask.sum())
        fm["mode_fpr"] = float(out["pred"].numpy()[mode_mask].mean())
    fm["head"] = {k: v for k, v in _loggable(head_log).items() if k != "proto_cos_old_new"}
    return fm, out
