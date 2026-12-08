"""Config + argparse + ablation presets (SPEC §5).

Every default reproduces online_training.py. Flags for later phases are added with their phase.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # original online_training.py flags (same defaults)
    dataset: str = "nsl"
    epochs: int = 4
    epoch_1: int = 1
    percent: float = 0.8
    flip_percent: float = 0.2
    sample_interval: int = 2000
    cuda: str = "0"
    seeds: list[int] = field(default_factory=lambda: [5009, 5010, 5011, 5012, 5013])
    # UEFT-IDS flags implemented so far
    head: str = "legacy"            # SPEC §4.1: legacy (G3/G4) | posterior (C1)
    prototypes: str = "1"           # SPEC §4.1: '1' | 'auto' (silhouette K selection)
    proto_ema: float = 0.3          # SPEC §4.1 step 3: centroid EMA weight alpha
    evidence: bool = False          # SPEC §4.2 C2 (posterior head only)
    calibrate: bool = False         # SPEC §4.3 C3 (posterior head only)
    calib: str = "single"           # single = SPEC §4.3; classwise = DEVIATION (T_n, T_a), see calibration.py
    fix_pi: float | None = None     # DEVIATION (user decision 2026-12-06): fix EM π_attack (e.g. 0.5); None = SPEC (free π)
    head_var: str = "free"          # free = SPEC §4.1 (σ per component); tied = DEVIATION (user decision
                                    # 2026-12-07): one shared σ, see ueft/head.py em_two_gauss
    decision: str = "mixture"       # mixture = SPEC §4.1 (1-D EM); probe = DEVIATION (run 3, user decision
                                    # 2026-12-07): logistic probe per branch on X0, see ueft/head.py
    target_recall: float = 0.0      # probe only: X0 attack recall at the threshold (0 = probe's p > 0.5)
    target_fpr: float = 0.0         # probe only: FPR on the X0 normals at the threshold (> 0 overrides target_recall)
    probe_data: str = "x0"          # probe fit rows: x0 (run 3) | pool = X0 + Accept-tier pseudo-labels (DEVIATION run 5)
    deploy: bool = False            # after the frozen test scoring: prequential online adaptation on the test file (run 6)
    triage: bool = False            # SPEC §4.4 C4 (forces flip_percent = 0)
    tau_acc: float = 0.5            # ✱ SPEC §4.4 / §7.3 grid
    conf_hi_a: float = 0.6          # ✱ SPEC §4.4 / §7.3 grid
    q_max: int = 2                  # SPEC §4.4 quarantine re-scores before drop
    review_budget: float = 0.0      # SPEC §4.4 analyst labels (OFF; separate labelled arm only)
    drift: bool = False             # SPEC §4.5 C5 PSI monitor (needs triage)
    anchor_track: bool = False      # SPEC §4.5 C5 anchor reservoir (needs triage)
    psi_ref: str = "all_x0n"        # all_x0n = SPEC; pred_normal = DEVIATION (see ueft/drift.py)
    xai: str = "off"                # SPEC §4.7 C7: off | explain (log only) | gate (A6)
    buffer: str = "unbounded"       # SPEC §4.6 C6: unbounded | reservoir
    buffer_mult: float = 3.0        # ✱ SPEC §4.6 N_max = buffer_mult · |X0| (grid §7.3)
    drift_scope: str = "pred_normal"  # pred_normal = SPEC; both = DEVIATION: + whole-batch channel (ueft/drift.py)
    psi_absorb: str = "accepted"    # accepted = SPEC; pred_normal = DEVIATION: EMA ref absorbs all predicted normals
    scaler: str = "per_split"       # SPEC §2 G7
    hybrid: str = "none"            # none | lgb = DEVIATION (run 6): LightGBM on X0 fused with the probe (head.py)
    input_tf: str = "none"          # none = original inputs; log1p = DEVIATION (run 6): log(1+x) before MinMax (data.py)
    shift: str = "none"             # SPEC §7.2: none | benign_holdout (S1) | family_holdout (S2, NSL)
    # run management
    arm: str = "A0"
    tag: str = ""                   # appended to the result filename (e.g. 'flip0.05')
    stream_limit: int = 0           # 0 = full stream; >0 truncates the stream (smoke runs/tests)
    ckpt_dir: str = "ckpt"
    use_ckpt: bool = True
    out: str = "results"
    verbose: bool = False
    stream_only: bool = False       # tuning runs: skip the test evaluation entirely (SPEC §7.3)
    skip_existing: bool = False     # run.py: skip seeds whose result JSON exists (resume long batches)

    def to_dict(self) -> dict:
        return asdict(self)


# Ablation presets (SPEC §5). Only arms whose components exist are listed.
# Run 3 (DEVIATION, user decision 2026-12-07): A1-A6 use the probe decision (ueft/head.py) instead of the 1-D
# mixture. PROBE_R frozen by the pre-registered rule (SPEC §7.3 metric: lowest pooled stream FPR among r with stream
# F1 >= A0's) on tuning seeds 101/102, NSL, full streams, --stream_only (no test evaluation); tuning/summary.md:
# A0 F1 86.30 / FPR 25.72; r 0.95: 96.93 / 0.86; r 0.97: 96.57 / 3.34; r 0.98: 95.04 / 7.08.
# UNSW-only (user decision 2026-12-07): operating point re-selected by the pre-registered UNSW rule (results/PROGRESS.md:
# among candidates with pooled stream FPR <= A0's, highest pooled stream F1), arm A5, seeds 5009/5010, full streams,
# --stream_only (no test evaluation), after the --psi_absorb fix. Pooled stream F1 / FPR / recall (tuning/summary.md):
# A0 88.01 / 0.96 / 78.94; fpr 0.005: 89.66 / 0.89 / 81.59 (only candidate within A0's FPR); fpr 0.01: 91.40 / 1.55;
# fpr 0.02: 93.07 / 2.84; rec 0.90: 93.62 / 3.45; rec 0.95: 95.33 / 7.58.
PROBE = dict(decision="probe", target_recall=0.0, target_fpr=0.005)
# Run 6 (DEVIATION, user request 2026-12-08 "major changes allowed, keep the core idea"): the UEFT arms read log1p
# inputs (ueft/data.py). Chosen on STREAM labels only (seed 5009, frozen initial model, probe at the 0.5 % X0 budget):
# stream AUROC MinMax vs log1p at 200 / 400 epochs 98.66 / 98.74 vs 98.87 / 98.95; under the paper's test-file scaling
# applied to the stream 98.55 / 98.64 vs 98.84 / 98.93, FPR 1.56 / 1.49 vs 0.99 / 1.05 (results/PROGRESS.md).
# Plus --hybrid lgb (DEVIATION, run 6): LightGBM fit once on X0, fused with the probe (head.TreeExpert). A5 seed 5009,
# stream deployment proxy (stream labels only), acc / F1 / FPR / AUROC, log1p -> log1p + tree: clean 87.54 / 89.95 /
# 0.69 / 98.97 -> 89.21 / 91.41 / 0.57 / 99.16; paper-scaling distortion 88.39 / 90.71 / 0.99 / 98.93 -> 89.67 /
# 91.82 / 1.01 / 99.05. A0 keeps the original inputs and head (it is the paper's method).
LOG = dict(input_tf="log1p", hybrid="lgb")
PRESETS: dict[str, dict] = {
    "A0": dict(head="legacy", prototypes="1"),     # AOC-IDS reproduced (flip on)
    # A1 = posterior head (flip on). Phase 1 FALLBACK (SPEC §6, user decision 2026-12-06): K = 1, because
    # K = auto raised test FPR on the dev runs (results/PROGRESS.md). K = auto stays available via
    # `--prototypes auto` (dev results tagged 'kauto'). Later arms built on A1 (A3+) inherit K = 1.
    "A1": dict(head="posterior", prototypes="1", **PROBE, **LOG),
    # Gated arms use --calib classwise (user decision 2026-12-06, results/PROGRESS.md Phase 2).
    # A2 = gate only, single centroid. A3 = A1 + gate; with the Phase 1 K = 1 fallback A3 has the
    # same flags as A2 (kept as a separate name so tables line up with SPEC §5).
    "A2": dict(head="posterior", prototypes="1", **PROBE, **LOG, evidence=True, calibrate=True, calib="classwise",
               triage=True, flip_percent=0.0),
    "A3": dict(head="posterior", prototypes="1", **PROBE, **LOG, evidence=True, calibrate=True, calib="classwise",
               triage=True, flip_percent=0.0),
    "A4": dict(head="posterior", prototypes="1", **PROBE, **LOG, evidence=True, calibrate=True, calib="classwise",
               triage=True, flip_percent=0.0, drift=True, anchor_track=True, psi_ref="pred_normal",
               drift_scope="both", psi_absorb="pred_normal"),
    "A5": dict(head="posterior", prototypes="1", **PROBE, **LOG, evidence=True, calibrate=True, calib="classwise",
               triage=True, flip_percent=0.0, drift=True, anchor_track=True, psi_ref="pred_normal",
               drift_scope="both", psi_absorb="pred_normal", buffer="reservoir", buffer_mult=0.2),
    # A5 buffer_mult = 0.2: DEVIATION (user decision 2026-12-06). The spec cap 3·|X0| only binds around
    # round 50 of 51 on NSL, so per-round cost could not stay flat (results/PROGRESS.md, Phase 5).
    "A6": dict(head="posterior", prototypes="1", **PROBE, **LOG, evidence=True, calibrate=True, calib="classwise",
               triage=True, flip_percent=0.0, drift=True, anchor_track=True, psi_ref="pred_normal",
               drift_scope="both", psi_absorb="pred_normal", buffer="reservoir", buffer_mult=0.2, xai="gate"),
}


def _parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UEFT-IDS / AOC-IDS online training (SPEC.md)")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="ablation arm; explicitly given flags override the preset")
    p.add_argument("--dataset", choices=["nsl", "unsw"], default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--epoch_1", type=int, default=None)
    p.add_argument("--percent", type=float, default=None)
    p.add_argument("--flip_percent", type=float, default=None)
    p.add_argument("--sample_interval", type=int, default=None)
    p.add_argument("--cuda", type=str, default=None)
    p.add_argument("--seeds", type=str, default=None, help="e.g. '5009-5013' or '5009,5011'")
    p.add_argument("--head", choices=["legacy", "posterior"], default=None)
    p.add_argument("--prototypes", choices=["1", "auto"], default=None)
    p.add_argument("--proto_ema", type=float, default=None)
    p.add_argument("--evidence", dest="evidence", action="store_const", const=True, default=None)
    p.add_argument("--no-evidence", dest="evidence", action="store_const", const=False)
    p.add_argument("--calibrate", action="store_const", const=True, default=None)
    p.add_argument("--calib", choices=["single", "classwise"], default=None)
    p.add_argument("--fix_pi", type=float, default=None)
    p.add_argument("--head_var", choices=["free", "tied"], default=None)
    p.add_argument("--decision", choices=["mixture", "probe"], default=None)
    p.add_argument("--target_recall", type=float, default=None)
    p.add_argument("--target_fpr", type=float, default=None)
    p.add_argument("--probe_data", choices=["x0", "pool"], default=None)
    p.add_argument("--deploy", action="store_true", default=None)
    p.add_argument("--triage", action="store_const", const=True, default=None)
    p.add_argument("--tau_acc", type=float, default=None)
    p.add_argument("--conf_hi_a", type=float, default=None)
    p.add_argument("--q_max", type=int, default=None)
    p.add_argument("--review_budget", type=float, default=None)
    p.add_argument("--scaler", choices=["per_split", "train_fit"], default=None)
    p.add_argument("--input_tf", choices=["none", "log1p"], default=None)
    p.add_argument("--hybrid", choices=["none", "lgb"], default=None)
    p.add_argument("--shift", choices=["none", "benign_holdout", "family_holdout"], default=None)
    p.add_argument("--drift", action="store_const", const=True, default=None)
    p.add_argument("--anchor_track", action="store_const", const=True, default=None)
    p.add_argument("--psi_ref", choices=["all_x0n", "pred_normal"], default=None)
    p.add_argument("--drift_scope", choices=["pred_normal", "both"], default=None)
    p.add_argument("--psi_absorb", choices=["accepted", "pred_normal"], default=None)
    p.add_argument("--buffer", choices=["unbounded", "reservoir"], default=None)
    p.add_argument("--xai", choices=["off", "explain", "gate"], default=None)
    p.add_argument("--buffer_mult", type=float, default=None)
    p.add_argument("--arm", type=str, default=None)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--stream_limit", type=int, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--no_ckpt", dest="use_ckpt", action="store_const", const=False, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--verbose", action="store_const", const=True, default=None)
    p.add_argument("--skip_existing", action="store_const", const=True, default=None)
    p.add_argument("--stream_only", action="store_const", const=True, default=None)
    return p


def parse_config(argv=None) -> Config:
    args = vars(build_parser().parse_args(argv))
    preset = args.pop("preset")
    cfg = Config()
    if preset:
        for k, v in PRESETS[preset].items():
            setattr(cfg, k, v)
        cfg.arm = preset
    for k, v in args.items():
        if v is None:
            continue
        setattr(cfg, k, _parse_seeds(v) if k == "seeds" else v)
    if (cfg.drift or cfg.anchor_track or cfg.buffer != "unbounded" or cfg.xai != "off") and not cfg.triage:
        raise SystemExit("--drift/--anchor_track/--buffer reservoir need --triage")
    if cfg.triage:
        if not (cfg.evidence and cfg.calibrate):
            raise SystemExit("--triage needs --evidence and --calibrate")
        cfg.flip_percent = 0.0          # RandomFlip forced off with triage (SPEC §4.4)
    if (cfg.evidence or cfg.calibrate) and cfg.head != "posterior":
        # TODO(spec): §4.2 allows a legacy s_G, but no arm needs evidence/calibration on the legacy head.
        raise SystemExit("--evidence/--calibrate need --head posterior")
    return cfg
