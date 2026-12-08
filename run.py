"""Single entry point (SPEC §3, §5).

Examples
  python run.py --preset A0 --dataset nsl
  python run.py --preset A0 --dataset unsw --epochs 800 --flip_percent 0.05 --sample_interval 2784
  python run.py --preset A0 --dataset nsl --seeds 5009 --stream_limit 6000   # smoke run
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import torch

from ueft.config import parse_config
from ueft.data import load_dataset, mode_mask
from ueft.loop import deploy_phase, final_eval, online_phase
from ueft.metrics import git_hash, write_json

warnings.filterwarnings("ignore")


def result_path(cfg, seed) -> Path:
    name = f"{cfg.arm}_{cfg.dataset}_{seed}"
    if cfg.shift != "none":
        name += f"_{cfg.shift}"
    if cfg.tag:
        name += f"_{cfg.tag}"
    if cfg.stream_limit:
        name += f"_smoke{cfg.stream_limit}"
    return Path(cfg.out) / f"{name}.json"


def run_one(cfg, data, seed, device, log=print, alt_test=None) -> dict:
    t0 = time.time()
    st = online_phase(cfg, data.x_train, data.y_train, seed, device, log=log,
                      feature_names=data.feature_names, data=data)
    if cfg.stream_only:   # tuning runs (SPEC §7.3): the test set is never evaluated
        c = {k: sum(r["pl_counts"][k] for r in st.rounds) for k in ("tp", "fp", "tn", "fn")}
        final = {"stream_only": True, "stream_counts": c}
        res = {"config": {**cfg.to_dict(), "seed": seed, "device": str(device)}, "git": git_hash(),
               "rounds": st.rounds, "final": {**final, "sec_total": time.time() - t0}}
        write_json(result_path(cfg, seed), res)
        f1 = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
        log(f"[seed {seed}] STREAM (no test eval) f1={f1:.4f} fpr={c['fp'] / max(c['fp'] + c['tn'], 1):.4f} "
            f"rec={c['tp'] / max(c['tp'] + c['fn'], 1):.4f} -> {result_path(cfg, seed)}")
        return res
    mm = mode_mask(data.x_test, data.y_test, data.feature_names, cfg.dataset) if cfg.shift == "benign_holdout" else None
    final, _ = final_eval(cfg, st, data.x_test, data.y_test, device, data.test_family, mode_mask=mm)
    if alt_test is not None:   # SPEC §2 G7: the SAME final model on the test file scaled the paper's way (per file)
        mma = (mode_mask(alt_test.x_test, alt_test.y_test, alt_test.feature_names, cfg.dataset)
               if cfg.shift == "benign_holdout" else None)
        fa, _ = final_eval(cfg, st, alt_test.x_test, alt_test.y_test, device, alt_test.test_family, mode_mask=mma)
        final["per_split_test"] = {k: fa[k] for k in ("tp", "fp", "tn", "fn", "acc", "prec", "rec", "f1", "fpr", "tnr",
                                                      "auroc", "fpr_at_95tpr", "ece", "mode_n", "mode_fpr") if k in fa}
    if cfg.deploy:   # protocol C (run 6): after both frozen scorings, keep adapting online on the paper's test file
        dt = alt_test if alt_test is not None else data
        final["deploy"] = deploy_phase(cfg, st, dt.x_test, dt.y_test, device, log=log)
        log(f"[seed {seed}] DEPLOY (prequential, paper test scaling) acc={final['deploy']['acc']:.4f} "
            f"f1={final['deploy']['f1']:.4f} fpr={final['deploy']['fpr']:.4f}")
    final["sec_total"] = time.time() - t0
    final["sec_initial"] = st.sec_initial
    final["ckpt_loaded"] = st.ckpt_loaded
    res = {"config": {**cfg.to_dict(), "seed": seed, "device": str(device)},
           "git": git_hash(), "prototypes_init": st.proto_info or None,
           "rounds": st.rounds, "final": final, **({"deploy_rounds": st.deploy_rounds} if cfg.deploy else {})}
    write_json(result_path(cfg, seed), res)
    log(f"[seed {seed}] TEST acc={final['acc']:.4f} f1={final['f1']:.4f} fpr={final['fpr']:.4f} "
        f"auroc={final['auroc']:.4f} ece={final['ece']:.4f} -> {result_path(cfg, seed)}")
    return res


def main(argv=None):
    cfg = parse_config(argv)
    device = torch.device(f"cuda:{cfg.cuda}" if torch.cuda.is_available() else "cpu")
    data = load_dataset(cfg.dataset, cfg.scaler, input_tf=cfg.input_tf)
    alt = load_dataset(cfg.dataset, "per_split", input_tf=cfg.input_tf) if cfg.scaler != "per_split" and not cfg.stream_only else None
    for seed in cfg.seeds:
        if cfg.skip_existing and result_path(cfg, seed).exists():
            print(f"[seed {seed}] exists, skipped: {result_path(cfg, seed)}")
            continue
        run_one(cfg, data, seed, device, alt_test=alt)


if __name__ == "__main__":
    main()
