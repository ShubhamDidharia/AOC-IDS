"""SPEC §6 Phase 0: run.py --preset A0 must give IDENTICAL predictions to online_training.py.

The original script is executed unmodified via runpy. Two module attributes it imports are wrapped:
  * sklearn.model_selection.train_test_split -> truncates the stream to the first 6,000 rows
  * utils.evaluate -> records predictions, and stops the script after seed 5009's final test call
"""
import runpy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STREAM = 6000
SEED = 5009


class _Stop(Exception):
    pass


def _run_original(monkeypatch):
    import sklearn.model_selection as skms
    import utils

    real_split, real_eval = skms.train_test_split, utils.evaluate
    rec = {"rounds": [], "final": None}

    def split(*a, **k):
        x0, xs, y0, ys = real_split(*a, **k)
        return x0, xs[:STREAM], y0, ys[:STREAM]

    def evaluate(nt, nrt, xtr, ytr, xte, yte, model, *a, **k):
        if isinstance(yte, int):
            p = real_eval(nt, nrt, xtr, ytr, xte, yte, model, *a, **k)
            rec["rounds"].append(p.clone())
            return p
        rec["final"] = real_eval(nt, nrt, xtr, ytr, xte, 0, model).clone()
        raise _Stop

    monkeypatch.setattr(skms, "train_test_split", split)
    monkeypatch.setattr(utils, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["online_training.py", "--dataset", "nsl"])
    with pytest.raises(_Stop):
        runpy.run_path(str(ROOT / "online_training.py"), run_name="__main__")
    return rec


def _run_new(tmp_path, use_ckpt):
    from ueft.config import parse_config
    from ueft.data import load_dataset
    from ueft.loop import final_eval, online_phase

    cfg = parse_config(["--preset", "A0", "--dataset", "nsl", "--seeds", str(SEED),
                        "--stream_limit", str(STREAM), "--ckpt_dir", str(tmp_path / "ckpt"),
                        "--out", str(tmp_path / "res")] + ([] if use_ckpt else ["--no_ckpt"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = load_dataset("nsl")
    st = online_phase(cfg, data.x_train, data.y_train, SEED, device, log=lambda *_: None)
    _, out = final_eval(cfg, st, data.x_test, data.y_test, device)
    return {"rounds": st.round_preds, "final": out["pred"], "ckpt_loaded": st.ckpt_loaded}


def _assert_same(a, b):
    assert len(a["rounds"]) == len(b["rounds"]) == 3
    for ra, rb in zip(a["rounds"], b["rounds"]):
        assert torch.equal(ra.cpu().long(), rb.cpu().long())
    assert torch.equal(a["final"].cpu().long(), b["final"].cpu().long())


def test_a0_matches_original(monkeypatch, tmp_path):
    orig = _run_original(monkeypatch)
    monkeypatch.undo()
    fresh = _run_new(tmp_path, use_ckpt=True)       # trains and writes the checkpoint
    assert not fresh["ckpt_loaded"]
    _assert_same(orig, fresh)
    cached = _run_new(tmp_path, use_ckpt=True)      # reuses the checkpoint (SPEC §0.5)
    assert cached["ckpt_loaded"]
    _assert_same(orig, cached)
