"""--deploy (run 6): prequential online adaptation on the deployment traffic never trains on its labels."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.config import parse_config  # noqa: E402
from ueft.data import load_dataset  # noqa: E402
from ueft.loop import deploy_phase, online_phase  # noqa: E402


@pytest.mark.parametrize("arm", ["A0", "A5"])
def test_deploy_ignores_labels(arm):
    d = load_dataset("nsl")
    cfg = parse_config(["--preset", arm, "--dataset", "nsl", "--seeds", "5009", "--epochs", "1", "--no_ckpt",
                        "--stream_limit", "500", "--sample_interval", "500"])
    st = online_phase(cfg, d.x_train[:20000], d.y_train[:20000], 5009, torch.device("cpu"), log=lambda *a: None)
    n_stream_rounds = len(st.rounds)
    x, y = d.x_test[:1000], d.y_test[:1000]
    st2 = copy.deepcopy(st)
    rng_np, rng_t = np.random.get_state(), torch.get_rng_state()
    f1 = deploy_phase(cfg, st, x, y, torch.device("cpu"), log=lambda *a: None)
    np.random.set_state(rng_np)
    torch.set_rng_state(rng_t)
    y_fake = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))]
    f2 = deploy_phase(cfg, st2, x, y_fake, torch.device("cpu"), log=lambda *a: None)
    p1 = torch.cat(st.round_preds[n_stream_rounds:]).numpy()
    p2 = torch.cat(st2.round_preds[n_stream_rounds:]).numpy()
    assert len(p1) == 1000 and np.array_equal(p1, p2)        # same predictions whatever the labels are
    assert len(st.deploy_rounds) == 2 and len(st.rounds) == n_stream_rounds   # stream log untouched
    assert f1["tp"] + f1["fp"] + f1["tn"] + f1["fn"] == 1000
    cfg.review_budget = 0.1
    with pytest.raises(ValueError):
        deploy_phase(cfg, st, x, y, torch.device("cpu"))
