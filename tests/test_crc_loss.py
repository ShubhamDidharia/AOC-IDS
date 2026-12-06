"""Backbone copied verbatim: CRC loss and AE equal utils.py; metrics sanity."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import utils  # noqa: E402
from ueft import backbone  # noqa: E402
from ueft.metrics import ece_confidence, final_metrics, from_counts  # noqa: E402


def test_crc_loss_equals_original():
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(128, 32, generator=g)
    labels = (torch.rand(128, generator=g) > 0.5).long()
    for tem in (0.02, 0.1):
        a = utils.CRCLoss("cpu", tem)(feats, labels)
        b = backbone.CRCLoss("cpu", tem)(feats, labels)
        assert torch.equal(a, b)


def test_ae_equals_original():
    for d in (121, 196):
        torch.manual_seed(1)
        a = utils.AE(d)
        torch.manual_seed(1)
        b = backbone.AE(d)
        x = torch.rand(10, d)
        for oa, ob in zip(a(x), b(x)):
            assert torch.equal(oa, ob)


def test_metrics_counts():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 1, 0, 1, 1, 0, 1])
    m = final_metrics(y, p, p.astype(float), np.ones(7))
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 1, 2, 1)
    assert abs(m["fpr"] - 1 / 3) < 1e-12
    assert m == {**m, **from_counts(3, 1, 2, 1)}
    # perfectly calibrated confidences -> ECE 0
    assert ece_confidence(np.full(4, 0.5), np.array([1, 0, 1, 0])) == 0.0
