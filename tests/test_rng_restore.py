"""Checkpoint RNG restore: the RNG stream continues exactly, also when the checkpoint is loaded onto a GPU."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ueft.loop import _rng_state, _set_rng_state  # noqa: E402


def _draw():
    return torch.rand(3).tolist(), np.random.rand(3).tolist(), random.random()


def _roundtrip(tmp_path, map_location):
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    p = tmp_path / "ck.pt"
    torch.save({"rng": _rng_state()}, p)
    expected = _draw()
    _draw()                                                   # move the streams on
    _set_rng_state(torch.load(p, map_location=map_location, weights_only=False)["rng"])
    assert _draw() == expected


def test_rng_restore_cpu(tmp_path):
    _roundtrip(tmp_path, "cpu")


def test_rng_restore_state_on_other_device(tmp_path, monkeypatch):
    """torch.load(map_location=cuda) leaves the ByteTensor state on the GPU; simulate a non-CPU copy."""
    st = _rng_state()
    moved = {**st, "torch": st["torch"].clone()}
    calls = []
    real_cpu = torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: (calls.append(1), real_cpu(self))[1])
    _set_rng_state(moved)
    assert calls, "_set_rng_state must move the RNG state to the CPU before restoring it"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rng_restore_cuda(tmp_path):
    _roundtrip(tmp_path, "cuda")
