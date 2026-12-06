"""C6: bounded training buffer (SPEC §4.6).

Training pool = all of X0 (always kept, true labels) ∪ an accepted-sample reservoir capped at
N_max = buffer_mult · |X0|. The reservoir is class-stratified: each predicted class c keeps a quota
q_c = floor(N_max · n_c / N), where n_c is the number of accepted samples of class c seen so far and
N = Σ n_c, so the reservoir preserves the predicted class ratio of everything accepted. Within a class,
Algorithm R keeps every seen sample with equal probability.

Before the cap binds (N ≤ N_max) every sample is kept, in arrival order, so the pool is identical to the
unbounded pool (tests/test_buffer.py). RNG: own default_rng(seed + BUFFER_RNG_OFFSET).
"""
from __future__ import annotations

import numpy as np
import torch

BUFFER_RNG_OFFSET = 303


class StratifiedReservoir:
    def __init__(self, cap: int, seed: int):
        self.cap = int(cap)
        self.rng = np.random.default_rng(seed + BUFFER_RNG_OFFSET)
        self.x: torch.Tensor | None = None
        self.y: torch.Tensor | None = None
        self.seen = {0: 0, 1: 0}
        self.evicted = 0

    def __len__(self) -> int:
        return 0 if self.y is None else len(self.y)

    def _quota(self, c: int) -> int:
        n = self.seen[0] + self.seen[1]
        return self.cap if n == 0 else int(self.cap * self.seen[c] // n)

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if len(y) == 0:
            return
        y = y.long()
        if self.x is None:
            self.x, self.y = x[:0].clone(), y[:0].clone()
        n_new = len(y)
        # fast path: cap cannot bind yet -> keep everything, in order (identical to unbounded)
        if self.seen[0] + self.seen[1] + n_new <= self.cap:
            for c in (0, 1):
                self.seen[c] += int((y == c).sum())
            self.x = torch.cat((self.x, x.to(self.x.device)))
            self.y = torch.cat((self.y, y.to(self.y.device)))
            return
        # slow path: slots refer to an existing row (src 0) or a new row (src 1)
        slots = [(0, i) for i in range(len(self.y))]
        labels = self.y.cpu().numpy().tolist()
        pos = {0: [i for i, c in enumerate(labels) if c == 0], 1: [i for i, c in enumerate(labels) if c == 1]}
        for k, c in enumerate(y.cpu().numpy().tolist()):
            self.seen[c] += 1
            q = self._quota(c)
            if len(pos[c]) < q:
                pos[c].append(len(slots))
                slots.append((1, k))
                labels.append(c)
            else:
                j = int(self.rng.integers(0, self.seen[c]))       # Algorithm R
                if j < len(pos[c]):
                    slots[pos[c][j]] = (1, k)
                self.evicted += 1
        # quotas move with the class mix: trim any class above its quota (random eviction)
        drop = set()
        for c in (0, 1):
            excess = len(pos[c]) - self._quota(c)
            if excess > 0:
                drop.update(self.rng.choice(pos[c], size=excess, replace=False).tolist())
                self.evicted += excess
        keep = [i for i in range(len(slots)) if i not in drop]
        old_idx = [slots[i][1] for i in keep if slots[i][0] == 0]
        new_idx = [slots[i][1] for i in keep if slots[i][0] == 1]
        src = np.array([slots[i][0] for i in keep])
        xs = torch.empty((len(keep),) + tuple(x.shape[1:]), dtype=x.dtype, device=self.x.device)
        ys = torch.empty(len(keep), dtype=torch.long, device=self.y.device)
        m_old, m_new = torch.as_tensor(src == 0), torch.as_tensor(src == 1)
        if old_idx:
            xs[m_old], ys[m_old] = self.x[torch.as_tensor(old_idx)], self.y[torch.as_tensor(old_idx)]
        if new_idx:
            xs[m_new] = x[torch.as_tensor(new_idx)].to(xs.device)
            ys[m_new] = y[torch.as_tensor(new_idx)].to(ys.device)
        self.x, self.y = xs, ys
