"""Train many small sparse-trajectory MLPs at once (same model, loss and optimiser
as train.py; weights of all models are stacked along the first axis)."""
from __future__ import annotations
import math
import numpy as np
import torch

HID = 64


def design(z, m):
    """17 inputs of SparseTrajectoryEncoder: 8 padded times, 8 padded values, target time."""
    x = np.zeros((len(z), 17), np.float32)
    x[:, :m] = np.arange(4 - m, 4)
    x[:, 8:8 + m] = z[:, 4 - m:4]
    x[:, 16] = 4.0
    return x


def _init(b, i, o, g):
    k = 1 / math.sqrt(i)
    return [((torch.rand(b, i, o, generator=g) * 2 - 1) * k).requires_grad_(),
            ((torch.rand(b, 1, o, generator=g) * 2 - 1) * k).requires_grad_()]


def _forward(p, x, drop, g):
    h = x
    for l in (0, 2):
        h = torch.nn.functional.silu(torch.baddbmm(p[l + 1], h, p[l]))
        if g is not None:
            keep = (torch.rand(h.shape, generator=g) >= drop).float() / (1 - drop)
            h = h * keep
    out = torch.baddbmm(p[5], h, p[4])
    return out[..., 0], out[..., 1].clamp(-8, 4)


def train(X, y, last, idx, lam, a, b, hetero, dropout, epochs=300, seed=0, snaps=(), Xall=None):
    """X (N,17), y, last (N): whole cohort. idx: list of training index arrays, one per model.
    lam, a, b, hetero, dropout: per-model arrays. Every model must need the same number of
    batches per epoch. Returns parameters and predictions at the requested epochs."""
    g = torch.Generator().manual_seed(seed)
    B = len(idx); n = np.array([len(i) for i in idx]); nb = int(math.ceil(n.max() / 128))
    assert (np.ceil(n / 128) == nb).all()
    X = torch.tensor(X); y = torch.tensor(y, dtype=torch.float32); last = torch.tensor(last, dtype=torch.float32)
    pad = torch.zeros(B, n.max(), dtype=torch.long); w = torch.zeros(B, n.max())
    for k, i in enumerate(idx):
        pad[k, :len(i)] = torch.tensor(i); w[k, :len(i)] = 1
    T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[:, None]
    lam, a, b, het = T(lam), T(a), T(b), T(hetero)
    dr = torch.tensor(np.asarray(dropout), dtype=torch.float32)[:, None, None]
    use_drop = bool((dr > 0).any())
    p = _init(B, 17, HID, g) + _init(B, HID, HID, g) + _init(B, HID, 2, g)
    opt = torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-5, foreach=True)
    out = {}
    for ep in range(1, epochs + 1):
        key = torch.rand(pad.shape, generator=g) + (1 - w) * 10  # padding sorts last
        order = key.argsort(1)
        for s in range(nb):
            sel = order[:, 128 * s:128 * (s + 1)]
            j = pad.gather(1, sel); ww = w.gather(1, sel)
            ww = ww / ww.sum(1, keepdim=True)
            mu, lv = _forward(p, X[j], dr, g if use_drop else None)
            e2 = (mu - y[j]) ** 2
            data = het * 0.5 * (lv + e2 * torch.exp(-lv)) + (1 - het) * e2
            r = mu - a * (b - last[j] - 0.5 * mu)     # dt = 1, mu = z4_hat - z3
            loss = (ww * (data + lam * r ** 2)).sum()  # models are independent
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in snaps:
            with torch.no_grad():
                out[ep] = _forward(p, X[None].expand(B, -1, -1), dr, None)[0].numpy().copy()
    return [q.detach() for q in p], out


def predict(p, X, dropout=0.0, samples=0, seed=0):
    X = torch.tensor(X); B = p[0].shape[0]
    with torch.no_grad():
        x = X[None].expand(B, -1, -1)
        if not samples:
            mu, lv = _forward(p, x, 0.0, None)
            return mu.numpy(), lv.numpy()
        g = torch.Generator().manual_seed(seed)
        o = [_forward(p, x, dropout, g) for _ in range(samples)]
        return np.stack([q[0].numpy() for q in o], -1), np.stack([q[1].numpy() for q in o], -1)
