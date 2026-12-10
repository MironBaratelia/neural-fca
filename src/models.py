from copy import copy
from time import perf_counter

import numpy as np
from scipy.special import erf, expit

from .concepts import bits, parents


class Network:
    def __init__(self, cs, y, seed, gated=False, init="semantic", activation="sigmoid"):
        if activation not in {"sigmoid", "relu", "gelu"}:
            raise ValueError(f"Unknown activation: {activation!r}")
        if init not in {"semantic", "random", "extent ratio"}:
            raise ValueError(f"Unknown initialisation: {init!r}")
        self.cs = sorted(cs, key=lambda c: (len(c.intent), c.intent))
        self.parents = parents(self.cs)
        self.inputs = [
            tuple(i for i in c.intent if not any(i in self.cs[p].intent for p in ps))
            for c, ps in zip(self.cs, self.parents)
        ]
        self.groups = [
            np.array([i for i, c in enumerate(self.cs) if len(c.intent) == size])
            for size in sorted({len(c.intent) for c in self.cs})
        ]
        self.gated = gated
        self.activation = activation
        n = len(cs)
        self.mask = np.zeros((max(max(c.intent) for c in cs) + 1, n))
        self.edge = np.zeros((n, n))
        w = self.mask.copy()
        e = self.edge.copy()
        pos = bits(y == 1)
        out = np.empty(n)
        for j, (c, ps, attrs) in enumerate(zip(self.cs, self.parents, self.inputs)):
            self.mask[list(attrs), j] = 1
            w[list(attrs), j] = 1
            self.edge[list(ps), j] = 1
            for i in ps:
                a = self.cs[i].extent
                e[i, j] = (
                    a.bit_count() / c.extent.bit_count()
                    if init == "extent ratio"
                    else (a & c.extent).bit_count() / a.bit_count()
                )
            p = (pos & c.extent).bit_count() / c.extent.bit_count()
            out[j] = 2 * p - 1
        if init == "random":
            rng = np.random.default_rng(seed)
            w = rng.normal(0, 0.3, w.shape) * self.mask
            e = rng.normal(0, 0.3, e.shape) * self.edge
            out = rng.normal(0, 0.3, n)
        self.params = [w, e, np.full(n, -0.5), out, np.zeros(1)]
        if gated:
            self.params.append(np.full(n, np.log(9.0)))

    @property
    def size(self):
        return int(self.mask.sum() + self.edge.sum()) + sum(
            v.size for v in self.params[2:]
        )

    def forward(self, x, omit=None):
        w, e, b, out, bias = self.params[:5]
        x = x[:, : len(w)]
        a = x @ w + b
        gate = expit(self.params[5]) if self.gated else np.ones(len(b))
        raw = np.zeros_like(a)
        h = np.zeros_like(a)
        for ids in self.groups:
            z = a[:, ids] + h @ e[:, ids]
            if self.activation == "sigmoid":
                raw[:, ids] = expit(z)
            elif self.activation == "gelu":
                raw[:, ids] = 0.5 * z * (1 + erf(z / np.sqrt(2)))
            else:
                raw[:, ids] = np.maximum(z, 0)
            h[:, ids] = raw[:, ids] * gate[ids]
            if omit in ids:
                h[:, omit] = 0
        return h @ out + bias, h, raw, gate

    def prune(self, keep):
        net = copy(self)
        net.cs = [self.cs[i] for i in keep]
        index = {i: j for j, i in enumerate(keep)}
        net.parents = [
            tuple(index[p] for p in self.parents[i] if p in index) for i in keep
        ]
        net.inputs = [self.inputs[i] for i in keep]
        net.mask = self.mask[:, keep]
        net.edge = self.edge[np.ix_(keep, keep)]
        net.groups = [np.flatnonzero(np.isin(keep, ids)) for ids in self.groups]
        net.groups = [ids for ids in net.groups if ids.size]
        w, e, b, out, bias = self.params[:5]
        net.params = [
            w[:, keep],
            e[np.ix_(keep, keep)],
            b[keep],
            out[keep],
            bias.copy(),
        ]
        if self.gated:
            net.params.append(self.params[5][keep])
        return net

    def loss_grad(self, x, y, penalty):
        x = x[:, : len(self.mask)]
        logits, h, raw, gate = self.forward(x)
        d = (expit(logits) - y) / len(y)
        dh = d[:, None] * self.params[3]
        dz = np.zeros_like(h)
        dg = np.zeros_like(gate)
        for ids in reversed(self.groups):
            r = raw[:, ids]
            if self.activation == "sigmoid":
                slope = r * (1 - r)
            elif self.activation == "gelu":
                z = (
                    x @ self.params[0][:, ids]
                    + self.params[2][ids]
                    + h @ self.params[1][:, ids]
                )
                slope = 0.5 * (1 + erf(z / np.sqrt(2))) + z * np.exp(
                    -z * z / 2
                ) / np.sqrt(2 * np.pi)
            else:
                slope = r > 0
            if self.gated:
                dg[ids] = np.sum(dh[:, ids] * r, axis=0)
            dz[:, ids] = dh[:, ids] * gate[ids] * slope
            dh += dz[:, ids] @ self.params[1][:, ids].T
        grad = [
            x.T @ dz * self.mask,
            h.T @ dz * self.edge,
            dz.sum(axis=0),
            h.T @ d,
            np.array([d.sum()]),
        ]
        if self.gated:
            grad.append((dg + penalty / len(gate)) * gate * (1 - gate))
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        if self.gated:
            loss += penalty * gate.mean()
        return loss, grad

    def fit(self, x, y, xv, yv, epochs=5000, patience=1000, lr=0.01, penalty=0.01):
        start = perf_counter()
        avg = [np.zeros_like(p) for p in self.params]
        sq = [np.zeros_like(p) for p in self.params]
        best = (-np.inf, -1.0)
        curve = []
        for t in range(1, epochs + 1):
            _, grad = self.loss_grad(x, y, penalty)
            for j, (p, g) in enumerate(zip(self.params, grad)):
                avg[j] = 0.9 * avg[j] + 0.1 * g
                sq[j] = 0.999 * sq[j] + 0.001 * g * g
                if j in (0, 1, 3):
                    p *= 1 - lr * 0.01
                p -= (
                    lr
                    * avg[j]
                    / (1 - 0.9**t)
                    / (np.sqrt(sq[j] / (1 - 0.999**t)) + 1e-8)
                )
            vl = self.forward(xv)[0]
            val_loss = np.mean(np.logaddexp(0, vl) - yv * vl)
            if t == 1 or t % 25 == 0:
                tl = self.forward(x)[0]
                curve.append((t, np.mean(np.logaddexp(0, tl) - y * tl), val_loss))
            pred = vl >= 0
            denom = pred.sum() + yv.sum()
            f1 = 2 * np.count_nonzero(pred & (yv == 1)) / denom if denom else 0.0
            quality = (-val_loss, f1)
            if quality > best:
                best, best_t = quality, t
                checkpoint = [p.copy() for p in self.params]
            if t - best_t >= patience:
                break
        self.params = checkpoint
        return perf_counter() - start, best_t, best[1], -best[0], curve
