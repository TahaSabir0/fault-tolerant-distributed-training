"""Combining worker updates on the coordinator.

An update is a pseudo-gradient: delta = global - local (the direction the
worker's local training moved, negated, so it acts like a gradient).

OuterOptimizer("avg")      lr=1, no momentum: new global = weighted mean of local
                           models. This is FedAvg / local SGD.
OuterOptimizer("nesterov") DiLoCo: SGD with Nesterov momentum on the averaged
                           pseudo-gradient (paper defaults lr=0.7, momentum=0.9).

Multi-site runs: each site trains only its own rows of the output layer (its classes), so
the other sites' updates are exactly zero there. Averaging those zeros in would shrink each
site's head update by its share of the round. Instead, every output row is averaged only
over the updates that own it (`owned`: one bool mask over classes per update, or None for
an update that owns every row). All other weights are averaged as usual.
"""

import torch

HEAD_PARAMS = ("classifier.3.weight", "classifier.3.bias")   # SmallCNN output layer, one row per class


def pseudo_gradient(global_state, local_state):
    return {k: global_state[k] - local_state[k] for k in global_state}


def weighted_mean(deltas, weights, owned=None):
    if not deltas:
        raise ValueError("no updates to combine")
    total = float(sum(weights))
    keys = deltas[0].keys()
    mean = {k: sum(d[k] * (w / total) for d, w in zip(deltas, weights)) for k in keys}
    if owned is None or all(o is None for o in owned):
        return mean
    for k in HEAD_PARAMS:
        if k not in mean:
            continue
        rows = mean[k].shape[0]
        masks = [torch.ones(rows, dtype=torch.bool) if o is None else o.bool() for o in owned]
        row_total = sum(w * m.double() for w, m in zip(weights, masks))
        shape = (rows,) + (1,) * (mean[k].dim() - 1)
        mean[k] = sum(d[k] * torch.where(row_total > 0, w * m.double() / row_total.clamp(min=1e-12), 0.0)
                      .to(d[k].dtype).view(shape) for d, w, m in zip(deltas, weights, masks))
    return mean


class OuterOptimizer:
    def __init__(self, kind="nesterov", lr=None, momentum=None):
        if kind not in ("avg", "nesterov"):
            raise ValueError(f"unknown outer optimizer {kind!r}")
        self.kind = kind
        self.lr = lr if lr is not None else (1.0 if kind == "avg" else 0.7)
        self.momentum = momentum if momentum is not None else (0.0 if kind == "avg" else 0.9)
        self.buffer = None

    def step(self, global_state, deltas, weights, owned=None):
        """Return the new global state. Does not modify `global_state`.

        `owned`: optional per-update bool masks over output classes (see module docstring).
        """
        g = weighted_mean(deltas, weights, owned)
        if self.momentum == 0.0:
            update = g
        else:
            if self.buffer is None:
                self.buffer = {k: torch.zeros_like(v) for k, v in g.items()}
            # Same form as torch.optim.SGD(nesterov=True).
            self.buffer = {k: self.momentum * self.buffer[k] + g[k] for k in g}
            update = {k: g[k] + self.momentum * self.buffer[k] for k in g}
        return {k: global_state[k] - self.lr * update[k] for k in global_state}

    def state_dict(self):
        return {"kind": self.kind, "lr": self.lr, "momentum": self.momentum,
                "buffer": None if self.buffer is None else {k: v.clone() for k, v in self.buffer.items()}}

    def load_state_dict(self, saved):
        self.kind, self.lr, self.momentum = saved["kind"], saved["lr"], saved["momentum"]
        self.buffer = None if saved["buffer"] is None else {k: v.clone() for k, v in saved["buffer"].items()}
