"""Local training and evaluation. This is the function a real worker calls each round."""

from dataclasses import dataclass

import torch
from torch import nn

from data import batch_stream, to_float


def restrict(logits, mask):
    """Keep only the classes each image's site can predict (mask from Dataset.label_mask).

    With site-owned label ranges this makes the shared output layer behave like separate
    per-site heads: a site's loss and predictions never involve another site's classes.
    """
    if mask is None:
        return logits
    return logits.masked_fill(~mask.to(logits.device), torch.finfo(logits.dtype).min)


def pick_device(preference="auto"):
    if preference != "auto":
        return torch.device(preference)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clone_state(state):
    return {k: v.detach().clone() for k, v in state.items()}


@dataclass
class LocalResult:
    state: dict             # weights after local training (on CPU)
    num_samples: int        # examples seen this round, used as the averaging weight
    mean_loss: float
    final_loss: float
    optimizer_state: dict   # kept by the worker between rounds (DiLoCo keeps inner state)


def make_optimizer(params, name="adamw", lr=1e-3, weight_decay=0.0):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


def local_train(model, global_state, dataset, steps, generator, batch_size=64,
                optimizer="adamw", lr=1e-3, weight_decay=0.0, optimizer_state=None,
                device="cpu", max_grad_norm=None, progress_callback=None):
    """Start from `global_state`, take `steps` optimizer steps on `dataset`, return the result.

    `generator` controls shuffling and augmentation, so a fixed seed gives a
    repeatable update. Pass `optimizer_state=None` for a fresh or rejoining worker.
    """
    model.load_state_dict(global_state)
    model.to(device).train()
    opt = make_optimizer(model.parameters(), optimizer, lr, weight_decay)
    if optimizer_state is not None:
        opt.load_state_dict(optimizer_state)
    loss_fn = nn.CrossEntropyLoss()
    batches = batch_stream(dataset, min(batch_size, len(dataset)), generator, train=True)
    total, last = 0.0, float("nan")
    for step in range(steps):
        x, y, mask = next(batches)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(restrict(model(x), mask), y)
        loss.backward()
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        opt.step()
        # Report completed optimizer steps so the coordinator can detect a stalled task.
        if progress_callback is not None:
            progress_callback(step + 1)
        last = loss.item()
        total += last
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return LocalResult(
        state=state,
        num_samples=steps * min(batch_size, len(dataset)),
        mean_loss=total / max(steps, 1),
        final_loss=last,
        optimizer_state=opt.state_dict(),
    )


@torch.no_grad()
def _score(model, state, dataset, device, batch_size, limit):
    """Summed loss, plus per-image correctness (bool, on CPU) for the first `limit` images."""
    model.load_state_dict(state)
    model.to(device).eval()
    n = len(dataset) if limit is None else min(limit, len(dataset))
    loss_sum, correct = 0.0, []
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        x = to_float(dataset.images[idx], dataset.mean, dataset.std).to(device)
        y = dataset.labels[idx].to(device)
        logits = restrict(model(x), dataset.label_mask(idx))
        loss_sum += loss_fn(logits, y).item()
        correct.append((logits.argmax(1) == y).cpu())
    return loss_sum, torch.cat(correct), n


def evaluate(model, state, dataset, device="cpu", batch_size=1000, limit=None):
    """Return (mean loss, accuracy). `limit` evaluates only the first N examples, for speed."""
    loss_sum, correct, n = _score(model, state, dataset, device, batch_size, limit)
    return loss_sum / n, correct.sum().item() / n


def evaluate_sites(model, state, dataset, device="cpu", batch_size=1000, limit=None):
    """Accuracy on each site's test images, plus their unweighted mean ("site_mean").

    Returns None for single-site data. Each site is scored only on its own classes, as a
    hospital that knows its own modality would use the model.
    """
    if dataset.groups is None:
        return None
    _, correct, n = _score(model, state, dataset, device, batch_size, limit)
    groups = dataset.groups[:n]
    sites = {name: correct[groups == site].float().mean().item()
             for site, name in enumerate(dataset.group_names) if (groups == site).any()}
    sites["site_mean"] = sum(sites.values()) / len(sites)
    return sites
