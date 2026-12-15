"""Model/update files and the coordinator's combine step, using only the standard library.

The coordinator VM has no torch or numpy, so everything it needs is here, in plain
Python. Copy this one file next to coordinator/core.py.

File format: safetensors (https://huggingface.co/docs/safetensors). Layout:
    8 bytes  little-endian uint64 header length N
    N bytes  JSON header: {"tensor name": {"dtype": "F32", "shape": [...], "data_offsets": [a, b]},
                           "__metadata__": {string: string}}
    rest     raw little-endian tensor bytes
Workers write it with torch (ml/worker_task.py); the coordinator reads it here.
Any tool (safetensors, torch, numpy) can open the files for debugging.

The coordinator works with "flat" models: {name: (shape, array('f'))}.
"""

import json
import math
import statistics
import struct
import sys
from array import array

DTYPE_BYTES = {"F32": 4, "F16": 2}


# ---------- reading and writing ----------

def read_file(data):
    """bytes -> (tensors {name: (shape, array('f'))}, metadata {str: str})."""
    if len(data) < 8:
        raise ValueError("file too short")
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len > len(data) - 8 or header_len > 10_000_000:
        raise ValueError("bad header length")
    header = json.loads(data[8:8 + header_len])
    body = memoryview(data)[8 + header_len:]
    metadata = header.pop("__metadata__", {}) or {}
    tensors = {}
    for name, info in header.items():
        dtype, shape = info["dtype"], info["shape"]
        start, end = info["data_offsets"]
        count = math.prod(shape)
        if dtype not in DTYPE_BYTES or end - start != count * DTYPE_BYTES[dtype] or end > len(body):
            raise ValueError(f"bad tensor entry {name!r}")
        raw = body[start:end]
        if dtype == "F32":
            values = array("f")
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
        else:
            values = array("f", struct.unpack(f"<{count}e", raw))
        tensors[name] = (list(shape), values)
    return tensors, metadata


def write_file(tensors, metadata=None):
    """(tensors {name: (shape, array('f'))}, metadata) -> bytes, always F32."""
    header, chunks, offset = {}, [], 0
    for name in sorted(tensors):
        shape, values = tensors[name]
        if len(values) != math.prod(shape):
            raise ValueError(f"shape mismatch for {name!r}")
        raw = array("f", values)
        if sys.byteorder != "little":
            raw.byteswap()
        raw = raw.tobytes()
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)   # safetensors aligns the body to 8 bytes
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks)


# ---------- checks ----------

REQUIRED_METADATA = ("worker_id", "round_id", "base_version", "num_samples")
# SmallCNN output layer: one row per class. In multi-site runs a worker trains only the rows
# of its own sites' classes and lists them in the "owned_classes" metadata, e.g. "0-8,24-27".
HEAD_PARAMS = ("classifier.3.weight", "classifier.3.bias")


def format_classes(indices):
    """Sorted class indices -> compact ranges, e.g. [0, 1, 2, 5] -> "0-2,5"."""
    parts, indices = [], sorted(indices)
    start = prev = None
    for i in indices + [None]:
        if start is not None and i == prev + 1:
            prev = i
            continue
        if start is not None:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = i
    return ",".join(parts)


def parse_classes(text):
    """Inverse of format_classes. None or "" (no metadata) means the update owns every row."""
    if not text:
        return None
    owned = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        owned.update(range(int(low), int(high or low) + 1))
    return owned


def check_update(tensors, metadata, model, current_version):
    """Return None if the update can be used, otherwise a rejection reason."""
    missing = [k for k in REQUIRED_METADATA if k not in metadata]
    if missing:
        return f"missing metadata {missing}"
    if int(metadata["base_version"]) != current_version:
        return f"stale: trained from v{metadata['base_version']}, current is v{current_version}"
    if int(metadata["num_samples"]) < 1:
        return "num_samples must be positive"
    if set(tensors) != set(model):
        return "tensor names do not match the model"
    owned = parse_classes(metadata.get("owned_classes"))
    head = next((name for name in HEAD_PARAMS if name in model), None)
    if owned is not None and (head is None or min(owned) < 0 or max(owned) >= model[head][0][0]):
        return "owned_classes outside the output layer"
    for name, (shape, values) in tensors.items():
        if shape != model[name][0]:
            return f"shape mismatch for {name}"
        if not all(math.isfinite(v) for v in values):
            return "non-finite values"
    return None


def norm(tensors):
    return math.sqrt(sum(v * v for _, values in tensors.values() for v in values))


def screen_norms(norms, history, max_ratio=10.0, absolute_max=1e4):
    """norms: {worker_id: norm}. Same rule as guardrails.UpdateScreen. Returns {worker_id: reason}."""
    if len(norms) >= 3:
        reference = statistics.median(norms.values())
    elif history:
        reference = statistics.median(history)
    else:
        reference = None
    rejected = {}
    for worker_id, n in norms.items():
        if n > absolute_max:
            rejected[worker_id] = f"norm {n:.3g} above absolute max"
        elif reference and n > max_ratio * reference:
            rejected[worker_id] = f"norm {n:.3g} > {max_ratio}x median {reference:.3g}"
    return rejected


# ---------- combine ----------

def combine(model, updates, momentum_buffer=None, outer="nesterov", lr=None, momentum=None):
    """Apply accepted updates to the global model.

    model:    {name: (shape, array('f'))} current global weights
    updates:  list of (tensors, num_samples) or (tensors, num_samples, owned_classes);
              tensors are pseudo-gradients (base - local). owned_classes (a set, or None for
              all) limits which output-layer rows the update is averaged into.
    momentum_buffer: same structure as model, or None on the first round
    outer:    "nesterov" (DiLoCo: lr 0.7, momentum 0.9) or "avg" (FedAvg: lr 1, no momentum)
    Returns (new_model, new_momentum_buffer). Matches aggregate.OuterOptimizer exactly.
    """
    if not updates:
        raise ValueError("no updates to combine")
    lr = lr if lr is not None else (0.7 if outer == "nesterov" else 1.0)
    momentum = momentum if momentum is not None else (0.9 if outer == "nesterov" else 0.0)
    updates = [(u[0], u[1], u[2] if len(u) > 2 else None) for u in updates]
    total = float(sum(n for _, n, _ in updates))
    any_owned = any(owned is not None for _, _, owned in updates)
    new_model, new_buffer = {}, {}
    for name, (shape, weights) in model.items():
        mean = array("f", bytes(4 * len(weights)))
        if any_owned and name in HEAD_PARAMS:
            # Average each class row only over the updates that own it.
            rows = shape[0]
            width = len(weights) // rows
            row_total = [sum(n for _, n, owned in updates if owned is None or r in owned) for r in range(rows)]
            for tensors, n, owned in updates:
                scales = [n / row_total[r] if row_total[r] and (owned is None or r in owned) else 0.0
                          for r in range(rows)]
                delta = tensors[name][1]
                mean = array("f", (m + scales[i // width] * d for i, (m, d) in enumerate(zip(mean, delta))))
        else:
            for tensors, n, _ in updates:
                scale = n / total
                delta = tensors[name][1]
                mean = array("f", (m + scale * d for m, d in zip(mean, delta)))
        if momentum:
            old = momentum_buffer[name][1] if momentum_buffer else array("f", bytes(4 * len(weights)))
            buf = array("f", (momentum * b + g for b, g in zip(old, mean)))
            step = (g + momentum * b for g, b in zip(mean, buf))
            new_buffer[name] = (shape, buf)
        else:
            step = mean
        new_model[name] = (shape, array("f", (w - lr * s for w, s in zip(weights, step))))
    return new_model, (new_buffer or None)
