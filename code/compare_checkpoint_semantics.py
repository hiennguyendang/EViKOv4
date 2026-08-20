#!/usr/bin/env python3
"""Compare checkpoints by semantic value, never by ``torch.save`` bytes.

This is deliberately broader than a model-state comparison.  An exact replay
also requires the optimizer, scheduler, training state and (when present) RNG
state to agree.  The serialized container can legitimately differ because a
temporary filename or pickle implementation differs; this tool compares the
loaded values instead.
"""
import argparse
import hashlib
import json
import sys

import numpy as np
import torch


def _tagged_digest(value):
    """Canonical SHA256 for nested checkpoint data."""
    h = hashlib.sha256()

    def add(tag, payload=b""):
        h.update(tag.encode("utf-8") + b"\0")
        h.update(payload + b"\0")

    def visit(obj):
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().cpu().contiguous()
            add("tensor", f"{tensor.dtype}|{list(tensor.shape)}".encode())
            add("bytes", tensor.numpy().tobytes())
        elif isinstance(obj, np.ndarray):
            array = np.ascontiguousarray(obj)
            add("ndarray", f"{array.dtype}|{list(array.shape)}".encode())
            add("bytes", array.tobytes())
        elif isinstance(obj, np.generic):
            add("numpy_scalar", repr(obj.item()).encode())
        elif isinstance(obj, dict):
            add("dict", str(len(obj)).encode())
            for key in sorted(obj, key=lambda item: repr(item)):
                visit(key)
                visit(obj[key])
        elif isinstance(obj, (list, tuple)):
            add(type(obj).__name__, str(len(obj)).encode())
            for item in obj:
                visit(item)
        elif isinstance(obj, bytes):
            add("bytes", obj)
        elif isinstance(obj, (str, int, float, bool)) or obj is None:
            add(type(obj).__name__, repr(obj).encode())
        else:
            raise TypeError(f"unsupported checkpoint value: {type(obj)!r}")

    visit(value)
    return h.hexdigest()


def _max_abs(a, b):
    if not (a.is_floating_point() or a.is_complex()):
        return None
    dtype = torch.complex128 if a.is_complex() else torch.float64
    return float((a.to(dtype) - b.to(dtype)).abs().max())


def _compare(a, b, path, differences, limit=100):
    """Record bounded, actionable differences; return whether values match."""
    if len(differences) >= limit:
        return False
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            differences.append({"path": path, "reason": "shape_or_dtype",
                                "a": f"{a.dtype}/{list(a.shape)}",
                                "b": f"{b.dtype}/{list(b.shape)}"})
            return False
        if not torch.equal(a.cpu(), b.cpu()):
            entry = {"path": path, "reason": "tensor_value"}
            max_abs = _max_abs(a, b)
            if max_abs is not None:
                entry["max_abs"] = max_abs
            differences.append(entry)
            return False
        return True
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            differences.append({"path": path, "reason": "ndarray_value"})
            return False
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        same = True
        keys_a, keys_b = set(a), set(b)
        for key in sorted(keys_a | keys_b, key=repr):
            child = f"{path}.{key!r}"
            if key not in a or key not in b:
                differences.append({"path": child, "reason": "missing_key"})
                same = False
            elif not _compare(a[key], b[key], child, differences, limit):
                same = False
        return same
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            differences.append({"path": path, "reason": "sequence_shape"})
            return False
        return all(_compare(x, y, f"{path}[{i}]", differences, limit)
                   for i, (x, y) in enumerate(zip(a, b)))
    if type(a) is not type(b) or a != b:
        differences.append({"path": path, "reason": "scalar_value",
                            "a": repr(a), "b": repr(b)})
        return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args()
    a = torch.load(args.a, map_location="cpu", weights_only=False)
    b = torch.load(args.b, map_location="cpu", weights_only=False)
    report = {"a_digest": _tagged_digest(a), "b_digest": _tagged_digest(b),
              "a_top_level_keys": sorted(a) if isinstance(a, dict) else None,
              "b_top_level_keys": sorted(b) if isinstance(b, dict) else None,
              "differences": []}
    _compare(a, b, "checkpoint", report["differences"])
    print(json.dumps(report, sort_keys=True))
    sys.exit(bool(report["differences"]))


if __name__ == "__main__":
    main()
