"""Write auditable final DenseBus scalar weights for weighted-sum runs.

The artifact is intentionally model-family agnostic: DenseTransformer exposes
pre/post matrices directly while EViKO exposes them through pre/post DenseBus.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import torch


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _as_list(value):
    return value.detach().float().cpu().tolist()


def _history_alpha(logits, depth, self_logits=None, prune_mask=None, temperature=1.0):
    rows = []
    for layer_idx in range(depth):
        if layer_idx == 0:
            rows.append({"layer": 0, "self": 1.0 if self_logits is not None else None, "history": []})
            continue
        history = logits[layer_idx, :layer_idx].detach().float()
        if prune_mask is not None:
            active = prune_mask[layer_idx, :layer_idx].detach().bool()
            history = history.masked_fill(~active, float("-inf"))
        if self_logits is None:
            alpha = torch.softmax(history / temperature, dim=0)
            rows.append({"layer": layer_idx, "self": None, "history": _as_list(alpha)})
        else:
            alpha = torch.softmax(
                torch.cat([self_logits[layer_idx:layer_idx + 1].detach().float(), history]) / temperature, dim=0
            )
            rows.append({"layer": layer_idx, "self": float(alpha[0]), "history": _as_list(alpha[1:])})
    return rows


def capture_dense_weight_scalars(model):
    """Return JSON-serializable weighted-sum state, or an explicit N/A record."""
    target = getattr(model, "transformer", model)
    if getattr(target, "dense_mix", None) == "mean":
        return {
            "status": "fixed_mean",
            "implementation": "densetransformer",
            "depth": int(getattr(target, "depth", 0)),
            "formula": "mean(history_0,...,history_{l-1})",
            "learned_scalars": False,
        }
    pre = getattr(target, "pre_dense_W", None)
    post = getattr(target, "post_dense_W", None)
    pre_self = getattr(target, "pre_dense_self_logit", None)
    post_self = getattr(target, "post_dense_self_logit", None)
    effective = target.effective_dense_weight_logits() if hasattr(target, "effective_dense_weight_logits") else None
    if effective is not None:
        pre, post = effective["pre_W"], effective["post_W"]
        pre_self, post_self = effective["pre_self"], effective["post_self"]
        temperature = float(effective["temperature"])
    else:
        temperature = 1.0
    if pre is not None and post is not None:
        depth = int(pre.shape[0])
        return {
            "status": "weighted_sum",
            "implementation": "densetransformer",
            "depth": depth,
            "self_source_enabled": pre_self is not None,
            "temperature": temperature,
            "scheduled_prior": None if effective is None else effective["schedule"],
            "pre": {
                "history_logits": _as_list(pre),
                "self_logits": None if pre_self is None else _as_list(pre_self),
                "alpha_by_target_layer": _history_alpha(pre, depth, pre_self, temperature=temperature),
            },
            "post": {
                "history_logits": _as_list(post),
                "self_logits": None if post_self is None else _as_list(post_self),
                "alpha_by_target_layer": _history_alpha(post, depth, post_self, temperature=temperature),
            },
        }

    pre_branch = getattr(model, "pre", None)
    post_branch = getattr(model, "post", None)
    pre_bus = getattr(pre_branch, "bus", None)
    post_bus = getattr(post_branch, "bus", None)
    if pre_bus is not None and post_bus is not None:
        depth = int(pre_bus.W.shape[0])
        return {
            "status": "weighted_sum",
            "implementation": "eviko_densebus",
            "depth": depth,
            "self_source_enabled": False,
            "pre": {
                "history_logits": _as_list(pre_bus.W),
                "prune_mask": _as_list(pre_bus.prune_mask),
                "alpha_by_target_layer": _history_alpha(
                    pre_bus.W, depth, prune_mask=pre_bus.prune_mask
                ),
            },
            "post": {
                "history_logits": _as_list(post_bus.W),
                "prune_mask": _as_list(post_bus.prune_mask),
                "alpha_by_target_layer": _history_alpha(
                    post_bus.W, depth, prune_mask=post_bus.prune_mask
                ),
            },
        }

    return {
        "status": "not_applicable",
        "reason": "model has no weighted-sum DenseBus scalar matrices",
    }


def capture_dense_weight_scalars_from_state_dict(state_dict):
    """Read the same artifact directly from a trainable-only checkpoint."""
    def first(*keys):
        for key in keys:
            if key in state_dict:
                return state_dict[key]
        return None

    pre = first("transformer.pre_dense_W", "pre_dense_W")
    post = first("transformer.post_dense_W", "post_dense_W")
    pre_self = first("transformer.pre_dense_self_logit", "pre_dense_self_logit")
    post_self = first("transformer.post_dense_self_logit", "post_dense_self_logit")
    if pre is not None and post is not None:
        depth = int(pre.shape[0])
        return {
            "status": "weighted_sum",
            "implementation": "densetransformer",
            "depth": depth,
            "self_source_enabled": pre_self is not None,
            "pre": {"history_logits": _as_list(pre),
                    "self_logits": None if pre_self is None else _as_list(pre_self),
                    "alpha_by_target_layer": _history_alpha(pre, depth, pre_self)},
            "post": {"history_logits": _as_list(post),
                     "self_logits": None if post_self is None else _as_list(post_self),
                     "alpha_by_target_layer": _history_alpha(post, depth, post_self)},
        }

    pre = first("pre.bus.W")
    post = first("post.bus.W")
    pre_prune = first("pre.bus.prune_mask")
    post_prune = first("post.bus.prune_mask")
    if pre is not None and post is not None:
        depth = int(pre.shape[0])
        return {
            "status": "weighted_sum",
            "implementation": "eviko_densebus",
            "depth": depth,
            "self_source_enabled": False,
            "pre": {"history_logits": _as_list(pre),
                    "prune_mask": None if pre_prune is None else _as_list(pre_prune),
                    "alpha_by_target_layer": _history_alpha(pre, depth, prune_mask=pre_prune)},
            "post": {"history_logits": _as_list(post),
                     "prune_mask": None if post_prune is None else _as_list(post_prune),
                     "alpha_by_target_layer": _history_alpha(post, depth, prune_mask=post_prune)},
        }

    return {
        "status": "not_applicable",
        "reason": "checkpoint has no weighted-sum DenseBus scalar matrices",
    }


def write_dense_weight_scalars(path, snapshots):
    """Atomically write all requested checkpoints into one separate artifact."""
    value = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "snapshots": snapshots,
    }
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
