"""Runtime-only HuggingFace ViT-L checkpoint adapter for the 80GB queue.

The 3DINO training entrypoint never activates this patch. It is enabled only
when Python launches the ImageNet ViT-L DenseTransformer entrypoint, keeping
the already-running native 3DINO seed group byte-for-byte on its recorded code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


_TRAIN_SCRIPT = "/code/baselines/densetransformer/train.py"
_VITL_CHECKPOINT = "vit_large_patch16_224_orig_in21k.bin"


def _is_vitl_entrypoint() -> bool:
    try:
        script = Path(sys.argv[0]).resolve().as_posix()
    except (OSError, RuntimeError):
        return False
    return script.endswith(_TRAIN_SCRIPT)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record_overlay(path: Path) -> None:
    manifest_name = os.environ.get("EVK_RUN_MANIFEST")
    if not manifest_name:
        return
    manifest_path = Path(manifest_name)
    if not manifest_path.is_file():
        raise RuntimeError(f"EVK_RUN_MANIFEST does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("runtime", {})["compatibility_overlay"] = {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "purpose": "Convert HuggingFace ViT-L/16 state keys to the loader's timm-style names",
        "conversion": "concatenate Q/K/V projections; discard unused pooler tensors",
    }
    fd, temp_name = tempfile.mkstemp(prefix="run_manifest.", suffix=".tmp", dir=manifest_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_name, manifest_path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _convert_hf_vitl_state_dict(state_dict, torch):
    """Return the strict bare state-dict layout expected by DenseTransformer."""
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"ViT-L checkpoint must be a bare mapping, got {type(state_dict).__name__}")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor)
               for key, value in state_dict.items()):
        raise RuntimeError("ViT-L checkpoint contains non-string keys or non-tensor values")

    required = {
        "embeddings.cls_token": "cls_token",
        "embeddings.position_embeddings": "pos_embed",
        "embeddings.patch_embeddings.projection.weight": "patch_embed.proj.weight",
        "embeddings.patch_embeddings.projection.bias": "patch_embed.proj.bias",
        "layernorm.weight": "norm.weight",
        "layernorm.bias": "norm.bias",
    }
    consumed = set()
    converted = {}
    for source, target in required.items():
        if source not in state_dict:
            raise RuntimeError(f"ViT-L checkpoint is missing required key {source}")
        converted[target] = state_dict[source]
        consumed.add(source)

    # Pooler output is not used by the CLS classifier and has no counterpart in
    # the 3D DenseTransformer model. Record its exclusion in the run manifest.
    pooler_keys = {"pooler.dense.weight", "pooler.dense.bias"}
    for key in pooler_keys & state_dict.keys():
        consumed.add(key)

    block_pattern = re.compile(r"^encoder\.layer\.(\d+)\.(.+)$")
    block_parts: dict[int, dict[str, object]] = {}
    for source, value in state_dict.items():
        if source in consumed:
            continue
        match = block_pattern.match(source)
        if not match:
            raise RuntimeError(f"unrecognized ViT-L checkpoint key: {source}")
        block_idx = int(match.group(1))
        suffix = match.group(2)
        parts = block_parts.setdefault(block_idx, {})
        if suffix in parts:
            raise RuntimeError(f"duplicate ViT-L block tensor: {source}")
        parts[suffix] = value
        consumed.add(source)

    expected_indices = set(range(24))
    if set(block_parts) != expected_indices:
        raise RuntimeError(
            f"ViT-L checkpoint block indices mismatch: expected 0..23, got {sorted(block_parts)}"
        )

    for block_idx in range(24):
        parts = block_parts[block_idx]
        def take(suffix: str):
            if suffix not in parts:
                raise RuntimeError(f"ViT-L block {block_idx} is missing {suffix}")
            return parts[suffix]

        target_prefix = f"blocks.{block_idx}."
        converted[target_prefix + "norm1.weight"] = take("layernorm_before.weight")
        converted[target_prefix + "norm1.bias"] = take("layernorm_before.bias")
        converted[target_prefix + "norm2.weight"] = take("layernorm_after.weight")
        converted[target_prefix + "norm2.bias"] = take("layernorm_after.bias")

        for tensor_kind in ("weight", "bias"):
            qkv = [
                take(f"attention.attention.{name}.{tensor_kind}")
                for name in ("query", "key", "value")
            ]
            converted[target_prefix + f"attn.qkv.{tensor_kind}"] = torch.cat(qkv, dim=0)
            converted[target_prefix + f"attn.proj.{tensor_kind}"] = take(
                f"attention.output.dense.{tensor_kind}"
            )
            converted[target_prefix + f"mlp.fc1.{tensor_kind}"] = take(
                f"intermediate.dense.{tensor_kind}"
            )
            converted[target_prefix + f"mlp.fc2.{tensor_kind}"] = take(
                f"output.dense.{tensor_kind}"
            )

    if len(consumed) != len(state_dict):
        raise RuntimeError("ViT-L checkpoint conversion did not account for every source key")
    return converted


if _is_vitl_entrypoint():
    import torch

    _overlay_path = Path(__file__).resolve()
    _record_overlay(_overlay_path)
    _original_torch_load = torch.load

    def _torch_load_with_vitl_conversion(*args, **kwargs):
        loaded = _original_torch_load(*args, **kwargs)
        source = args[0] if args else kwargs.get("f")
        if isinstance(source, (str, bytes, os.PathLike)):
            try:
                source_path = Path(source).resolve()
            except (OSError, RuntimeError, TypeError):
                return loaded
            if source_path.name == _VITL_CHECKPOINT:
                return _convert_hf_vitl_state_dict(loaded, torch)
        return loaded

    torch.load = _torch_load_with_vitl_conversion
