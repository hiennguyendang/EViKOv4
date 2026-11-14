"""Fail-closed SuPreM checkpoint coverage check for the stage-level encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone


HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
CODE = os.path.dirname(BASELINES)
sys.path.insert(0, BASELINES)
sys.path.insert(0, HERE)

from src.stage_model import StageSwinClassifier  # noqa: E402


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_manifest(path: str, manifest: dict) -> None:
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    if not os.path.isfile(args.pretrained_path):
        raise FileNotFoundError(args.pretrained_path)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    manifest = {
        "schema_version": 1,
        "status": "RUNNING",
        "started_at": utc_now(),
        "checkpoint": {
            "path": args.pretrained_path,
            "size_bytes": os.path.getsize(args.pretrained_path),
            "sha256": sha256_file(args.pretrained_path),
        },
        "expected_encoder": {
            "stage_widths": [48, 96, 192, 384, 768],
            "block_depths": [2, 2, 2, 2],
            "encoder_impl": "swin.src.model.SwinTransformer",
            "decoder_used": False,
            "complete_frozen_parameter_load_required": True,
        },
        "load_audit": None,
        "block_reason": None,
    }
    write_manifest(manifest_path, manifest)
    try:
        model = StageSwinClassifier(
            pretrained_path=args.pretrained_path,
            dense_mix="concat",
            prompt_mode="none",
        )
        audit = getattr(model, "pretrain_load_audit", None)
        if not isinstance(audit, dict):
            raise RuntimeError("stage model did not create a pretrained-load audit")
        if audit.get("backbone_random_fallback") is not False:
            raise RuntimeError("stage model reports random encoder fallback")
        if audit.get("missing_parameter_count") != 0:
            raise RuntimeError("stage encoder checkpoint coverage is incomplete")
        manifest["load_audit"] = audit
        manifest["status"] = "PASS"
    except Exception as exc:
        manifest["status"] = "BLOCKED"
        manifest["block_reason"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = utc_now()
        write_manifest(manifest_path, manifest)
        print(f"BLOCKED {manifest['block_reason']}", flush=True)
        return 2

    manifest["finished_at"] = utc_now()
    write_manifest(manifest_path, manifest)
    print("PASS complete SuPreM stage encoder checkpoint load", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
