#!/usr/bin/env python3
"""Backfill the dedicated weighted-sum scalar artifact from existing checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from dense_weight_artifact import (
    capture_dense_weight_scalars_from_state_dict,
    write_dense_weight_scalars,
)


def is_weighted(meta_path):
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return False
    kwargs = meta.get("model_kwargs", {})
    return kwargs.get("dense_mix", meta.get("dense_mix")) == "weighted_sum"


def snapshot(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    return capture_dense_weight_scalars_from_state_dict(state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/network-volume/hungph-data/evk/output")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    created = skipped = unavailable = 0
    for meta in sorted(Path(args.root).rglob("meta.json")):
        if not is_weighted(meta):
            continue
        out_dir = meta.parent
        destination = out_dir / "dense_weight_scalars.json"
        if destination.exists() and not args.overwrite:
            skipped += 1
            continue
        snapshots = {}
        for name, filename in (
            ("last_train_state", "last.pt"),
            ("best_acc", "best_acc.pt"),
            ("best_kappa", "best_kappa.pt"),
            ("best", "best.pt"),
        ):
            path = out_dir / filename
            if path.is_file():
                snapshots[name] = snapshot(path)
        if not any(value["status"] == "weighted_sum" for value in snapshots.values()):
            unavailable += 1
            print(f"UNAVAILABLE {out_dir}")
            continue
        write_dense_weight_scalars(str(destination), snapshots)
        created += 1
        print(f"CREATED {destination}")
    print(f"created={created} skipped={skipped} unavailable={unavailable}")


if __name__ == "__main__":
    main()
