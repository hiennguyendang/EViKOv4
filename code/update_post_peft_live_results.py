#!/usr/bin/env python3
"""Refresh the result block for the active post-PEFT R1 study queue."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get(
    "EVK_POST_PEFT_ROOT", ROOT / "output/server_80gb_20261008/post_peft_queue"
))
LIVE = Path(os.environ.get(
    "EVK_LIVE_RESULTS_MD", ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
))
BEGIN = "<!-- BEGIN POST PEFT R1 QUEUE RESULTS -->"
END = "<!-- END POST PEFT R1 QUEUE RESULTS -->"


def group(key, label, folder, prefix, seeds, kind="supervised"):
    return {"key": key, "label": label, "folder": folder, "prefix": prefix,
            "seeds": tuple(seeds), "kind": kind}


GROUPS = [
    group("moco_ssl", "ResNet18 + MoCo v2 self-supervised pretraining (100 epochs)",
          "resnet_moco", "resnet18_moco_ssl", [42], "ssl"),
    group("moco_linear", "ResNet18 MoCo + linear probe", "resnet_moco", "resnet18_moco_linear", [42]),
    group("moco_partial", "ResNet18 MoCo + partial fine-tuning (layer4 + head)",
          "resnet_moco", "resnet18_moco_partial_ft", [42]),
    group("moco_full", "ResNet18 MoCo + full fine-tuning", "resnet_moco", "resnet18_moco_full_ft", [42, 43, 44, 45, 46]),
    group("hybrid", "Native 3DINO + ConvPass + DA-VPT B2", "native_3dino", "3dino_convpass_davpt_b2_r1", [42, 43, 44, 45, 46]),
    group("lora_b2", "Native 3DINO + LoRA + DA-VPT B2", "native_3dino", "3dino_lora_davpt_b2_r1", [42]),
    group("adaptformer_b2", "Native 3DINO + AdaptFormer + DA-VPT B2", "native_3dino", "3dino_adaptformer_davpt_b2_r1", [42, 43, 44, 45, 46]),
    group("ssf_b2", "Native 3DINO + SSF + DA-VPT B2", "native_3dino", "3dino_ssf_davpt_b2_r1", [42]),
    group("3dino_no_adapter_b2", "Native 3DINO, no adapter + DA-VPT B2", "native_3dino", "3dino_no_adapter_davpt_b2_r1", [42, 43, 44, 45, 46]),
    group("3dino_weighted", "Native 3DINO + DenseBus weighted sum", "native_3dino", "3dino_densebus_weighted_sum_r1", [42, 43, 44, 45, 46]),
    group("3dino_concat", "Native 3DINO + DenseBus concat", "native_3dino", "3dino_densebus_concat_r1", [42, 43, 44, 45, 46]),
    group("3dino_concat_davpt_b2", "Native 3DINO + DenseBus concat + DA-VPT B2", "native_3dino", "3dino_densebus_concat_davpt_b2_r1", [42, 43, 44, 45, 46]),
    group("3dino_densebus_winner_dvpt", "Native 3DINO + test-selected DenseBus mix + DVPT", "native_3dino", "3dino_densebus_winner_dvpt_r1", [42, 43, 44]),
]


def run_dir(g, seed):
    return OUTPUT / g["folder"] / f"{g['prefix']}_seed{seed}"


def read_json(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def record(g, seed):
    path = run_dir(g, seed)
    meta = read_json(path / "meta.json")
    if g["kind"] == "ssl":
        done = all((path / name).is_file() for name in
                   ("encoder_q_only.pt", "final.pt", "meta.json", "checkpoint_manifest.json"))
        return {"path": path, "meta": meta, "metrics": {}, "done": done,
                "status": "DONE" if done else "PARTIAL" if path.exists() else "PENDING"}
    metrics_doc = read_json(path / "test_evaluation" / "test_metrics.json")
    metrics = metrics_doc.get("test_best_acc")
    if not isinstance(metrics, dict):
        metrics = metrics_doc.get("test_metrics", {}) if isinstance(metrics_doc.get("test_metrics"), dict) else {}
    checkpoint = (path / "best_acc.pt").is_file() or (path / "best.pt").is_file()
    done = bool(meta and metrics and checkpoint and (path / "run_manifest.json").is_file())
    status = "DONE" if done else "PARTIAL" if path.exists() else "PENDING"
    return {"path": path, "meta": meta, "metrics": metrics, "done": done, "status": status}


def fmt_pct(values):
    if not values:
        return "—"
    mean = statistics.mean(values) * 100
    return f"{mean:.2f}%" if len(values) == 1 else f"{mean:.2f} ± {statistics.stdev(values) * 100:.2f}%"


def fmt_count(values):
    if not values:
        return "—"
    return f"{round(statistics.mean(values)):,}".replace(",", ".")


def peak_allocated_memory(meta):
    memory = meta.get("peak_vram", {}) if isinstance(meta, dict) else {}
    if not isinstance(memory, dict):
        return None
    allocated = memory.get("allocated_gb", memory.get("alloc_gb", memory.get("peak_allocated_gib")))
    if allocated is None and isinstance(memory.get("allocated_bytes"), (int, float)):
        allocated = float(memory["allocated_bytes"]) / (1024 ** 3)
    allocated = float(allocated) if isinstance(allocated, (int, float)) else None
    return allocated


def managed_block():
    rows = []
    details = []
    for g in GROUPS:
        records = [record(g, seed) for seed in g["seeds"]]
        label = g["label"]
        complete = [item for item in records if item["done"]]
        metrics = [item["metrics"] for item in complete]
        acc = [float(item["accuracy"]) for item in metrics if isinstance(item.get("accuracy"), (int, float))]
        qwk = [float(item["kappa"]) for item in metrics if isinstance(item.get("kappa"), (int, float))]
        auc = [float(item["auc_macro"]) for item in metrics if isinstance(item.get("auc_macro"), (int, float))]
        params = [item["meta"].get("trainable_params", item["meta"].get("trainable_parameters"))
                  for item in complete]
        params = [int(value) for value in params if isinstance(value, (int, float))]
        total_params = [item["meta"].get("total_parameters", item["meta"].get("total_model_parameters"))
                        for item in complete]
        total_params = [int(value) for value in total_params if isinstance(value, (int, float))]
        param_text = fmt_count(params)
        total_param_text = fmt_count(total_params)
        allocated_peaks = [peak_allocated_memory(item["meta"]) for item in complete]
        allocated_peaks = [value for value in allocated_peaks if value is not None]
        peak_text = f"{statistics.mean(allocated_peaks):.2f} GiB" if allocated_peaks else "—"
        status = "DONE" if len(complete) == len(records) else (
            f"PARTIAL ({len(complete)}/{len(records)})" if complete or any(r["path"].exists() for r in records)
            else "PENDING"
        )
        done_seeds = ",".join(str(seed) for seed, item in zip(g["seeds"], records) if item["done"]) or "—"
        rows.append(
            f"| {label} | {','.join(map(str, g['seeds']))} | {done_seeds} | "
            f"{fmt_pct(acc)} | {fmt_pct(qwk)} | {fmt_pct(auc)} | "
            f"{param_text} | {total_param_text} | {peak_text} | {status} |"
        )
        for seed, item in zip(g["seeds"], records):
            best = (item["meta"].get("best_val_accuracy", item["meta"].get("best_val_acc")) if item["meta"] else None)
            best_text = f"{float(best):.4f}" if isinstance(best, (int, float)) else "—"
            details.append(
                f"| {label} | {seed} | `{item['path']}` | "
                f"{'✓' if item['done'] else '—'} | {best_text} | {item['status']} |"
            )
    lines = [
        BEGIN, "", "## Queued studies after native 3DINO PEFT (R1)", "",
        f"> Artifact root: `{OUTPUT}`. R1 data path is `/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy`; all supervised runs use validation-Accuracy checkpoint selection and test once.",
        "> Test Macro AUC is the macro average of one-vs-rest class AUCs from the same test checkpoint as the reported Accuracy/QWK. Peak VRAM reports PyTorch allocated memory. For MoCo SSL, trainable params count the query encoder and projector; total params also include the frozen EMA key encoder and projector.",
        "", "| Method | Target seeds | Completed seeds | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Total params | Peak VRAM allocated | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|", *rows, "",
        "### Run artifact audit", "",
        "`DONE` requires run metadata, a run manifest, a selected checkpoint and the expected completion artifacts. The 100-epoch MoCo pretraining row requires `encoder_q_only.pt`, `final.pt`, metadata and checkpoint hashes.",
        "", "| Method | Seed | Output folder | Complete | Best validation Accuracy | Status |",
        "|---|---:|---|---|---:|---|", *details, "", END,
    ]
    return "\n".join(lines)


def main():
    existing = LIVE.read_text(encoding="utf-8") if LIVE.exists() else ""
    block = managed_block()
    if existing.count(BEGIN) > 1 or existing.count(END) > 1:
        raise RuntimeError("duplicate post-PEFT result markers")
    if BEGIN in existing or END in existing:
        if existing.count(BEGIN) != 1 or existing.count(END) != 1:
            raise RuntimeError("malformed post-PEFT result markers")
        before, rest = existing.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        updated = before.rstrip() + "\n\n" + block + after
    else:
        updated = existing.rstrip() + "\n\n" + block + "\n"
    LIVE.write_text(updated, encoding="utf-8")
    print(f"updated {LIVE}")


if __name__ == "__main__":
    main()
