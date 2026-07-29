#!/usr/bin/env python3
"""Compare DenseTransformer replicas directly with the original anchor run."""

import json
from pathlib import Path

import torch


ROOT = Path("/network-volume/hungph-data/evk")
RUN_ROOT = ROOT / "output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
OUT = RUN_ROOT / "repro_concurrency"
ANCHOR = RUN_ROOT / "baselines/densetransformer"
DOC = ROOT / "docs/DENSETRANSFORMER_REPRO_CONCURRENCY.md"


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck, ck.get("state", {})


def read_metrics(path):
    return json.loads(path.read_text())


def selected(metrics):
    values = [("best_acc.pt", metrics.get("test_best_acc")),
              ("best_kappa.pt", metrics.get("test_best_kappa"))]
    values = [(name, result) for name, result in values if isinstance(result, dict)]
    return max(values, key=lambda item: item[1]["accuracy"])


def metric_row(label, execution, ck, metrics, note=""):
    checkpoint, result = selected(metrics)
    return (
        f"| `{label}` | {execution} | {ck['epoch'] + 1} | "
        f"{100*result['accuracy']:.4f}% | {result['kappa']:.6f} | "
        f"{result.get('auc_macro', float('nan')):.6f} | `{checkpoint}` | {note} |"
    )


def main():
    required = [
        ANCHOR / "last.pt", ANCHOR / "test_evaluation/test_metrics.json",
        OUT / "dual_a/last_e15.pt", OUT / "dual_a/test_metrics_e15.json",
        OUT / "dual_b/last_e15.pt", OUT / "dual_b/test_metrics_e15.json",
        OUT / "dual_a/last.pt", OUT / "dual_b/last.pt", OUT / "solo/last.pt",
        OUT / "dual_a/test_evaluation/test_metrics.json",
        OUT / "dual_b/test_evaluation/test_metrics.json",
        OUT / "solo/test_evaluation/test_metrics.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing reproducibility artifacts:\n" + "\n".join(missing))

    anchor_ck, anchor_state = load_checkpoint(ANCHOR / "last.pt")
    anchor_tm = read_metrics(ANCHOR / "test_evaluation/test_metrics.json")
    dual15, dual20 = {}, {}
    for name in ("dual_a", "dual_b"):
        ck15, state15 = load_checkpoint(OUT / name / "last_e15.pt")
        tm15 = read_metrics(OUT / name / "test_metrics_e15.json")
        dual15[name] = (ck15, state15, tm15)
        ck20, state20 = load_checkpoint(OUT / name / "last.pt")
        tm20 = read_metrics(OUT / name / "test_evaluation/test_metrics.json")
        dual20[name] = (ck20, state20, tm20)
    solo_ck, solo_state = load_checkpoint(OUT / "solo/last.pt")
    solo_tm = read_metrics(OUT / "solo/test_evaluation/test_metrics.json")

    lines = [
        "# DenseTransformer reproduction against the original anchor",
        "",
        "> Anchor: `baselines/densetransformer`, an uninterrupted 27-epoch run. Timestamps "
        "show it ran concurrently with MobileNetV2 and then ConvPass. All replicas use the "
        "same seed 42, BF16, batch 8, NW8 and 30-epoch OneCycle horizon.",
        "",
        "| Run state | Execution | Last epoch | Test Accuracy | QWK | Macro AUC | Checkpoint | Comparability |",
        "|---|---|---:|---:|---:|---:|---|---|",
        metric_row("anchor", "original concurrent run, uninterrupted", anchor_ck, anchor_tm,
                   "final/best over 27 epochs"),
        metric_row("dual_a@E15", "2 sessions, before stop", dual15["dual_a"][0], dual15["dual_a"][2],
                   "test is best-so-far through E15"),
        metric_row("dual_b@E15", "2 sessions, before stop", dual15["dual_b"][0], dual15["dual_b"][2],
                   "test is best-so-far through E15"),
        metric_row("solo@E15", "1 session, uninterrupted", solo_ck, solo_tm,
                   "test is best-so-far through E15"),
        metric_row("dual_a@E20", "2 sessions, resumed E15→E20", dual20["dual_a"][0], dual20["dual_a"][2],
                   "test is best-so-far through E20"),
        metric_row("dual_b@E20", "2 sessions, resumed E15→E20", dual20["dual_b"][0], dual20["dual_b"][2],
                   "test is best-so-far through E20"),
        "",
        "> Test rows have different training cutoffs, so the primary reproducibility evidence is "
        "the epoch-matched validation trajectory below—not direct final-test equality.",
        "",
        "## E1–E15: replicas versus original DenseTransformer",
        "",
        "| Epoch | Anchor | dual_a | ΔA | dual_b | ΔB | solo | Δsolo |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    histories = {
        "anchor": anchor_state.get("val_acc_history", []),
        "dual_a": dual15["dual_a"][1].get("val_acc_history", []),
        "dual_b": dual15["dual_b"][1].get("val_acc_history", []),
        "solo": solo_state.get("val_acc_history", []),
    }
    for i in range(min(15, *(len(values) for values in histories.values()))):
        anchor = histories["anchor"][i]
        a, b, solo = histories["dual_a"][i], histories["dual_b"][i], histories["solo"][i]
        lines.append(
            f"| {i+1} | {anchor:.8f} | {a:.8f} | {a-anchor:+.8f} | "
            f"{b:.8f} | {b-anchor:+.8f} | {solo:.8f} | {solo-anchor:+.8f} |"
        )

    lines += [
        "",
        "## E16–E20: resumed replicas versus uninterrupted original",
        "",
        "| Epoch | Anchor uninterrupted | dual_a resumed | ΔA | dual_b resumed | ΔB |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    anchor_hist = anchor_state.get("val_acc_history", [])
    a_hist = dual20["dual_a"][1].get("val_acc_history", [])
    b_hist = dual20["dual_b"][1].get("val_acc_history", [])
    for i in range(15, min(20, len(anchor_hist), len(a_hist), len(b_hist))):
        anchor, a, b = anchor_hist[i], a_hist[i], b_hist[i]
        lines.append(
            f"| {i+1} | {anchor:.8f} | {a:.8f} | {a-anchor:+.8f} | "
            f"{b:.8f} | {b-anchor:+.8f} |"
        )

    lines += [
        "",
        "## Decision logic",
        "",
        "- If dual replicas track the anchor through E15 but solo does not, concurrency is a plausible cause.",
        "- If a dual replica tracks the anchor through E15 and first diverges after E16, resume is implicated.",
        "- If it already differs before E15, its later gap cannot be attributed specifically to resume.",
        "- The anchor's companion workloads were MobileNetV2 then ConvPass, whereas the new dual companion "
        "is another DenseTransformer; therefore this is a strong practical reproduction check, not a perfectly "
        "controlled causal estimate of companion-workload type.",
        "- DenseTransformer/common checkpoints store model/optimizer/scheduler but not RNG or DataLoader-worker state.",
    ]
    DOC.write_text("\n".join(lines) + "\n")
    print(DOC)


if __name__ == "__main__":
    main()
