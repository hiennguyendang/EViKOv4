"""Plot + báo cáo eval DÙNG CHUNG — rút gọn từ notebook (matplotlib headless-safe)."""

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .engine import evaluate_model


def plot_training_curves(state, save_path):
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    ep = range(1, len(state.train_loss_history) + 1)
    ax[0, 0].plot(ep, state.train_loss_history, "b-", label="train")
    ax[0, 0].plot(ep, state.val_loss_history, "r-", label="val")
    ax[0, 0].set_title("Loss"); ax[0, 0].legend(); ax[0, 0].grid(True)
    ax[0, 1].plot(ep, state.train_acc_history, "b-", label="train")
    ax[0, 1].plot(ep, state.val_acc_history, "r-", label="val")
    ax[0, 1].set_title("Accuracy"); ax[0, 1].legend(); ax[0, 1].grid(True)
    ax[1, 0].plot(ep, state.val_kappa_history, "g-"); ax[1, 0].set_title("Val QWK"); ax[1, 0].grid(True)
    ax[1, 1].plot(ep, state.lr_history, "purple"); ax[1, 1].set_title("LR"); ax[1, 1].set_yscale("log"); ax[1, 1].grid(True)
    plt.tight_layout(); plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()


def plot_confusion_matrix_detailed(cm, save_path, num_classes=5):
    names = [f"KL {i}" for i in range(num_classes)]
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax[0])
    ax[0].set_title("Confusion (counts)"); ax[0].set_xlabel("Pred"); ax[0].set_ylabel("True")
    sns.heatmap(cmn, annot=True, fmt=".2%", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax[1])
    ax[1].set_title("Confusion (norm)"); ax[1].set_xlabel("Pred"); ax[1].set_ylabel("True")
    plt.tight_layout(); plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()


def print_evaluation_report(results):
    print(f"\n{'='*70}\nTEST RESULTS\n{'='*70}")
    print(f"  accuracy : {results['accuracy']*100:.2f}%")
    print(f"  QWK      : {results['kappa']:.4f}")
    print(f"  MAE      : {results['mae']:.4f}   off-by-one: {results['off_by_one_accuracy']*100:.2f}%")
    print(f"  F1 macro : {results['f1_macro']:.4f}")
    if "auc_macro" in results:
        print(f"  AUC macro: {results['auc_macro']:.4f}")
    print(f"{'='*70}\n")


def save_results_to_csv(results, save_path, num_classes=5):
    rows = []
    for i in range(num_classes):
        cls = f"KL_{i}"
        pc = results["per_class_metrics"][cls]
        row = {"Class": f"KL {i}", "Accuracy": results["per_class_accuracy"][cls],
               "Precision": pc["precision"], "Recall": pc["recall"],
               "F1": pc["f1"], "Support": pc["support"]}
        if "auc_per_class" in results and cls in results["auc_per_class"]:
            row["AUC"] = results["auc_per_class"][cls]
        rows.append(row)
    pd.DataFrame(rows).to_csv(save_path, index=False)


def _json_safe(results):
    out = {}
    for k, v in results.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def run_full_evaluation(model, test_loader, criterion, device, num_classes,
                        save_dir="./evaluation_results", model_name="model", amp=False):
    os.makedirs(save_dir, exist_ok=True)
    results, preds = evaluate_model(model, test_loader, criterion, device,
                                    num_classes, return_predictions=True, amp=amp)
    print_evaluation_report(results)
    try:
        save_results_to_csv(results, os.path.join(save_dir, f"{model_name}_per_class.csv"), num_classes)
        plot_confusion_matrix_detailed(results["confusion_matrix"],
                                       os.path.join(save_dir, f"{model_name}_confusion.png"), num_classes)
    except Exception as e:
        logging.warning(f"viz lỗi (bỏ qua): {e}")
    json.dump(_json_safe(results), open(os.path.join(save_dir, "test_metrics.json"), "w"), indent=2)
    np.savez_compressed(
        os.path.join(save_dir, "predictions.npz"),
        predictions=preds["predictions"], labels=preds["labels"], probs=preds["probs"],
    )
    return results, preds
