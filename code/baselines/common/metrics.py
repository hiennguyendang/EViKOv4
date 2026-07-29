"""Metric ordinal DÙNG CHUNG — trích nguyên văn từ notebook.

compute_metrics: nhanh cho vòng train/val (acc, QWK, confusion, per-class acc).
compute_comprehensive_metrics: đầy đủ cho eval cuối (P/R/F1, MAE/RMSE, off-by-one, ECE, AUC).
"""

import numpy as np
from sklearn.metrics import (
    confusion_matrix, cohen_kappa_score, accuracy_score,
    precision_recall_fscore_support, roc_auc_score,
)


def compute_metrics(predictions, labels, num_classes=5):
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    accuracy = (predictions == labels).sum().item() / len(labels)
    kappa = cohen_kappa_score(labels, predictions, weights="quadratic") \
        if len(np.unique(labels)) > 1 else 0.0
    cm = confusion_matrix(labels, predictions, labels=range(num_classes))
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
    return {"accuracy": accuracy, "kappa": kappa,
            "confusion_matrix": cm, "per_class_accuracy": per_class_acc}


def compute_ece(probs, labels, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    bounds = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bounds[i]) & (confidences <= bounds[i + 1])
        prop = np.mean(in_bin)
        if prop > 0:
            ece += np.abs(np.mean(confidences[in_bin]) - np.mean(accuracies[in_bin])) * prop
    return float(ece)


def compute_comprehensive_metrics(predictions, labels, probs, test_loss):
    num_classes = probs.shape[1]
    results = {"test_loss": test_loss}
    results["accuracy"] = accuracy_score(labels, predictions)
    results["kappa"] = cohen_kappa_score(labels, predictions, weights="quadratic")
    results["kappa_linear"] = cohen_kappa_score(labels, predictions, weights="linear")
    results["kappa_unweighted"] = cohen_kappa_score(labels, predictions)

    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0)
    results.update(precision_macro=p_mac, recall_macro=r_mac, f1_macro=f1_mac,
                   precision_weighted=p_w, recall_weighted=r_w, f1_weighted=f1_w)

    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0, labels=range(num_classes))
    results["per_class_metrics"] = {
        f"KL_{i}": {"precision": float(p_c[i]), "recall": float(r_c[i]),
                    "f1": float(f1_c[i]), "support": int(sup_c[i])}
        for i in range(num_classes)}

    cm = confusion_matrix(labels, predictions, labels=range(num_classes))
    results["confusion_matrix"] = cm
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
    results["per_class_accuracy"] = {f"KL_{i}": float(per_class_acc[i]) for i in range(num_classes)}

    results["mae"] = float(np.mean(np.abs(predictions - labels)))
    results["mse"] = float(np.mean((predictions - labels) ** 2))
    results["rmse"] = float(np.sqrt(results["mse"]))
    results["off_by_one_accuracy"] = float(np.mean(np.abs(predictions - labels) <= 1))

    conf = np.max(probs, axis=1)
    results["avg_confidence"] = float(np.mean(conf))
    results["std_confidence"] = float(np.std(conf))
    correct = predictions == labels
    if correct.sum() > 0:
        results["avg_confidence_correct"] = float(np.mean(conf[correct]))
    if (~correct).sum() > 0:
        results["avg_confidence_incorrect"] = float(np.mean(conf[~correct]))

    results["ece"] = compute_ece(probs, labels, n_bins=10)

    try:
        from sklearn.preprocessing import label_binarize
        lb = label_binarize(labels, classes=range(num_classes))
        auc_pc = {}
        for i in range(num_classes):
            if lb[:, i].sum() > 0:
                auc_pc[f"KL_{i}"] = roc_auc_score(lb[:, i], probs[:, i])
        results["auc_per_class"] = auc_pc
        if auc_pc:
            results["auc_macro"] = float(np.mean(list(auc_pc.values())))
    except Exception:
        pass
    return results
