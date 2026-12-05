"""Model-independent four-class evaluation and result export."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support


def evaluate(y_true, y_pred, label_names):
    y_true, y_pred = list(y_true), list(y_pred)
    names = list(label_names)
    labels = list(range(len(names)))
    if not names or len(set(names)) != len(names):
        raise ValueError("label_names must be nonempty and unique")
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("true/predicted labels must have the same nonzero length")
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v not in labels for v in y_true + y_pred):
        raise ValueError("labels must be integer class indices")
    precision, recall, macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(macro),
            "micro_f1": float(f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            "label_names": names, "n_samples": len(y_true),
            "classification_report": classification_report(y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_results(output_dir, samples, y_pred, label_names):
    """Export metrics, full per-class report, aligned predictions and confusion plot."""
    from .plots import plot_confusion
    samples, y_pred = list(samples), list(y_pred)
    metrics = evaluate([s["label"] for s in samples], y_pred, label_names)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    rows = [{"class": name, **metrics["classification_report"][name]} for name in label_names]
    write_csv(output_dir / "classification_report.csv", rows, ["class", "precision", "recall", "f1-score", "support"])
    predictions = [{"dialogue_id": s["dialogue_id"], "utterance_id": s["utterance_id"], "text": s["text"],
                    "true_label": s["label"], "predicted_label": int(p)} for s, p in zip(samples, y_pred)]
    write_csv(output_dir / "predictions.csv", predictions, list(predictions[0]))
    plot_confusion(metrics["confusion_matrix"], label_names, output_dir / "confusion_matrix.png")
    return metrics
