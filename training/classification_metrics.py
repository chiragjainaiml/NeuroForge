"""Dependency-light classification metrics for single-label classification."""

from __future__ import annotations
import numpy as np


def _labels_1d(values, name):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array of class labels.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite class labels.")
    return array


def _safe_divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


class ClassificationEvaluator:
    """Compute confusion matrix, accuracy, precision, recall, F1 and report.

    ``y_pred`` may be predicted class labels (1D) or class scores/probabilities
    (2D, samples x classes). For scores, column order follows ``labels``; when
    labels are omitted, sorted unique labels from y_true are used.
    """

    @staticmethod
    def evaluate(y_true, y_pred, labels=None, zero_division=0):
        truth = _labels_1d(y_true, "y_true")
        raw_pred = np.asarray(y_pred)
        if raw_pred.ndim == 2:
            if raw_pred.shape[0] != truth.size or raw_pred.shape[1] == 0:
                raise ValueError("Prediction scores must have shape (samples, classes).")
            if not np.all(np.isfinite(raw_pred)):
                raise ValueError("Prediction scores must contain finite values.")
            class_labels = np.asarray(labels if labels is not None else np.unique(truth))
            if raw_pred.shape[1] != class_labels.size:
                raise ValueError("Score columns must match the number of labels.")
            pred = class_labels[np.argmax(raw_pred, axis=1)]
        elif raw_pred.ndim == 1:
            pred = _labels_1d(raw_pred, "y_pred")
            if pred.size != truth.size:
                raise ValueError("y_true and y_pred must contain the same number of samples.")
            class_labels = np.asarray(labels if labels is not None else np.unique(np.concatenate((truth, pred))))
        else:
            raise ValueError("y_pred must be a 1D label array or 2D score array.")

        if class_labels.ndim != 1 or class_labels.size == 0:
            raise ValueError("labels must be a non-empty 1D sequence.")
        if len(np.unique(class_labels)) != class_labels.size:
            raise ValueError("labels must not contain duplicates.")
        known = set(class_labels.tolist())
        if any(v not in known for v in truth.tolist()) or any(v not in known for v in pred.tolist()):
            raise ValueError("y_true and y_pred must contain only declared labels.")
        if zero_division not in (0, 1):
            raise ValueError("zero_division must be 0 or 1.")

        index = {label: i for i, label in enumerate(class_labels.tolist())}
        matrix = np.zeros((class_labels.size, class_labels.size), dtype=np.int64)
        for actual, predicted in zip(truth.tolist(), pred.tolist()):
            matrix[index[actual], index[predicted]] += 1

        tp = np.diag(matrix).astype(float)
        support = matrix.sum(axis=1).astype(float)
        predicted_count = matrix.sum(axis=0).astype(float)
        fp = predicted_count - tp
        fn = support - tp
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        if zero_division == 1:
            precision[(tp + fp) == 0] = 1.0
            recall[(tp + fn) == 0] = 1.0
            f1[(precision + recall) == 0] = 1.0

        total = float(truth.size)
        accuracy = float(tp.sum() / total)
        weights = support / total
        macro = {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
        }
        weighted = {
            "precision": float(np.sum(precision * weights)),
            "recall": float(np.sum(recall * weights)),
            "f1": float(np.sum(f1 * weights)),
        }
        micro_precision = float(tp.sum() / (tp.sum() + fp.sum())) if (tp.sum() + fp.sum()) else float(zero_division)
        micro_recall = float(tp.sum() / (tp.sum() + fn.sum())) if (tp.sum() + fn.sum()) else float(zero_division)
        micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)) if (micro_precision + micro_recall) else float(zero_division)

        report = {}
        for i, label in enumerate(class_labels.tolist()):
            report[str(label)] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        report["macro avg"] = {**macro, "support": int(total)}
        report["weighted avg"] = {**weighted, "support": int(total)}

        return {
            "accuracy": accuracy,
            "precision": macro["precision"],
            "recall": macro["recall"],
            "f1": macro["f1"],
            "macro_avg": macro,
            "weighted_avg": weighted,
            "micro_avg": {"precision": micro_precision, "recall": micro_recall, "f1": float(micro_f1)},
            "confusion_matrix": matrix,
            "labels": class_labels.copy(),
            "classification_report": report,
            "predictions": pred.copy(),
            "targets": truth.copy(),
        }

    @staticmethod
    def format_report(results):
        """Return a readable, deterministic text report."""
        labels = results["labels"]
        report = results["classification_report"]
        lines = ["Classification Report", "class                 precision  recall  f1-score  support"]
        for label in labels.tolist():
            row = report[str(label)]
            lines.append(f"{str(label):20} {row['precision']:9.3f} {row['recall']:7.3f} {row['f1']:9.3f} {row['support']:8d}")
        for key in ("macro avg", "weighted avg"):
            row = report[key]
            lines.append(f"{key:20} {row['precision']:9.3f} {row['recall']:7.3f} {row['f1']:9.3f} {row['support']:8d}")
        lines.append(f"accuracy: {results['accuracy']:.4f}")
        lines.append("confusion_matrix (rows=true, columns=predicted):")
        lines.extend(str(row.tolist()) for row in results["confusion_matrix"])
        return "\n".join(lines)
