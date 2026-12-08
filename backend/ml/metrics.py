"""Classification metrics for ordinal HER2 scores (numpy only)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def accuracy(matrix: np.ndarray) -> float:
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def macro_f1(matrix: np.ndarray) -> float:
    """Mean F1 over classes present in the true or predicted labels."""
    tp = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    present = (predicted + actual) > 0
    if not present.any():
        return 0.0
    denom = predicted + actual
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean())


def quadratic_weighted_kappa(matrix: np.ndarray) -> float:
    """Cohen's kappa with quadratic weights: penalises 0 vs 3+ more than 2+ vs 3+."""
    n = matrix.shape[0]
    total = matrix.sum()
    if total == 0:
        return 0.0
    i, j = np.indices((n, n))
    weights = (i - j) ** 2 / (n - 1) ** 2
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / total
    denom = (weights * expected).sum()
    if denom == 0:
        # Only one class in both truth and prediction: perfect if they agree.
        return 1.0 if (weights * matrix).sum() == 0 else 0.0
    return float(1.0 - (weights * matrix).sum() / denom)


def summarize(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]) -> dict:
    matrix = confusion_matrix(y_true, y_pred, len(class_names))
    return {
        "n": int(matrix.sum()),
        "accuracy": accuracy(matrix),
        "macro_f1": macro_f1(matrix),
        "qwk": quadratic_weighted_kappa(matrix),
        "confusion_matrix": matrix.tolist(),
        "classes": list(class_names),
    }


def format_confusion(matrix: Sequence[Sequence[int]], class_names: Sequence[str]) -> str:
    """Plain-text confusion matrix, true classes in rows."""
    width = max(5, *(len(c) for c in class_names), *(len(str(v)) for row in matrix for v in row))
    header = "true\\pred".ljust(10) + "".join(c.rjust(width + 1) for c in class_names)
    lines = [header]
    for name, row in zip(class_names, matrix):
        lines.append(name.ljust(10) + "".join(str(v).rjust(width + 1) for v in row))
    return "\n".join(lines)
