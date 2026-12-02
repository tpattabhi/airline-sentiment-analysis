"""Evaluation metrics, bootstrap confidence intervals and paired model comparisons.

Macro-F1 (the unweighted mean of the three per-class F1 scores) is the primary metric because the classes
are imbalanced (about 63% negative): accuracy and weighted F1 are dominated by the negative class, while
macro-F1 gives neutral and positive tweets equal weight (Sokolova & Lapalme, 2009).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, auc, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_curve)

from .config import LABELS, SEED


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro/weighted precision, recall and F1, and per-class precision, recall, F1, support."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro",
                                                    zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": pm, "macro_recall": rm, "macro_f1": fm,
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted"),
        "per_class": {lab: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
    }


def confusion(y_true, y_pred) -> np.ndarray:
    """Confusion matrix with rows = true class and columns = predicted class, in ``LABELS`` order."""
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def bootstrap_ci(y_true, y_pred, metric=macro_f1, n_boot: int = 2000, seed: int = SEED,
                 level: float = 0.95) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap CI of a metric on a fixed test set (tweets resampled)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.array([metric(y_true[idx], y_pred[idx])
                      for idx in (rng.integers(0, n, n) for _ in range(n_boot))])
    a = (1 - level) / 2
    return metric(y_true, y_pred), float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def paired_bootstrap(y_true, pred_a, pred_b, metric=macro_f1, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Difference metric(A) − metric(B) on the same resampled tweets: estimate, 95% CI and the share of
    resamples in which A does not beat B (a one-sided bootstrap p-value)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
    diffs = np.array(diffs)
    return {"diff": metric(y_true, pred_a) - metric(y_true, pred_b),
            "ci_low": float(np.quantile(diffs, 0.025)), "ci_high": float(np.quantile(diffs, 0.975)),
            "p_one_sided": float(np.mean(diffs <= 0))}


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do models A and B make errors on different tweets at different rates?

    Only discordant tweets count: ``b`` = A right and B wrong, ``c`` = A wrong and B right. Under the null
    hypothesis of equal error rates, b ~ Binomial(b + c, 0.5) (Dietterich, 1998).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right, b_right = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def one_vs_rest_curves(y_true, scores: np.ndarray) -> dict:
    """ROC curve, ROC AUC and average precision for each class against the other two."""
    y_true = np.asarray(y_true)
    out = {}
    for i, lab in enumerate(LABELS):
        pos = (y_true == lab).astype(int)
        fpr, tpr, _ = roc_curve(pos, scores[:, i])
        out[lab] = {"fpr": fpr, "tpr": tpr, "roc_auc": auc(fpr, tpr),
                    "average_precision": average_precision_score(pos, scores[:, i])}
    return out
