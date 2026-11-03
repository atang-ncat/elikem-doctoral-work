"""Shared subject-level metrics (baselines and image models use the same code)."""

import numpy as np
from scipy.stats import rankdata

CLASSES_3 = ["ND", "VMD", "MD"]
CLASSES_2 = ["CDR0", "CDR>=0.5"]


def metrics(yi, prob, classes):
    """yi: integer labels (index into classes); prob: (n, k) probabilities."""
    yi = np.asarray(yi, int)
    k = len(classes)
    pred = prob.argmax(1)
    cm = np.bincount(yi * k + pred, minlength=k * k).reshape(k, k)
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(support > 0, tp / support, 0.0)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    m = {
        "balanced_acc": recall[support > 0].mean(),
        "macro_f1": f1.mean(),
        "accuracy": tp.sum() / len(yi),
    }
    for c, r in zip(classes, recall):
        m[f"recall_{c}"] = r
    if k == 2:
        pos = yi == 1
        if pos.all() or not pos.any():
            m["auc"] = np.nan
        else:  # Mann-Whitney U, ties averaged
            ranks = rankdata(prob[:, 1])
            m["auc"] = (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
    return m


def binary_from_3class(prob3):
    """P(CDR >= 0.5) = P(VMD) + P(MD) from a 3-class probability matrix."""
    return np.column_stack([prob3[:, 0], prob3[:, 1] + prob3[:, 2]])


def ece(yi, prob, n_bins=10):
    """Expected calibration error of the top-class probability."""
    conf = prob.max(1)
    correct = prob.argmax(1) == np.asarray(yi)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return total
