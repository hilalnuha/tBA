"""Tempered Balanced Accuracy (tBA).

    tBA_t = sum_k w_k r_k,   w_k = p_k^t / sum_j p_j^t

t = 1 gives accuracy, t = 0 gives balanced accuracy, t < 0 favours rare classes.
"""
import math
import numpy as np


def tba(cm, t=0.0, p=None, a=0.0):
    """tBA from a confusion matrix (rows = actual, columns = predicted).

    p : class prevalences (default: row sums of cm)
    a : Laplace smoothing for recall, use a=1 when a class is absent
    """
    cm = np.asarray(cm, float)
    n = cm.sum(axis=1)
    r = (np.diag(cm) + a) / (n + 2 * a)
    p = n / n.sum() if p is None else np.asarray(p, float)
    w = p ** t / np.sum(p ** t)
    return float(w @ r)


def tba_labels(y_true, y_pred, t=0.0, p=None, a=0.0, labels=None):
    """tBA from label vectors."""
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else list(labels)
    idx = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)))
    for yt, yp in zip(y_true, y_pred):
        cm[idx[yt], idx[yp]] += 1
    return tba(cm, t, p, a)


def t_from_cost(c, p_k, p_j):
    """t at which class k (prevalence p_k) counts c times class j."""
    return math.log(c) / math.log(p_k / p_j)
