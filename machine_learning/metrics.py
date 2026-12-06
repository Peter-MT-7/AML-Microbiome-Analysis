"""Performance metrics, bootstrap CI and result summaries."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, roc_auc_score)

from machine_learning.config import METRICS, THRESHOLD


def compute_metrics(y, proba, thr=THRESHOLD):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(y, proba), "auprc": average_precision_score(y, proba),
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
            "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "mcc": matthews_corrcoef(y, pred)}  # standard MCC, not rescaled


def bootstrap_auc_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return tuple(np.percentile(aucs, [2.5, 97.5]))


def summarize(df):
    g = df.groupby(["strategy", "model"])
    agg = g[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    extra = g["auc"].agg(auc_min="min", auc_median="median", n_units="count")
    return agg.join(extra).reset_index()
