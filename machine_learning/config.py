"""Shared constants and the warning collector."""

METRICS = ["auc", "auprc", "accuracy", "balanced_accuracy",
           "sensitivity", "specificity", "precision", "f1", "mcc"]
THRESHOLD = 0.5
WARNINGS = []   # mutated in place (never re-assigned) so every module shares it


def warn(msg):
    print(f"[warn] {msg}")
    WARNINGS.append(msg)
