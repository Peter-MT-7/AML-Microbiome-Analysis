"""Cross-cohort sanity checks: sample overlap and cohort-predictability probe."""
import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def norm_rows(M):
    M = M.astype(np.float32)
    M = M - M.mean(axis=1, keepdims=True)
    n = np.linalg.norm(M, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return M / n


def overlap_report(data, thr=0.999):
    rep = {}
    for a, b in itertools.combinations(data["names"], 2):
        ma, mb = data["cohort"] == a, data["cohort"] == b
        shared = sorted(set(data["raw_ids"][ma]) & set(data["raw_ids"][mb]))
        R = norm_rows(data["X"][mb]) @ norm_rows(data["X"][ma]).T
        mx = R.max(axis=1)
        rep[f"{a}__{b}"] = {"shared_sample_ids": len(shared),
                            "shared_ids_head": shared[:10],
                            "n_near_duplicates_r>%s" % thr: int((mx > thr).sum()),
                            "max_cross_cohort_r": float(mx.max())}
        print(f"[overlap] {a} vs {b}: shared IDs={len(shared)}, "
              f"near-duplicates={int((mx > thr).sum())}, max r={mx.max():.4f}")
    return rep


def cohort_probe(data, seed, k=5):
    out = {}
    inv = {v: k_ for k_, v in data["mapping"].items()}
    for lab in (0, 1):
        m = data["y"] == lab
        c = data["cohort"][m]
        vals, cnt = np.unique(c, return_counts=True)
        key = f"class_{inv[lab]}"
        if len(vals) < 2 or cnt.min() < k:
            out[key] = None
            continue
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        skf = StratifiedKFold(k, shuffle=True, random_state=seed)
        proba = cross_val_predict(pipe, data["X"][m], c, cv=skf, method="predict_proba")
        if len(vals) == 2:
            auc = roc_auc_score(c == vals[1], proba[:, 1])
        else:
            auc = roc_auc_score(c, proba, multi_class="ovr", labels=vals)
        out[key] = float(auc)
        print(f"[probe] cohort predictable from features  {key}: AUC={auc:.3f}")
    return out
