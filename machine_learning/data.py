"""Loading and aligning multi-cohort feature / label tables."""
import os

import numpy as np
import pandas as pd

from machine_learning.config import warn


def load_cohort(x_path, y_path, name):
    """X file: rows = features, cols = samples. Y file: rows = samples, col 1 = label."""
    X = pd.read_csv(x_path, sep="\t", index_col=0).T
    y = pd.read_csv(y_path, sep="\t", index_col=0).iloc[:, 0]
    if X.index.duplicated().any() or y.index.duplicated().any():
        raise ValueError(f"[{name}] duplicated sample IDs")
    if X.columns.duplicated().any():
        raise ValueError(f"[{name}] duplicated feature names")
    keep = X.index[X.index.isin(y.index)]
    if len(keep) < X.shape[0] or len(keep) < y.shape[0]:
        warn(f"[{name}] unmatched samples dropped: {X.shape[0] - len(keep)} in features, "
             f"{y.shape[0] - len(keep)} in labels")
    X = X.loc[keep].apply(pd.to_numeric, errors="raise").astype(float)
    if X.isna().any().any():
        raise ValueError(f"[{name}] NaN values in feature matrix")
    return X, y.loc[keep]


def load_all(args):
    n = len(args.X_list)
    if n != len(args.Y_list) or n < 2:
        raise ValueError("Need >= 2 cohorts and equally many X and Y files")
    names = args.names or [os.path.splitext(os.path.basename(p))[0] for p in args.X_list]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("--names must be unique and match the number of files")

    Xs, ys = [], []
    for xp, yp, nm in zip(args.X_list, args.Y_list, names):
        X, y = load_cohort(xp, yp, nm)
        Xs.append(X)
        ys.append(y)

    # align features BY NAME
    union = list(dict.fromkeys(c for X in Xs for c in X.columns))
    if args.missing_features == "intersect":
        sets = [set(X.columns) for X in Xs]
        cols = [f for f in Xs[0].columns if all(f in s for s in sets[1:])]
        if not cols:
            raise ValueError("No feature shared by all cohorts")
    else:
        cols = union
    if len(cols) < len(union):
        warn(f"{len(union) - len(cols)} of {len(union)} features not present in every cohort were dropped")
    Xs = [X.reindex(columns=cols, fill_value=0.0) for X in Xs]

    classes = sorted(set().union(*[set(y.unique()) for y in ys]))
    if len(classes) != 2:
        raise ValueError(f"Expected 2 classes, found {classes}")
    mapping = {classes[0]: 0, classes[1]: 1}
    print(f"[labels] mapping {mapping} (1 = positive class)")

    data = dict(
        names=names,
        X=np.vstack([X.values for X in Xs]),
        y=np.concatenate([y.map(mapping).astype(int).values for y in ys]),
        cohort=np.concatenate([[nm] * len(X) for nm, X in zip(names, Xs)]),
        raw_ids=np.concatenate([X.index.values for X in Xs]),
        features=cols, mapping={str(k): v for k, v in mapping.items()},
        n_dropped_features=len(union) - len(cols))
    table = pd.crosstab(pd.Series(data["cohort"], name="cohort"),
                        pd.Series(data["y"], name="label"))
    print("\n[design] cohort x label table\n", table, "\n")
    data["table"] = table
    return data
