"""Validation strategies: c2c, loco, external, pooled_cv, within_cv -> (train, test) units."""
import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from machine_learning.config import warn


def has_both(yy):
    return len(np.unique(yy)) == 2


def build_units(strategy, y, cohort, names, args):
    units, k = [], args.k_fold
    if strategy == "c2c":
        for a, b in itertools.permutations(names, 2):
            tr, te = np.where(cohort == a)[0], np.where(cohort == b)[0]
            if not (has_both(y[tr]) and has_both(y[te])):
                warn(f"c2c {a}->{b}: a cohort lacks one class; skipped")
                continue
            units.append(dict(strategy=strategy, train=a, test=b, repeat=0, fold=0,
                              tr=tr, te=te, held_out=True))
    elif strategy == "loco":
        for b in names:
            tr, te = np.where(cohort != b)[0], np.where(cohort == b)[0]
            if not (has_both(y[tr]) and has_both(y[te])):
                warn(f"loco test={b}: training or test set lacks one class; skipped")
                continue
            units.append(dict(strategy=strategy, train="+".join(n for n in names if n != b),
                              test=b, repeat=0, fold=0, tr=tr, te=te, held_out=True))
    elif strategy == "external":
        tr_names = args.external_train or [names[0]]
        te_names = args.external_test or [n for n in names if n not in tr_names][:1]
        if not args.external_train or not args.external_test:
            warn(f"external: using defaults train={tr_names}, test={te_names}")
        bad = [n for n in tr_names + te_names if n not in names]
        if bad:
            raise ValueError(f"external: unknown cohort name(s) {bad}; available: {names}")
        if not te_names:
             raise ValueError("external: no test cohort available")
        overlap = [n for n in te_names if n in tr_names]
        if overlap:
             raise ValueError(f"external: test cohort(s) {overlap} are also training cohorts")
        tr = np.where(np.isin(cohort, tr_names))[0]
        for te_name in te_names:  # each test cohort is evaluated separately
            te = np.where(cohort == te_name)[0]
            if not (has_both(y[tr]) and has_both(y[te])):
                warn(f"external {'+'.join(tr_names)}->{te_name}: a cohort lacks one class; skipped")
                continue
            units.append(dict(strategy=strategy, train="+".join(tr_names), test=te_name,
                              repeat=0, fold=0, tr=tr, te=te, held_out=True))
    elif strategy in ("pooled_cv", "within_cv"):
        # pooled_cv : all cohorts pooled, repeated stratified k-fold (stratified by cohort x label)
        # within_cv : repeated stratified k-fold inside each cohort separately
        groups = ([("pooled", np.arange(len(y)))] if strategy == "pooled_cv"
                  else [(n, np.where(cohort == n)[0]) for n in names])
        for gname, idx in groups:
            strat = (np.array([f"{c}|{l}" for c, l in zip(cohort[idx], y[idx])])
                     if strategy == "pooled_cv" else y[idx])
            min_n = int(pd.Series(strat).value_counts().min())
            kk = min(k, min_n)
            if kk < 2 or not has_both(y[idx]):
                warn(f"{strategy} [{gname}]: too few samples in the smallest stratum ({min_n}); skipped")
                continue
            if kk < k:
                warn(f"{strategy} [{gname}]: smallest stratum has {min_n} samples; k reduced from {k} to {kk}")
            label = strategy if strategy == "pooled_cv" else f"within_cv[{gname}]"
            for r in range(args.n_repeats):
                skf = StratifiedKFold(kk, shuffle=True, random_state=args.seed + r)
                for f, (tr_i, te_i) in enumerate(skf.split(idx, strat)):
                    tr, te = idx[tr_i], idx[te_i]
                    if not (has_both(y[tr]) and has_both(y[te])):
                        warn(f"{label} repeat {r + 1} fold {f + 1}: a split lacks one class; skipped")
                        continue
                    units.append(dict(strategy=label, train=gname, test=f"r{r + 1}f{f + 1}",
                                      repeat=r + 1, fold=f + 1, tr=tr, te=te, held_out=False))
    else:
        raise ValueError(f"Unknown strategy '{strategy}'")
    if strategy == "loco" and len(names) == 2:
        print("[note] with exactly 2 cohorts, LOCO is identical to the two c2c directions")
    return units
