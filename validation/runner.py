"""Run validation units (fit / predict / metrics / optional SHAP) and permutation checks."""
import numpy as np
import pandas as pd

from interpretation.shap_analysis import compute_shap, summarize_shap_unit
from machine_learning.metrics import bootstrap_auc_ci, compute_metrics
from machine_learning.models import fit_predict
from machine_learning.preprocessing import TrainOnlyPreprocessor
from validation.strategies import build_units


def run_units(units, X, y, ids, models, params, n_seeds, n_boot, seed, tag="",
              features=None, shap_cfg=None, shap_out=None):
    unit_rows, seed_rows, pred_rows = [], [], []
    for uid, u in enumerate(units):
        pre = TrainOnlyPreprocessor(params["min_prevalence"]).fit(X[u["tr"]])
        Xtr, Xte = pre.transform(X[u["tr"]]), pre.transform(X[u["te"]])
        ytr, yte = y[u["tr"]], y[u["te"]]
        preds = {}
        for m in models:
            runs = n_seeds if (u["held_out"] and m != "logistic") else 1
            probas, sv_list = [], []
            do_shap = (shap_cfg is not None and shap_out is not None and u["held_out"]
                       and u["strategy"] in shap_cfg["strategies"] and m in shap_cfg["models"])
            for s in range(runs):
                p, fitted = fit_predict(m, Xtr, ytr, Xte, params, seed + 100 * uid + s)
                probas.append(p)
                if do_shap:  # explain the held-out cohort; background = training samples
                    sv, method = compute_shap(m, fitted, Xtr, Xte, seed + 100 * uid + s, shap_cfg)
                    sv_list.append(sv)
                    shap_cfg["_methods"].add(method)
                if runs > 1:
                    r = compute_metrics(yte, p)
                    r.update(strategy=u["strategy"], train=u["train"], test=u["test"],
                             model=m, seed=seed + 100 * uid + s)
                    seed_rows.append(r)
            pm = np.mean(probas, axis=0)
            preds[m] = pm
            if do_shap:
                rec = summarize_shap_unit(sv_list, Xte)
                names_kept = (np.asarray(features)[pre.keep_] if features is not None
                              else np.array([f"f{i}" for i in range(Xtr.shape[1])]))
                rec.update(strategy=u["strategy"], train=u["train"], test=u["test"], model=m,
                           features=names_kept, sample_ids=ids[u["te"]], n_seeds=runs)
                shap_out.append(rec)
            row = compute_metrics(yte, pm)
            row.update(strategy=u["strategy"], train=u["train"], test=u["test"],
                       repeat=u["repeat"], fold=u["fold"], model=m, n_seeds=runs,
                       n_train=len(ytr), n_test=len(yte), n_features_used=Xtr.shape[1])
            if u["held_out"]:
                lo, hi = bootstrap_auc_ci(yte, pm, n_boot, seed)
                row.update(auc_ci95_low=lo, auc_ci95_high=hi)
            unit_rows.append(row)
        if u["held_out"]:
            pred_rows.append(pd.DataFrame({"strategy": u["strategy"], "train": u["train"],
                                           "test": u["test"], "sample": ids[u["te"]],
                                           "label": yte, **preds}))
        print(f"[{tag or u['strategy']}] unit {uid + 1}/{len(units)} "
              f"(train={u['train']}, test={u['test']}) done")
    return (pd.DataFrame(unit_rows), pd.DataFrame(seed_rows),
            pd.concat(pred_rows) if pred_rows else pd.DataFrame())


def run_permutation(data, strategy, model, params, args):
    rng = np.random.default_rng(args.seed)
    out = []
    for i in range(args.n_perm):
        yp = rng.permutation(data["y"])
        units = build_units(strategy, yp, data["cohort"], data["names"], args)
        if not units:
            continue
        df, _, _ = run_units(units, data["X"], yp, data["ids"], [model], params, 1, 10,
                             args.seed + 10_000 * (i + 1), tag=f"perm{i + 1}")
        out.append({"permutation": i, "strategy": strategy, "mean_auc": df["auc"].mean()})
        print(f"[perm] {i + 1}/{args.n_perm}: mean AUC = {out[-1]['mean_auc']:.3f}")
    return pd.DataFrame(out)
