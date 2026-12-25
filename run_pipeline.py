#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Example
  python run_pipeline.py \
     --X_list A_X.tsv B_X.tsv C_X.tsv --Y_list A_Y.tsv B_Y.tsv C_Y.tsv \
     --names A B C --strategies c2c,loco,external \
     --outdir results_species
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost

from interpretation.shap_analysis import write_shap_outputs
from machine_learning.config import THRESHOLD, WARNINGS, warn
from machine_learning.data import load_all
from machine_learning.metrics import summarize
from machine_learning.seeding import TF_STATE, get_tf, set_global_seed
from validation.cohort_checks import cohort_probe, overlap_report
from validation.runner import run_permutation, run_units
from validation.strategies import build_units

# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--X_list", nargs="+", required=True, help="feature TSVs (rows=features, cols=samples), one per cohort")
    p.add_argument("--Y_list", nargs="+", required=True, help="label TSVs (rows=samples, col1=label), same order")
    p.add_argument("--names", nargs="+", default=None, help="cohort names (default: file stems)")
    p.add_argument("--strategies", default="c2c,loco,external",help="comma list of any of:c2c, loco, external, pooled_cv, within_cv")
    p.add_argument("--external_train", nargs="+", default=None,help="cohort name(s) used for training in the 'external' strategy (default: first cohort)")
    p.add_argument("--external_test", nargs="+", default=None,help="cohort name(s) tested separately in the 'external' strategy (default: first cohort not used for training)")
    p.add_argument("--models", default="fnn,logistic,rf,xgb")
    p.add_argument("--neuron_num", type=int, default=64)
    p.add_argument("--layer_num", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--nb_epoch", type=int, default=100)
    p.add_argument("--learning_rate", type=float, default=0.005,help="used by ALL strategies; choose it without looking at held-out cohorts")
    p.add_argument("--inner_val_frac", type=float, default=0.0)
    p.add_argument("--min_prevalence", type=float, default=0.0)
    p.add_argument("--missing_features", choices=["intersect", "zero"], default="intersect")
    p.add_argument("--k_fold", type=int, default=10)
    p.add_argument("--n_repeats", type=int, default=3)
    p.add_argument("--n_seeds", type=int, default=5, help="seeds per held-out-cohort fit (stochastic models)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--n_perm", type=int, default=0, help="label-permutation runs (0 = skip)")
    p.add_argument("--perm_strategy", default="pooled_cv")
    p.add_argument("--perm_model", default="logistic")
    p.add_argument("--shap", action="store_true",help="SHAP for models trained in held-out-cohort units (external/c2c/loco)")
    p.add_argument("--shap_models", default="fnn", help="comma list from: fnn, logistic, rf, xgb")
    p.add_argument("--shap_strategies", default="external,c2c,loco")
    p.add_argument("--shap_background", type=int, default=100, help="background samples drawn from the training set")
    p.add_argument("--shap_nsamples", type=int, default=200, help="expected-gradients samples per explained sample")
    p.add_argument("--shap_top_n", type=int, default=100)
    p.add_argument("--shap_save_values", action="store_true", help="also save full sample x feature SHAP matrices")
    p.add_argument("--no_probe", action="store_true", help="skip the cohort-predictability probe")
    p.add_argument("--positive_label", default="case",help="label treated as the positive class")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jobs", type=int, default=8)
    p.add_argument("--outdir", default="results_multicohort")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    valid = {"c2c", "loco", "external", "pooled_cv", "within_cv"}
    unknown = [x for x in strategies if x not in valid]
    if unknown:
        raise SystemExit(f"Unknown strategy {unknown}; choose from {sorted(valid)}")
    if "fnn" in models:
        get_tf()
    set_global_seed(args.seed)

    data = load_all(args)
    data["ids"] = np.array([f"{c}|{s}" for c, s in zip(data["cohort"], data["raw_ids"])])
    data["table"].to_csv(os.path.join(args.outdir, "cohort_by_label_table.csv"))
    print(f"[data] samples={len(data['y'])}, features={data['X'].shape[1]}")
    overlap = overlap_report(data)
    probe = {} if args.no_probe else cohort_probe(data, args.seed)

    params = dict(neuron_num=args.neuron_num, layer_num=args.layer_num,
                  batch_size=args.batch_size, nb_epoch=args.nb_epoch,
                  learning_rate=args.learning_rate, inner_val_frac=args.inner_val_frac,
                  min_prevalence=args.min_prevalence, n_jobs=args.n_jobs)

    shap_cfg, shap_records = None, []
    if args.shap:
        sm = [x.strip() for x in args.shap_models.split(",") if x.strip()]
        ss = [x.strip() for x in args.shap_strategies.split(",") if x.strip()]
        for x in [x for x in ss if x not in ("external", "c2c", "loco")]:
            warn(f"SHAP is only computed for held-out-cohort strategies; '{x}' ignored")
        for x in [x for x in sm if x not in models]:
            warn(f"--shap_models contains '{x}' which is not in --models; ignored")
        shap_cfg = dict(models=[x for x in sm if x in models],
                        strategies=[x for x in ss if x in ("external", "c2c", "loco")],
                        n_background=args.shap_background, nsamples=args.shap_nsamples, _methods=set())

    all_units, all_seed, all_pred = [], [], []
    for strat in strategies:
        units = build_units(strat, data["y"], data["cohort"], data["names"], args)
        if not units:
            warn(f"strategy '{strat}' produced no valid units")
            continue
        u_df, s_df, p_df = run_units(units, data["X"], data["y"], data["ids"], models,
                                     params, args.n_seeds, args.n_boot, args.seed,
                                     features=data["features"], shap_cfg=shap_cfg,
                                     shap_out=shap_records)
        all_units.append(u_df)
        all_seed.append(s_df)
        all_pred.append(p_df)

    if not all_units:
        raise SystemExit("No validation unit could be run; see warnings above.")
    unit_df = pd.concat(all_units, ignore_index=True)
    unit_df.to_csv(os.path.join(args.outdir, "unit_metrics.csv"), index=False)
    summ = summarize(unit_df)
    summ.to_csv(os.path.join(args.outdir, "summary_by_strategy_model.csv"), index=False)
    seed_df = pd.concat([d for d in all_seed if len(d)], ignore_index=True) if any(len(d) for d in all_seed) else pd.DataFrame()
    if len(seed_df):
        seed_df.to_csv(os.path.join(args.outdir, "per_seed_metrics.csv"), index=False)
    pred_df = pd.concat([d for d in all_pred if len(d)], ignore_index=True) if any(len(d) for d in all_pred) else pd.DataFrame()
    if len(pred_df):
        pred_df.to_csv(os.path.join(args.outdir, "heldout_predictions.csv"), index=False)

    if args.n_perm > 0:
        perm = run_permutation(data, args.perm_strategy, args.perm_model, params, args)
        perm.to_csv(os.path.join(args.outdir, "permutation_check.csv"), index=False)

    if args.shap and shap_records:
        write_shap_outputs(shap_records, args.outdir, args.shap_top_n, args.shap_save_values)
    elif args.shap:
        warn("--shap was set but no unit matched --shap_strategies/--shap_models; no SHAP output")
    try:
        import shap as _shap
        shap_version = _shap.__version__
    except ImportError:
        shap_version = None

    meta = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version,
            "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "xgboost": getattr(xgboost, "__version__", None),
            "tensorflow": TF_STATE["tf"].__version__ if TF_STATE else None,
            "args": vars(args),"label_mapping": data["mapping"], "cohorts": data["names"],
            "cohort_by_label_table": data["table"].to_dict(),
            "n_features_after_alignment": int(data["X"].shape[1]),
            "n_features_dropped_by_alignment": int(data["n_dropped_features"]),
            "cohort_overlap": overlap, "cohort_probe_auc": probe,
            "threshold": THRESHOLD, "shap_version": shap_version,
            "shap_methods_used": sorted(shap_cfg["_methods"]) if shap_cfg else None,
            "warnings": WARNINGS}
    with open(os.path.join(args.outdir, "run_metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)

    pd.set_option("display.width", 220)
    print(summ[["strategy", "model", "auc_mean", "auc_std", "auc_min", "auc_median", "n_units"]])
    held = unit_df[unit_df["strategy"].isin(["c2c", "loco", "external"])]
    if len(held):
        print("\n=== Per held-out cohort ===")
        print(held[["strategy", "train", "test", "model", "auc", "auc_ci95_low", "auc_ci95_high"]]
              .to_string(index=False))
    print(f"\nAll outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
