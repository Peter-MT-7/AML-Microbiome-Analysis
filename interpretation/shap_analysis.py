"""SHAP / expected-gradients computation, stability and consensus summaries."""
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from machine_learning.seeding import get_tf


def _to_2d(vals, n_features):
    if isinstance(vals, list):
        vals = vals[-1] if len(vals) > 1 else vals[0]
    a = np.asarray(vals)
    if a.ndim == 3:
        if a.shape[-1] == 1:
            a = a[..., 0]
        elif a.shape[-1] == 2:
            a = a[..., 1]
        elif a.shape[0] == 2:
            a = a[1]
    if a.ndim != 2 or a.shape[1] != n_features:
        raise ValueError(f"unexpected SHAP array shape {a.shape}")
    return a


def expected_gradients(model, background, X, n_samples=200, seed=0, chunk=256):
    tf, _ = get_tf()
    rng = np.random.default_rng(seed)
    Xf, bg = X.astype(np.float32), background.astype(np.float32)
    out = np.zeros_like(Xf)
    for start in range(0, len(Xf), chunk):
        xb = Xf[start:start + chunk]
        acc = np.zeros_like(xb)
        for _ in range(n_samples):
            ref = bg[rng.integers(0, len(bg), len(xb))]
            alpha = rng.random((len(xb), 1)).astype(np.float32)
            pt = tf.convert_to_tensor(ref + alpha * (xb - ref))
            with tf.GradientTape() as tape:
                tape.watch(pt)
                yv = model(pt, training=False)
            acc += tape.gradient(yv, pt).numpy() * (xb - ref)
        out[start:start + chunk] = acc / n_samples
    return out


def compute_shap(name, model, X_bg, X_ex, seed, cfg):
    rng = np.random.default_rng(seed)
    bg = X_bg[rng.choice(len(X_bg), min(cfg["n_background"], len(X_bg)), replace=False)]
    n_f = X_ex.shape[1]
    try:
        import shap
    except ImportError:
        shap = None
    if name == "fnn":
        vals = expected_gradients(model=model, background=bg, X=X_ex, n_samples=cfg["nsamples"], seed=seed )
        return _to_2d(vals, n_f), "expected_gradients(built-in)"
        return expected_gradients(model, bg, X_ex, cfg["nsamples"], seed), "expected_gradients(built-in)"
    if shap is None:
        raise ImportError("package 'shap' is required to explain non-ANN models")
    if name == "logistic":
        return _to_2d( shap.LinearExplainer(model, bg).shap_values(X_ex), n_f), "shap.LinearExplainer"
    if name == "rf":
        return _to_2d(shap.TreeExplainer(model).shap_values(X_ex), n_f ), "shap.TreeExplainer"
    if name == "xgb":
        import xgboost as xgb
        booster = model.get_booster()
        dmatrix = xgb.DMatrix(X_ex,feature_names=booster.feature_names)
        contrib = booster.predict(dmatrix,pred_contribs=True )
        if contrib.ndim == 3:
            contrib = contrib[:, :, 1]
        sv = contrib[:, :-1]
        return _to_2d(sv, n_f), "XGBoost_native_SHAP"
    raise ValueError(f"No SHAP explainer for model '{name}'")


def summarize_shap_unit(sv_list, X_ex):
    S = np.stack(sv_list)                  # (seeds, samples, features)
    imp_seeds = np.abs(S).mean(axis=1)     # mean |SHAP| per seed
    sv_mean = S.mean(axis=0)               # seed-averaged signed SHAP
    xc, sc = X_ex - X_ex.mean(0), sv_mean - sv_mean.mean(0)
    den = np.sqrt((xc ** 2).sum(0) * (sc ** 2).sum(0))
    corr = np.divide((xc * sc).sum(0), den, out=np.zeros(X_ex.shape[1]), where=den > 0)
    return dict(imp=imp_seeds.mean(0), imp_seeds=imp_seeds, sv_mean=sv_mean, corr=corr)


def shap_stability(imp_seeds, top_n):
    n = imp_seeds.shape[0]
    if n < 2:
        return np.nan, np.nan
    rho = np.corrcoef(np.apply_along_axis(rankdata, 1, imp_seeds))
    iu = np.triu_indices(n, 1)
    tops = [set(np.argsort(-v)[:top_n]) for v in imp_seeds]
    jac = [len(tops[i] & tops[j]) / len(tops[i] | tops[j]) for i, j in zip(*iu)]
    return float(np.nanmean(rho[iu])), float(np.mean(jac))


def write_shap_outputs(records, outdir, top_n, save_values):
    long_rows, stab_rows, groups = [], [], {}
    for r in records:
        feats = np.asarray(r["features"])
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{r['strategy']}_{r['train']}_to_{r['test']}_{r['model']}")
        sd = r["imp_seeds"].std(axis=0)
        top = np.argsort(-r["imp"])[:top_n]
        for rank, j in enumerate(top, 1):
            long_rows.append(dict(strategy=r["strategy"], train=r["train"], test=r["test"],
                                  model=r["model"], rank=rank, feature=feats[j],
                                  mean_abs_shap=r["imp"][j], sd_across_seeds=sd[j],
                                  feature_shap_corr=r["corr"][j], n_seeds=r["n_seeds"]))
        with open(os.path.join(outdir, f"shap_top{top_n}_{tag}.txt"), "w") as fh:
            for j in top:
                fh.write(f"{feats[j]}\t{r['imp'][j]:.6f}\n")
        if save_values:
            pd.DataFrame(r["sv_mean"], index=r["sample_ids"], columns=feats).to_csv(
                os.path.join(outdir, f"shap_values_{tag}.csv"))
        rho, jac = shap_stability(r["imp_seeds"], top_n)
        stab_rows.append(dict(strategy=r["strategy"], train=r["train"], test=r["test"],
                              model=r["model"], n_seeds=r["n_seeds"],
                              mean_spearman_across_seeds=rho, mean_topN_jaccard_across_seeds=jac))
        groups.setdefault((r["strategy"], r["model"]), []).append(r)
    pd.DataFrame(long_rows).to_csv(os.path.join(outdir, f"shap_top{top_n}_importance.csv"), index=False)
    pd.DataFrame(stab_rows).to_csv(os.path.join(outdir, "shap_stability.csv"), index=False)

    cons_all = []
    for (strat, model), recs in groups.items():
        if len(recs) < 2:
            continue
        mk = lambda key: pd.concat([pd.Series(r[key], index=r["features"]) for r in recs], axis=1)
        imp, cor = mk("imp").fillna(0.0), mk("corr")
        in_top = pd.concat([pd.Series(r["imp"], index=r["features"]).rank(ascending=False, method="first") <= top_n
                            for r in recs], axis=1).fillna(False).astype(bool)
        mean_cor = cor.mean(axis=1)
        cons = pd.DataFrame({
            "strategy": strat, "model": model, "n_units": len(recs),
            "mean_abs_shap": imp.mean(axis=1), "n_units_in_topN": in_top.sum(axis=1),
            "mean_feature_shap_corr": mean_cor,
            "direction_consistency": np.sign(cor).eq(np.sign(mean_cor), axis=0).sum(axis=1) / cor.notna().sum(axis=1)})
        cons_all.append(cons.sort_values("mean_abs_shap", ascending=False).head(top_n)
                        .rename_axis("feature").reset_index())
    if cons_all:
        pd.concat(cons_all).to_csv(os.path.join(outdir, f"shap_consensus_top{top_n}.csv"), index=False)
