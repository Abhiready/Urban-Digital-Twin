"""Train, evaluate and explain one flood-susceptibility model per flood mechanism.

Why per mechanism: river floods hit low ground on the Musi, while lake-breach and waterlogging floods
often hit higher, fast-growing wards. Pooling them into one label cancels the signal out.

Targets (datasets/labels/flood_reports.csv, column `mechanism`):
  river, waterlogging, lake_breach, plus `any` (all reports pooled, kept for comparison).
A target is trained only if at least MIN_POSITIVE_WARDS wards carry it.

Evaluation, per target (n = 145 wards, so it is deliberately strict):
  * 10 × repeated stratified 5-fold CV (mean ± std of ROC-AUC, PR-AUC, F1, precision, recall, Brier)
  * leave-one-zone-out spatial CV
  * displayed susceptibility is each ward's out-of-fold probability
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml import config as C

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
TREE_MODELS = ("Random Forest", "XGBoost", "Gradient Boosting")


def candidate_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3)),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_depth=5, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=1, reg_lambda=2.0, scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=SEED, n_jobs=2),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED),
    }


def best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.9, 86)
    return float(grid[np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])])


def metrics_at(y, p, t) -> dict:
    yhat = (p >= t).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "f1": f1_score(y, yhat, zero_division=0), "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0), "brier": brier_score_loss(y, p),
    }


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return {k: {"mean": round(float(df[k].mean()), 4), "std": round(float(df[k].std()), 4)} for k in df.columns}


def _r(d: dict) -> dict:
    return {k: round(float(v), 4) for k, v in d.items()}


def train_target(target: str, X: pd.DataFrame, y: np.ndarray, zones: np.ndarray, keys: pd.Series,
                 n_repeats: int) -> tuple[dict, np.ndarray, np.ndarray]:
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    models = candidate_models(pos_weight)
    n_splits = int(min(5, y.sum()))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    cv_key = f"cv_{n_splits}fold_x{n_repeats}"
    results, oofs = {}, {}
    for name, model in models.items():
        rows, s, c = [], np.zeros(len(y)), np.zeros(len(y))
        for tr, te in rskf.split(X, y):
            m = clone(model).fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            s[te] += p
            c[te] += 1
            if len(set(y[te])) > 1:
                rows.append(metrics_at(y[te], p, 0.5))
        oof = s / c
        t = best_threshold(y, oof)
        # spatial CV — skip a held-out zone if the remaining zones have too few positives to learn from
        lozo = np.full(len(y), np.nan)
        skipped_zones = []
        for z in np.unique(zones):
            te = zones == z
            if y[~te].sum() < 3:
                skipped_zones.append(str(z))
                continue
            lozo[te] = clone(model).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        ok = ~np.isnan(lozo)
        spatial = _r(metrics_at(y[ok], lozo[ok], t)) if ok.any() and len(set(y[ok])) > 1 else None
        if spatial is not None and skipped_zones:
            spatial["zones_not_testable"] = skipped_zones
        results[name] = {
            cv_key: summarize(rows), "oof": _r(metrics_at(y, oof, t)), "oof_threshold": round(t, 3),
            "spatial_cv_leave_one_zone_out": spatial,
            "confusion_matrix_oof": confusion_matrix(y, (oof >= t).astype(int)).tolist(),
            "roc_curve_oof": [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(*roc_curve(y, oof)[:2])],
        }
        oofs[name] = oof
        sp = f"{spatial['roc_auc']:.3f}" if spatial else "n/a"
        print(f"    {name:32s} ROC-AUC {results[name][cv_key]['roc_auc']['mean']:.3f} ± {results[name][cv_key]['roc_auc']['std']:.3f}"
              f" | spatial {sp} | F1@{t:.2f} {results[name]['oof']['f1']:.3f}")

    deployed = max(TREE_MODELS, key=lambda n: results[n][cv_key]["roc_auc"]["mean"])
    final = clone(models[deployed]).fit(X, y)
    pi = permutation_importance(final, X, y, scoring="roc_auc", n_repeats=30, random_state=SEED)
    ex = shap.TreeExplainer(final)
    sv = ex.shap_values(X)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    base = float(np.atleast_1d(ex.expected_value)[-1])

    joblib.dump({"model": final, "features": C.FEATURES, "name": deployed, "target": target,
                 "threshold": results[deployed]["oof_threshold"], "fill": X.median().to_dict()}, C.model_file(target))
    C.shap_file(target).write_text(json.dumps({
        "model": deployed, "target": target,
        "output": "probability" if deployed == "Random Forest" else "log-odds",
        "base_value": round(base, 5), "features": C.FEATURES,
        "values": {k: [round(float(v), 5) for v in row] for k, row in zip(keys, sv)},
        "mean_abs": {f: round(float(v), 5) for f, v in zip(C.FEATURES, np.abs(sv).mean(axis=0))},
    }), encoding="utf-8")

    best_lr = results["Logistic Regression (baseline)"][cv_key]["roc_auc"]["mean"]
    summary = {
        "label": C.TARGETS[target], "n_positive": int(y.sum()), "cv_key": cv_key,
        "deployed_model": deployed, "models": results,
        "deployed_cv_roc_auc": results[deployed][cv_key]["roc_auc"],
        "baseline_cv_roc_auc": best_lr,
        "permutation_importance": {f: {"mean": round(float(m), 4), "std": round(float(s), 4)}
                                   for f, m, s in zip(C.FEATURES, pi.importances_mean, pi.importances_std)},
        "shap_mean_abs": {f: round(float(v), 5) for f, v in zip(C.FEATURES, np.abs(sv).mean(axis=0))},
    }
    oof = oofs[deployed]
    return summary, oof, (oof >= results[deployed]["oof_threshold"]).astype(int)


def run(n_repeats: int = 10) -> dict:
    C.ensure_dirs()
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    X = df[C.FEATURES].astype(float).fillna(df[C.FEATURES].median(numeric_only=True))
    zones = df["zone"].to_numpy()
    pred = df[["ward_key", "ward_name", "zone"]].copy()
    targets, skipped = {}, {}
    print(f"  {len(df)} wards, {len(C.FEATURES)} features")
    for t in C.TARGETS:
        col = f"label_{t}"
        y = df[col].astype(int).to_numpy()
        if y.sum() < C.MIN_POSITIVE_WARDS:
            skipped[t] = f"Only {int(y.sum())} wards labelled; at least {C.MIN_POSITIVE_WARDS} needed. Add more cited reports."
            print(f"  [{t}] skipped: {skipped[t]}")
            continue
        print(f"  [{t}] {C.TARGETS[t]}: {int(y.sum())} positive wards")
        summary, oof, flag = train_target(t, X, y, zones, df["ward_key"], n_repeats)
        targets[t] = summary
        pred[f"label_{t}"] = y
        pred[f"susceptibility_{t}"] = oof.round(4)
        pred[f"predicted_{t}"] = flag
        print(f"    -> deployed {summary['deployed_model']}")
    pred.to_csv(C.PREDICTIONS_CSV, index=False)
    default = next((t for t in ("river", "waterlogging", "any") if t in targets), next(iter(targets)))
    out = {
        "task": "Ward flood susceptibility per flood mechanism (reported floods 2016–2025)",
        "n_wards": int(len(df)), "features": C.FEATURES, "feature_labels": C.FEATURE_LABELS,
        "target_labels": C.TARGETS, "targets": targets, "skipped": skipped, "default_target": default,
        "notes": [
            "Labels come from news/agency reports, so wards that are under-reported may be false negatives.",
            "Each report is tagged with a flood mechanism; 'inferred' tags (cause not stated in the source) should be verified.",
            "Displayed susceptibility is out-of-fold; SHAP explains the final model fitted on all wards.",
            "Mechanisms with few labelled wards have wide uncertainty — read the ± values.",
        ],
    }
    C.METRICS_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved {C.rel(C.METRICS_JSON)}, {C.rel(C.PREDICTIONS_CSV)} and one model + SHAP file per mechanism")
    return out


if __name__ == "__main__":
    run()
