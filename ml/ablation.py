"""Before/after attribution for Capstone-II: how much of the change comes from new labels vs new features.

Runs the same repeated stratified CV and model choice as ml/train.py, on the current labels, twice:
once with the 14 Capstone-I features and once with all features. Together with the saved Capstone-I
metrics (old labels, old features) this splits the change into a label effect and a feature effect.

    python -m ml.ablation          # writes ml/artifacts/ablation.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from ml import config as C
from ml.train import SEED, TREE_MODELS, candidate_models

OUT = C.ARTIFACTS / "ablation.json"
BASELINE = C.ARTIFACTS / "baseline_capstone1" / "metrics.json"


def cv_auc(X: pd.DataFrame, y: np.ndarray, zones: np.ndarray, n_repeats: int = 10) -> dict:
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    models = candidate_models(pos_weight)
    n_splits = int(min(5, y.sum()))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    out = {}
    for name in TREE_MODELS:
        aucs = []
        for tr, te in rskf.split(X, y):
            if len(set(y[te])) < 2:
                continue
            p = clone(models[name]).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
        lozo = np.full(len(y), np.nan)
        for z in np.unique(zones):
            te = zones == z
            if y[~te].sum() < 3:
                continue
            lozo[te] = clone(models[name]).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        ok = ~np.isnan(lozo)
        sp = roc_auc_score(y[ok], lozo[ok]) if ok.any() and len(set(y[ok])) > 1 else None
        out[name] = {"cv_roc_auc": float(np.mean(aucs)), "cv_std": float(np.std(aucs, ddof=1)), "spatial_roc_auc": sp}
    best = max(out, key=lambda n: out[n]["cv_roc_auc"])
    return {"model": best, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[best].items()}}


def run() -> dict:
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    zones = df["zone"].to_numpy()
    base = json.loads(BASELINE.read_text()) if BASELINE.exists() else {"targets": {}}
    result = {"note": "Same CV protocol as ml/train.py (5-fold x10, leave-one-zone-out). "
                      "'capstone1' = old labels + 14 features (saved metrics); 'new_labels' = current labels + the same "
                      "14 features; 'new_labels_and_features' = current labels + all features.",
              "features_capstone1": C.FEATURES_CAPSTONE1,
              "features_added": [f for f in C.FEATURES if f not in C.FEATURES_CAPSTONE1], "targets": {}}
    for target in C.TARGETS:
        col = "flood_reported" if target == "any" else f"label_{target}"
        if col not in df:
            continue
        y = df[col].fillna(0).astype(int).to_numpy()
        if y.sum() < C.MIN_POSITIVE_WARDS:
            continue
        row = {"n_positive_now": int(y.sum())}
        b = base["targets"].get(target)
        if b:
            dep = b["models"][b["deployed_model"]]
            row["capstone1"] = {"model": b["deployed_model"], "n_positive": b["n_positive"],
                                "cv_roc_auc": b["deployed_cv_roc_auc"]["mean"],
                                "spatial_roc_auc": (dep.get("spatial_cv_leave_one_zone_out") or {}).get("roc_auc")}
        for key, feats in (("new_labels", C.FEATURES_CAPSTONE1), ("new_labels_and_features", C.FEATURES)):
            X = df[feats].astype(float).fillna(df[feats].median(numeric_only=True))
            row[key] = cv_auc(X, y, zones)
            print(f"  [{target}] {key:26s} {row[key]['model']:18s} ROC-AUC {row[key]['cv_roc_auc']:.3f}"
                  f" | spatial {row[key]['spatial_roc_auc']}")
        result["targets"][target] = row
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"  saved {C.rel(OUT)}")
    return result


if __name__ == "__main__":
    run()