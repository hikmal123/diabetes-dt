import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)

from dtd.pipeline import SCENARIOS, build_pipeline, param_grid

METRICS = ["accuracy", "precision", "recall", "f1", "auc"]


def _outer(outer_splits, outer_repeats, seed):
    return RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=outer_repeats,
                                   random_state=seed)


def run_scenario(name, X, y, outer_splits=10, outer_repeats=3, inner_splits=5,
                 seed=42, n_jobs=1, grid=None) -> pd.DataFrame:
    """CV bersarang: grid search (skor F1) di data latih tiap lipatan luar."""
    cfg = SCENARIOS[name]
    grid = grid if grid is not None else param_grid(cfg["select"])
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, te) in enumerate(_outer(outer_splits, outer_repeats, seed).split(X, y)):
        gs = GridSearchCV(build_pipeline(cfg["criterion"], cfg["select"], seed), grid,
                          scoring="f1", cv=inner, refit=True, n_jobs=n_jobs)
        gs.fit(X.iloc[tr], y.iloc[tr])
        m = gs.best_estimator_
        yt = y.iloc[te]
        pred = m.predict(X.iloc[te])
        proba = m.predict_proba(X.iloc[te])[:, 1]
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        if cfg["select"]:
            feats = list(X.columns[m.named_steps["selector"].get_support()])
        else:
            feats = list(X.columns)
        rows.append({
            "scenario": name, "fold": fold,
            "accuracy": accuracy_score(yt, pred),
            "precision": precision_score(yt, pred, zero_division=0),
            "recall": recall_score(yt, pred, zero_division=0),
            "f1": f1_score(yt, pred, zero_division=0),
            "auc": roc_auc_score(yt, proba),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "n_features": len(feats),
            "selected_features": json.dumps(feats),
            "best_params": json.dumps({k: v for k, v in gs.best_params_.items()}),
        })
    return pd.DataFrame(rows)


def run_all(X, y, **kw) -> pd.DataFrame:
    return pd.concat([run_scenario(s, X, y, **kw) for s in SCENARIOS], ignore_index=True)


def fold_ig_scores(X, y, outer_splits=10, outer_repeats=3, seed=42) -> pd.DataFrame:
    """Skor Information Gain (mutual information) dihitung hanya pada data latih tiap lipatan."""
    rows = []
    for fold, (tr, _) in enumerate(_outer(outer_splits, outer_repeats, seed).split(X, y)):
        Xi = SimpleImputer(strategy="median").fit_transform(X.iloc[tr])
        sc = mutual_info_classif(Xi, y.iloc[tr], random_state=seed)
        ranks = (-sc).argsort().argsort() + 1
        rows += [{"fold": fold, "feature": f, "score": float(s), "rank": int(r)}
                 for f, s, r in zip(X.columns, sc, ranks)]
    return pd.DataFrame(rows)
