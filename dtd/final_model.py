import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from dtd.pipeline import SCENARIOS, build_pipeline, param_grid
from dtd.paths import models_dir

RECALL_TIE = 0.01


def select_best(summary_df: pd.DataFrame) -> str:
    """Recall dalam 1 poin dari tertinggi dianggap setara -> AUC tertinggi -> fitur paling sedikit."""
    s = summary_df
    tied = s[s["recall_mean"] >= s["recall_mean"].max() - RECALL_TIE - 1e-12]
    tied = tied.sort_values(["auc_mean", "n_features_mean"], ascending=[False, True])
    return str(tied.index[0])


def fit_final(X, y, scenario, seed=42, inner_splits=5):
    cfg = SCENARIOS[scenario]
    gs = GridSearchCV(build_pipeline(cfg["criterion"], cfg["select"], seed),
                      param_grid(cfg["select"]), scoring="f1",
                      cv=StratifiedKFold(inner_splits, shuffle=True, random_state=seed),
                      refit=True)
    gs.fit(X, y)
    model = gs.best_estimator_
    if cfg["select"]:
        sel = model.named_steps["selector"]
        feats = list(X.columns[sel.get_support()])
        ig_final = {f: float(s) for f, s in zip(X.columns, sel.scores_)}
    else:
        feats = list(X.columns)
        ig_final = None
    ranges = {f: {"min": float(X[f].min()), "max": float(X[f].max())} for f in X.columns}
    meta = {"scenario": scenario, "criterion": cfg["criterion"], "features": feats,
            "ranges": ranges,
            "best_params": {k: v for k, v in gs.best_params_.items()},
            "n_train": int(len(X)),
            "ig_scores_final": ig_final}
    return model, meta


def save_model(model, meta) -> None:
    d = models_dir()
    joblib.dump(model, d / "model.joblib")
    (d / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model():
    d = models_dir()
    meta = json.loads((d / "model_meta.json").read_text(encoding="utf-8"))
    return joblib.load(d / "model.joblib"), meta
