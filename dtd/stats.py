import numpy as np
import pandas as pd
from scipy import stats

from dtd.experiment import METRICS

PAIRS = [("S1", "S3"), ("S2", "S4"), ("S1", "S2"), ("S3", "S4")]


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    cols = [m for m in METRICS if m in fold_df] + ["n_features"]
    g = fold_df.groupby("scenario")[cols]
    mean, sd = g.mean(), g.std(ddof=1)
    out = pd.DataFrame(index=mean.index)
    for m in cols:
        if m == "n_features":
            out["n_features_mean"] = mean[m]
        else:
            out[f"{m}_mean"], out[f"{m}_sd"] = mean[m], sd[m]
    return out


def compare(fold_df, a, b, metric, alpha=0.05) -> dict:
    """Uji berpasangan per lipatan: Shapiro pada selisih -> t-test atau Wilcoxon."""
    xa = fold_df[fold_df.scenario == a].sort_values("fold")[metric].to_numpy()
    xb = fold_df[fold_df.scenario == b].sort_values("fold")[metric].to_numpy()
    d = xb - xa
    res = {"a": a, "b": b, "metric": metric, "mean_diff": float(d.mean()),
           "shapiro_p": np.nan}
    if np.allclose(d, 0):
        res.update(test="identik", p_value=1.0, significant=False)
        return res
    sh = stats.shapiro(d).pvalue if len(d) >= 3 and np.ptp(d) > 0 else 0.0
    res["shapiro_p"] = float(sh)
    if sh > alpha:
        p = stats.ttest_rel(xb, xa).pvalue
        res["test"] = "paired t-test"
    else:
        p = stats.wilcoxon(xb, xa).pvalue
        res["test"] = "Wilcoxon"
    res.update(p_value=float(p), significant=bool(p < alpha))
    return res


def holm(p_values) -> np.ndarray:
    """Koreksi Holm-Bonferroni untuk perbandingan berganda."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1.0, p[order] * (m - np.arange(m))))
    out = np.empty(m)
    out[order] = adj
    return out


def compare_all(fold_df, metrics=("recall", "auc"), alpha=0.05) -> pd.DataFrame:
    out = pd.DataFrame([compare(fold_df, a, b, m) for a, b in PAIRS for m in metrics])
    out["p_holm"] = holm(out.p_value)
    out["significant_holm"] = out.p_holm < alpha
    return out


def pooled_confusion(fold_df) -> pd.DataFrame:
    return fold_df.groupby("scenario")[["tp", "tn", "fp", "fn"]].sum()
