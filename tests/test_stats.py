import numpy as np
import pandas as pd
import pytest

from dtd.stats import PAIRS, compare, compare_all, pooled_confusion, summarize


def _df(a_vals, b_vals, metric="recall"):
    rows = []
    for i, (a, b) in enumerate(zip(a_vals, b_vals)):
        rows.append({"scenario": "A", "fold": i, metric: a})
        rows.append({"scenario": "B", "fold": i, metric: b})
    return pd.DataFrame(rows)


def test_summarize_mean_sd():
    df = pd.DataFrame({"scenario": ["S1"] * 3, "fold": [0, 1, 2],
                       "accuracy": [0.7, 0.8, 0.9], "precision": [0.5] * 3,
                       "recall": [0.6] * 3, "f1": [0.5] * 3, "auc": [0.8] * 3,
                       "n_features": [8] * 3})
    s = summarize(df)
    assert s.loc["S1", "accuracy_mean"] == pytest.approx(0.8)
    assert s.loc["S1", "accuracy_sd"] == pytest.approx(0.1)
    assert s.loc["S1", "n_features_mean"] == 8


def test_compare_picks_ttest_for_normal_diffs():
    rng = np.random.default_rng(0)
    a = rng.normal(0.6, 0.05, 30)
    b = a + rng.normal(0.05, 0.01, 30)
    r = compare(_df(a, b), "A", "B", "recall")
    assert r["test"] == "paired t-test"
    assert r["significant"] and r["mean_diff"] > 0


def test_compare_picks_wilcoxon_for_skewed_diffs():
    a = np.full(30, 0.5)
    b = a + np.array([0.0] * 25 + [0.3, 0.4, 0.5, 0.45, 0.35]) + np.linspace(0, 0.001, 30)
    r = compare(_df(a, b), "A", "B", "recall")
    assert r["test"] == "Wilcoxon"


def test_compare_identical_scores_gives_p_one():
    a = np.full(30, 0.7)
    r = compare(_df(a, a.copy()), "A", "B", "recall")
    assert r["test"] == "identik" and r["p_value"] == 1.0 and not r["significant"]


def test_mean_diff_sign():
    r = compare(_df([0.5, 0.6, 0.55, 0.52], [0.4, 0.5, 0.45, 0.43]), "A", "B", "recall")
    assert r["mean_diff"] < 0


def test_compare_all_only_recall_and_auc():
    rows = []
    rng = np.random.default_rng(1)
    for s in ["S1", "S2", "S3", "S4"]:
        for i in range(10):
            rows.append({"scenario": s, "fold": i, "recall": rng.random(), "auc": rng.random()})
    out = compare_all(pd.DataFrame(rows))
    assert set(out.metric) == {"recall", "auc"}
    assert len(out) == len(PAIRS) * 2


def test_pooled_confusion_sums():
    df = pd.DataFrame({"scenario": ["S1", "S1"], "tp": [1, 2], "tn": [3, 4],
                       "fp": [5, 6], "fn": [7, 8]})
    c = pooled_confusion(df)
    assert c.loc["S1"].to_dict() == {"tp": 3, "tn": 7, "fp": 11, "fn": 15}


def test_compare_all_adds_holm_adjustment():
    rows = []
    rng = np.random.default_rng(2)
    for s in ["S1", "S2", "S3", "S4"]:
        for i in range(10):
            rows.append({"scenario": s, "fold": i, "recall": rng.random(), "auc": rng.random()})
    out = compare_all(pd.DataFrame(rows))
    p = out.p_value.to_numpy()
    order = np.argsort(p)
    m = len(p)
    expected = np.maximum.accumulate(np.minimum(1, p[order] * (m - np.arange(m))))
    np.testing.assert_allclose(out.p_holm.to_numpy()[order], expected)
    assert (out.significant_holm == (out.p_holm < 0.05)).all()
