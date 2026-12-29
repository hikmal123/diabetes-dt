import pandas as pd
import pytest

from dtd.data import FEATURES, load_data
from dtd.final_model import fit_final, load_model, save_model, select_best


def _summary(rows):
    return pd.DataFrame(rows, columns=["scenario", "recall_mean", "auc_mean",
                                       "n_features_mean"]).set_index("scenario")


def test_select_best_prefers_higher_recall():
    s = _summary([("S1", 0.60, 0.85, 8), ("S2", 0.70, 0.75, 8)])
    assert select_best(s) == "S2"


def test_select_best_tie_within_one_point_uses_auc():
    s = _summary([("S1", 0.700, 0.78, 8), ("S3", 0.695, 0.81, 4), ("S2", 0.60, 0.90, 8)])
    assert select_best(s) == "S3"


def test_select_best_tie_then_fewer_features():
    s = _summary([("S1", 0.70, 0.80, 8), ("S3", 0.70, 0.80, 3)])
    assert select_best(s) == "S3"


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_fit_final_meta_features_match_selector(data):
    m, meta = fit_final(*data, "S3")
    sup = m.named_steps["selector"].get_support()
    assert meta["features"] == [f for f, k in zip(FEATURES, sup) if k]
    m1, meta1 = fit_final(*data, "S1")
    assert meta1["features"] == FEATURES
    assert meta["scenario"] == "S3" and meta["criterion"] == "entropy"
    assert meta["n_train"] == 768


def test_ranges_ignore_invalid_zeros(data):
    _, meta = fit_final(*data, "S1")
    assert meta["ranges"]["Glucose"]["min"] > 0
    assert meta["ranges"]["Pregnancies"]["min"] == 0


def test_save_load_roundtrip(data, tmp_path, monkeypatch):
    monkeypatch.setenv("DT_MODEL_DIR", str(tmp_path))
    m, meta = fit_final(*data, "S4")
    save_model(m, meta)
    m2, meta2 = load_model()
    X = data[0]
    assert (m.predict_proba(X) == m2.predict_proba(X)).all()
    assert meta2 == meta


def test_meta_records_final_selector_ig_scores(data):
    _, meta = fit_final(*data, "S4")
    assert set(meta["ig_scores_final"]) == set(FEATURES)
    top = sorted(meta["ig_scores_final"], key=meta["ig_scores_final"].get, reverse=True)
    assert set(top[:len(meta["features"])]) == set(meta["features"])
    _, meta1 = fit_final(*data, "S1")
    assert meta1["ig_scores_final"] is None
