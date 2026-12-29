import pandas as pd
from dtd import paths
from dtd.data import FEATURES, INVALID_ZERO_COLS, load_data


def test_load_shape_and_classes():
    X, y = load_data()
    assert X.shape == (768, 8)
    assert list(X.columns) == FEATURES
    assert y.value_counts().to_dict() == {0: 500, 1: 268}


def test_invalid_zeros_become_nan():
    X, _ = load_data()
    nan = X.isna().sum().to_dict()
    assert nan["Glucose"] == 5
    assert nan["BloodPressure"] == 35
    assert nan["SkinThickness"] == 227
    assert nan["Insulin"] == 374
    assert nan["BMI"] == 11


def test_valid_zero_columns_untouched():
    X, _ = load_data()
    assert (X["Pregnancies"] == 0).sum() > 0
    assert X["DiabetesPedigreeFunction"].notna().all()
    assert X["Age"].notna().all()


def test_paths_respect_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DT_RESULTS_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("DT_MODEL_DIR", str(tmp_path / "m"))
    assert paths.results_dir() == tmp_path / "r" and paths.results_dir().exists()
    assert paths.models_dir() == tmp_path / "m" and paths.models_dir().exists()
