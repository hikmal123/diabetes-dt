import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer

from dtd.data import load_data
from dtd.pipeline import SCENARIOS, build_pipeline, param_grid


def test_step_names_without_selection():
    assert list(build_pipeline("gini", False).named_steps) == ["imputer", "tree"]


def test_step_names_with_selection():
    assert list(build_pipeline("entropy", True).named_steps) == ["imputer", "selector", "tree"]


def test_scenarios_definition():
    assert SCENARIOS["S1"] == {"criterion": "entropy", "select": False}
    assert SCENARIOS["S2"] == {"criterion": "gini", "select": False}
    assert SCENARIOS["S3"] == {"criterion": "entropy", "select": True}
    assert SCENARIOS["S4"] == {"criterion": "gini", "select": True}


def test_grid_sizes():
    def n(g):
        return int(np.prod([len(v) for v in g.values()]))
    assert n(param_grid(False)) == 20
    assert n(param_grid(True)) == 80
    assert param_grid(True)["selector__k"] == [3, 4, 5, 6]


def test_pipeline_handles_nan_input():
    X, y = load_data()
    assert X.isna().any().any()
    m = build_pipeline("entropy", True).fit(X, y)
    assert m.predict(X).shape == (768,)
    assert m.predict_proba(X.iloc[:5]).shape == (5, 2)


def test_selector_uses_only_training_fold():
    X, y = load_data()
    Xtr, ytr = X.iloc[:500], y.iloc[:500]
    m = build_pipeline("entropy", True).fit(Xtr, ytr)
    Xi = SimpleImputer(strategy="median").fit_transform(Xtr)
    expected = mutual_info_classif(Xi, ytr, random_state=42)
    np.testing.assert_allclose(m.named_steps["selector"].scores_, expected)
