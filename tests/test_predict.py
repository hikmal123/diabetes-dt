import numpy as np
import pandas as pd
import pytest

from dtd.data import FEATURES, load_data
from dtd.final_model import fit_final
from dtd.predict import DISCLAIMER, predict_risk, validate_inputs


@pytest.fixture(scope="module")
def fitted():
    X, y = load_data()
    model, meta = fit_final(X, y, "S4")
    return X, model, meta


def _valid_values(meta):
    return {f: (meta["ranges"][f]["min"] + meta["ranges"][f]["max"]) / 2 for f in meta["features"]}


def test_disclaimer_text():
    assert DISCLAIMER == "Hasil ini bukan diagnosis medis."


def test_valid_input_returns_label_and_probability(fitted):
    _, model, meta = fitted
    r = predict_risk(model, meta, _valid_values(meta))
    assert r["label"] in (0, 1)
    assert r["label_text"] in ("Berisiko", "Tidak berisiko")
    assert 0 <= r["probability"] <= 1


def test_missing_field_reports_error(fitted):
    _, model, meta = fitted
    v = _valid_values(meta)
    v[meta["features"][0]] = None
    assert validate_inputs(meta, v)
    with pytest.raises(ValueError):
        predict_risk(model, meta, v)
    v.pop(meta["features"][0])
    assert validate_inputs(meta, v)


def test_below_min_and_above_max_rejected(fitted):
    _, _, meta = fitted
    f = meta["features"][0]
    for bad in (meta["ranges"][f]["min"] - 1, meta["ranges"][f]["max"] + 1):
        v = _valid_values(meta)
        v[f] = bad
        assert validate_inputs(meta, v)


def test_exact_min_and_max_accepted(fitted):
    _, _, meta = fitted
    for key in ("min", "max"):
        v = {f: meta["ranges"][f][key] for f in meta["features"]}
        assert validate_inputs(meta, v) == []


def test_zero_on_invalid_zero_column_rejected(fitted):
    _, _, meta = fitted
    v = _valid_values(meta)
    v["Glucose"] = 0
    assert any("Glucose" in e for e in validate_inputs(meta, v))


def test_matches_offline_predict_proba_on_full_row(fitted):
    X, model, meta = fitted
    rows = X.dropna(subset=meta["features"]).iloc[:20]
    for _, row in rows.iterrows():
        r = predict_risk(model, meta, {f: row[f] for f in meta["features"]})
        p = model.predict_proba(row.to_frame().T[FEATURES])[0, 1]
        assert r["probability"] == p


def test_non_selected_features_do_not_matter(fitted):
    X, model, meta = fitted
    other = [f for f in FEATURES if f not in meta["features"]]
    row = X.iloc[[1]].copy()
    p1 = model.predict_proba(row)[0, 1]
    row[other] = 999.0
    assert model.predict_proba(row)[0, 1] == p1
