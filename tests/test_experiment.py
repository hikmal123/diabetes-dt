import json

import pandas as pd
import pytest

from dtd.data import FEATURES, load_data
from dtd.experiment import METRICS, fold_ig_scores, run_all, run_scenario

KW = dict(outer_splits=3, outer_repeats=1)
GRID = {"tree__max_depth": [3, None], "tree__min_samples_leaf": [5]}
GRID_SEL = {**GRID, "selector__k": [3, 4]}


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_one_row_per_fold(data):
    df = run_scenario("S1", *data, grid=GRID, **KW)
    assert len(df) == 3
    assert {"scenario", "fold", *METRICS, "tp", "tn", "fp", "fn", "n_features",
            "selected_features", "best_params"} <= set(df.columns)


def test_metric_ranges(data):
    df = run_scenario("S2", *data, grid=GRID, **KW)
    assert df[METRICS].min().min() >= 0 and df[METRICS].max().max() <= 1


def test_confusion_sums_to_test_size(data):
    df = run_scenario("S1", *data, grid=GRID, **KW)
    assert (df[["tp", "tn", "fp", "fn"]].sum(axis=1) == 256).all()


def test_same_folds_across_scenarios(data):
    a = run_scenario("S1", *data, grid=GRID, **KW)
    b = run_scenario("S3", *data, grid=GRID_SEL, **KW)
    assert (a.tp + a.fn).tolist() == (b.tp + b.fn).tolist()
    assert (a.tn + a.fp).tolist() == (b.tn + b.fp).tolist()


def test_selection_scenarios_report_k_features(data):
    s3 = run_scenario("S3", *data, grid=GRID_SEL, **KW)
    s1 = run_scenario("S1", *data, grid=GRID, **KW)
    assert set(s3.n_features) <= {3, 4}
    assert (s1.n_features == 8).all()
    assert all(len(json.loads(f)) == n for f, n in zip(s3.selected_features, s3.n_features))
    assert set(json.loads(s1.selected_features[0])) == set(FEATURES)


def test_deterministic_with_seed(data):
    a = run_scenario("S4", *data, grid=GRID_SEL, **KW)
    b = run_scenario("S4", *data, grid=GRID_SEL, **KW)
    pd.testing.assert_frame_equal(a, b)


def test_run_all_has_four_scenarios(data):
    df = pd.concat([run_scenario(s, *data, grid=g, **KW) for s, g in
                    [("S1", GRID), ("S2", GRID), ("S3", GRID_SEL), ("S4", GRID_SEL)]])
    assert set(df.scenario) == {"S1", "S2", "S3", "S4"}


def test_fold_ig_has_all_features_per_fold(data):
    ig = fold_ig_scores(*data, **KW)
    assert len(ig) == 3 * 8
    for _, g in ig.groupby("fold"):
        assert sorted(g["rank"]) == list(range(1, 9))
        assert set(g.feature) == set(FEATURES)
