from functools import partial

from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

SCENARIOS = {
    "S1": {"criterion": "entropy", "select": False},
    "S2": {"criterion": "gini", "select": False},
    "S3": {"criterion": "entropy", "select": True},
    "S4": {"criterion": "gini", "select": True},
}


def build_pipeline(criterion: str, select: bool, seed: int = 42) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if select:
        score = partial(mutual_info_classif, random_state=seed)
        steps.append(("selector", SelectKBest(score_func=score, k=5)))
    steps.append(("tree", DecisionTreeClassifier(criterion=criterion, random_state=seed)))
    return Pipeline(steps)


def param_grid(select: bool) -> dict:
    grid = {"tree__max_depth": [3, 4, 5, 6, None],
            "tree__min_samples_leaf": [1, 3, 5, 10]}
    if select:
        grid["selector__k"] = [3, 4, 5, 6]
    return grid
