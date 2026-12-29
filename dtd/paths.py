import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetes.csv"


def _dir(env: str, default: str) -> Path:
    p = Path(os.environ.get(env) or ROOT / default)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    return _dir("DT_RESULTS_DIR", "results")


def models_dir() -> Path:
    return _dir("DT_MODEL_DIR", "models")
