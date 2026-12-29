from pathlib import Path

import numpy as np
import pandas as pd

from dtd.paths import DATA_PATH

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Muat Pima; nol tidak wajar pada 5 kolom dijadikan NaN (data hilang)."""
    df = pd.read_csv(path)
    X = df[FEATURES].astype(float)
    X[INVALID_ZERO_COLS] = X[INVALID_ZERO_COLS].replace(0.0, np.nan)
    return X, df["Outcome"].astype(int)
