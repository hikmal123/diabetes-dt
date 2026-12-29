import math

import numpy as np
import pandas as pd

from dtd.data import FEATURES

DISCLAIMER = "Hasil ini bukan diagnosis medis."


def _fmt(x: float) -> str:
    return f"{x:g}"


def validate_inputs(meta: dict, values: dict) -> list[str]:
    errors = []
    for f in meta["features"]:
        v = values.get(f)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            errors.append(f"{f} wajib diisi.")
            continue
        lo, hi = meta["ranges"][f]["min"], meta["ranges"][f]["max"]
        if not lo <= float(v) <= hi:
            errors.append(f"{f} harus di antara {_fmt(lo)} dan {_fmt(hi)}.")
    return errors


def predict_risk(model, meta: dict, values: dict) -> dict:
    errors = validate_inputs(meta, values)
    if errors:
        raise ValueError("; ".join(errors))
    row = {f: (float(values[f]) if f in meta["features"] else np.nan) for f in FEATURES}
    X = pd.DataFrame([row], columns=FEATURES)
    prob = float(model.predict_proba(X)[0, 1])
    label = int(model.predict(X)[0])
    return {"label": label,
            "label_text": "Berisiko" if label == 1 else "Tidak berisiko",
            "probability": prob}
