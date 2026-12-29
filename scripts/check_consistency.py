"""Uji konsistensi web vs model offline (>= 50 data) dan catat hasil black-box testing."""
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from dtd.data import FEATURES, load_data  # noqa: E402
from dtd.final_model import load_model  # noqa: E402
from dtd.paths import results_dir  # noqa: E402

APP = str(ROOT / "app" / "Prediksi.py")


def sample_rows(X, y, meta, n, seed=42) -> list:
    """Ambil n indeks acak berstrata kelas yang semua fitur terpilihnya terisi."""
    ok = X[meta["features"]].notna().all(axis=1)
    idx, _ = train_test_split(X.index[ok], train_size=n, stratify=y[ok], random_state=seed)
    return sorted(idx)


def check_consistency(n: int = 50, seed: int = 42) -> pd.DataFrame:
    X, y = load_data()
    model, meta = load_model()
    out = []
    for i in sample_rows(X, y, meta, n, seed):
        at = AppTest.from_file(APP, default_timeout=60).run()
        for f in meta["features"]:
            at.number_input(key=f).set_value(float(X.loc[i, f]))
        at.button[0].click().run()
        app = at.session_state["last_result"]
        full = X.loc[[i], FEATURES]
        prob_off = float(model.predict_proba(full)[0, 1])
        lab_off = int(model.predict(full)[0])
        out.append({"row": int(i), "label_app": app["label"], "label_offline": lab_off,
                    "prob_app": app["probability"], "prob_offline": prob_off,
                    "match": app["label"] == lab_off and app["probability"] == prob_off})
    return pd.DataFrame(out)


def run_blackbox() -> pd.DataFrame:
    xml = results_dir() / "_blackbox.xml"
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_app_prediksi.py", "-q",
                    f"--junitxml={xml}"], cwd=ROOT, check=False, capture_output=True)
    rows = []
    for tc in ET.parse(xml).getroot().iter("testcase"):
        failed = any(c.tag in ("failure", "error") for c in tc)
        rows.append({"kasus": tc.get("name"), "hasil": "gagal" if failed else "lulus"})
    xml.unlink()
    return pd.DataFrame(rows)


def main():
    out = results_dir()
    bb = run_blackbox()
    bb.to_csv(out / "blackbox.csv", index=False)
    df = check_consistency()
    df.to_csv(out / "consistency.csv", index=False)
    print(f"Black-box: {(bb.hasil == 'lulus').sum()}/{len(bb)} lulus")
    print(f"Konsistensi: {df.match.sum()}/{len(df)} identik")
    if not df.match.all() or (bb.hasil != "lulus").any():
        sys.exit(1)


if __name__ == "__main__":
    main()
