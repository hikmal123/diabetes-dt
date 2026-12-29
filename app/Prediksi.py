import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from dtd.final_model import load_model  # noqa: E402
from dtd.paths import models_dir  # noqa: E402
from dtd.predict import DISCLAIMER, predict_risk, validate_inputs  # noqa: E402
from dtd.ui import apply_theme, risk_scale  # noqa: E402

LABELS = {
    "Pregnancies": "Jumlah kehamilan",
    "Glucose": "Glukosa plasma",
    "BloodPressure": "Tekanan darah diastolik",
    "SkinThickness": "Lipatan kulit trisep",
    "Insulin": "Insulin serum 2 jam",
    "BMI": "Indeks massa tubuh (BMI)",
    "DiabetesPedigreeFunction": "Skor riwayat diabetes keluarga",
    "Age": "Usia",
}
UNITS = {"Glucose": "mg/dL", "BloodPressure": "mm Hg", "SkinThickness": "mm",
         "Insulin": "mu U/ml", "Age": "tahun"}
STEPS = {"BMI": 0.1, "DiabetesPedigreeFunction": 0.01}


@st.cache_resource
def _load(model_dir: str, stamp: float):
    return load_model()


def _friendly(msg: str) -> str:
    for key, name in LABELS.items():
        if msg.startswith(key + " "):
            return name + msg[len(key):]
    return msg


st.set_page_config(page_title="Klasifikasi Risiko Diabetes", layout="centered")
apply_theme()

st.title("Klasifikasi Risiko Diabetes")
st.caption(DISCLAIMER)

mdir = models_dir()
if not (mdir / "model.joblib").exists() or not (mdir / "model_meta.json").exists():
    st.error("Model belum tersedia. Jalankan dulu: python scripts/run_experiment.py")
    st.stop()

model, meta = _load(str(mdir), (mdir / "model.joblib").stat().st_mtime)
feats = meta["features"]
st.write(f"Isi {len(feats)} data pemeriksaan di bawah. Model menghitung probabilitas "
         "diabetes dan menggolongkannya sebagai berisiko atau tidak berisiko.")

values = {}
for start in range(0, len(feats), 3):
    chunk = feats[start:start + 3]
    cols = st.columns(3)
    for col, f in zip(cols, chunk):
        r = meta["ranges"][f]
        unit = f" {UNITS[f]}" if f in UNITS else ""
        with col:
            values[f] = st.number_input(LABELS.get(f, f), value=None, key=f,
                                        step=STEPS.get(f, 1.0), format="%g",
                                        placeholder="Isi nilai")
            st.caption(f"Rentang {r['min']:g}–{r['max']:g}{unit}")

if st.button("Hitung risiko", type="primary"):
    errors = validate_inputs(meta, values)
    if errors:
        st.session_state.pop("last_result", None)
        for e in errors:
            st.error(_friendly(e))
    else:
        res = predict_risk(model, meta, values)
        st.session_state["last_result"] = res
        msg = (f"{res['label_text']}: probabilitas diabetes {res['probability']:.1%}. "
               + ("Pertimbangkan pemeriksaan lanjutan ke fasilitas kesehatan."
                  if res["label"] == 1 else "Tetap jaga pola hidup sehat."))
        (st.warning if res["label"] == 1 else st.success)(msg)
        st.markdown(risk_scale(res["probability"], res["label_text"]), unsafe_allow_html=True)
    st.caption(DISCLAIMER)

with st.expander("Tentang model"):
    how = (f"{len(feats)} fitur hasil seleksi Information Gain"
           if meta["scenario"] in ("S3", "S4") else "semua 8 fitur")
    st.write(f"Decision Tree dengan kriteria {meta['criterion']} (skenario {meta['scenario']}), "
             f"memakai {how}: {', '.join(LABELS.get(f, f) for f in feats)}. "
             "Dilatih pada data Pima Indians Diabetes (768 perempuan, usia minimal 21 tahun), "
             "jadi hasilnya belum tentu berlaku untuk populasi lain.")
