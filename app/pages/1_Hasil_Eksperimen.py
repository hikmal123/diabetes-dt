import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dtd.paths import results_dir  # noqa: E402
from dtd.ui import apply_theme  # noqa: E402

NAMES = {"S1": "S1 Entropy, semua fitur", "S2": "S2 Gini, semua fitur",
         "S3": "S3 Entropy, IG top-k", "S4": "S4 Gini, IG top-k"}
METRIC_ID = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "f1": "F1", "auc": "AUC"}
FEATURE_ID = {"Pregnancies": "Jumlah kehamilan", "Glucose": "Glukosa", "BMI": "BMI",
              "Age": "Usia", "Insulin": "Insulin", "SkinThickness": "Lipatan kulit",
              "BloodPressure": "Tekanan darah", "DiabetesPedigreeFunction": "Riwayat keluarga"}

st.set_page_config(page_title="Hasil Eksperimen", layout="wide")
apply_theme()
st.markdown("<style>.block-container{max-width:1040px}</style>", unsafe_allow_html=True)
st.title("Hasil Eksperimen")

d = results_dir()
needed = ["summary.csv", "stats.csv", "ig_ranking.csv", "confusion.csv", "best_model.json"]
if not all((d / f).exists() for f in needed):
    st.info("Hasil eksperimen belum tersedia. Jalankan scripts/run_experiment.py.")
    st.stop()

summary = pd.read_csv(d / "summary.csv", index_col="scenario")
stats = pd.read_csv(d / "stats.csv")
ig = pd.read_csv(d / "ig_ranking.csv")
conf = pd.read_csv(d / "confusion.csv", index_col="scenario")
best = json.loads((d / "best_model.json").read_text(encoding="utf-8"))
b = best["scenario"]

st.markdown(
    "Data Pima Indians Diabetes (768 data, 8 fitur). Evaluasi: stratified 10-fold "
    "cross validation diulang 3 kali (30 lipatan), grid search di dalam data latih tiap lipatan. "
    "Kriteria entropy pada scikit-learn **setara C4.5** (bukan C4.5 penuh); gini setara CART. "
    "Baseline tebakan kelas mayoritas: akurasi 65,1%.")

st.subheader(f"Model yang dipakai aplikasi: {NAMES.get(b, b)}")
m1, m2, m3, m4 = st.columns(4)
pct = lambda m: f"{summary.loc[b, m + '_mean'] * 100:.1f}%".replace(".", ",")  # noqa: E731
m1.metric("Accuracy", pct("accuracy"))
m2.metric("Recall", pct("recall"))
m3.metric("AUC", pct("auc"))
m4.metric("Fitur", len(best["features"]))
bp = best["best_params"]
st.caption(
    f"Fitur: {', '.join(FEATURE_ID.get(f, f) for f in best['features'])}. Kedalaman pohon "
    f"maksimum {bp.get('tree__max_depth')}, minimal {bp.get('tree__min_samples_leaf')} sampel "
    "per daun. Dipilih dari recall tertinggi (selisih 1 poin atau kurang dianggap setara), lalu "
    "AUC, lalu jumlah fitur paling sedikit; dilatih ulang pada seluruh 768 data. Angka di atas "
    "adalah rerata 30 lipatan, bukan hasil model akhir pada data latihnya.")

st.subheader("Kinerja empat skenario (rerata ± simpangan baku, %)")
tbl = pd.DataFrame(index=[NAMES.get(s, s) for s in summary.index])
for m, lab in METRIC_ID.items():
    tbl[lab] = [f"{summary.loc[s, m + '_mean'] * 100:.2f} ± {summary.loc[s, m + '_sd'] * 100:.2f}"
                for s in summary.index]
tbl["Fitur"] = summary["n_features_mean"].round(1).to_list()
st.dataframe(tbl, width="stretch")

long = pd.DataFrame([
    {"Skenario": NAMES.get(s, s).split(" ")[0], "Metrik": lab,
     "mean": summary.loc[s, m + "_mean"] * 100, "sd": summary.loc[s, m + "_sd"] * 100}
    for s in summary.index for m, lab in (("recall", "Recall"), ("auc", "AUC"))])
long["lo"], long["hi"] = long["mean"] - long["sd"], long["mean"] + long["sd"]
enc = dict(y=alt.Y("Skenario:N", title=None, sort=None),
           yOffset=alt.YOffset("Metrik:N", scale=alt.Scale(paddingOuter=0.3)),
           color=alt.Color("Metrik:N", legend=alt.Legend(orient="bottom", title=None),
                           scale=alt.Scale(domain=["Recall", "AUC"], range=["#B4372A", "#12263A"])))
bars = alt.Chart(long).mark_rule(strokeWidth=2).encode(
    x=alt.X("lo:Q", title="Nilai (%), titik = rerata, garis = ± 1 SD",
            scale=alt.Scale(domain=[30, 100])), x2="hi:Q", **enc)
dots = alt.Chart(long).mark_point(filled=True, size=90, opacity=1).encode(
    x="mean:Q", tooltip=["Skenario", "Metrik", alt.Tooltip("mean:Q", format=".1f")], **enc)
st.altair_chart((bars + dots).properties(height=300).configure_view(stroke=None)
                .configure_axis(grid=True, gridColor="#DCE5E3", labelFont="Public Sans",
                                titleFont="Public Sans", labelColor="#12263A",
                                titleColor="#46606F"), width="stretch")
st.caption("Garis yang saling tumpang tindih berarti selisih antarskenario kecil dibanding "
           "variasi antarlipatan; lihat uji statistik di bawah.")

st.subheader("Uji statistik berpasangan (α = 0,05)")
st_t = stats.assign(Pasangan=stats.a + " vs " + stats.b).rename(columns={
    "metric": "Metrik", "mean_diff": "Selisih rerata (kanan − kiri)", "test": "Uji",
    "p_value": "Nilai p", "significant": "Signifikan", "p_holm": "p Holm",
    "significant_holm": "Signifikan (Holm)"})
st.dataframe(st_t[["Pasangan", "Metrik", "Selisih rerata (kanan − kiri)", "Uji",
                   "Nilai p", "Signifikan", "p Holm", "Signifikan (Holm)"]].round(4),
             hide_index=True, width="stretch")
st.caption("Skor antarlipatan tidak sepenuhnya independen karena data latih saling tumpang "
           "tindih, sehingga nilai p perlu ditafsirkan hati-hati bersama selisih reratanya. "
           "Kolom Holm adalah koreksi untuk delapan uji sekaligus.")

left, right = st.columns(2)
with left:
    st.subheader("Peringkat Information Gain")
    ig_t = ig.assign(feature=ig.feature.map(lambda f: FEATURE_ID.get(f, f))).rename(columns={
        "feature": "Fitur", "score_mean": "Skor rerata", "score_sd": "SD",
        "rank_mean": "Peringkat rerata"})
    ig_t.index = range(1, len(ig_t) + 1)
    st.dataframe(ig_t.round(3), width="stretch")
    st.caption("Rerata dari 30 lipatan data latih.")
with right:
    st.subheader("Matriks konfusi gabungan")
    conf.index = [NAMES.get(s, s) for s in conf.index]
    st.dataframe(conf.rename(columns={"tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN"}),
                 width="stretch")
    st.caption("Jumlah dari 30 lipatan uji (2.304 prediksi per skenario).")
