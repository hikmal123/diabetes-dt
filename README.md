# Klasifikasi Risiko Diabetes – Decision Tree + Information Gain (Streamlit)

Eksperimen 4 skenario Decision Tree pada Pima Indians Diabetes (S1 entropy+semua fitur, S2 gini+semua fitur, S3 entropy+IG top-k, S4 gini+IG top-k) dengan stratified 10-fold × 3 dan grid search bersarang, lalu aplikasi web Streamlit (halaman Prediksi + Hasil Eksperimen).

## Instalasi
```
pip install -r requirements.txt
```

## Menjalankan
1. Eksperimen utama (±7 menit pada 2 inti): `python scripts/run_experiment.py --n-jobs 2`
2. Black-box + uji konsistensi 50 data: `python scripts/check_consistency.py`
3. Ringkasan tabel dan grafik untuk artikel: `python scripts/make_proposal_summary.py`
4. Aplikasi web: `streamlit run app/Prediksi.py`
5. Tes otomatis: `pytest`

## Struktur
- `data/diabetes.csv` – dataset Kaggle (768 × 9)
- `dtd/` – logika: data, pipeline, eksperimen, statistik, model akhir, prediksi
- `scripts/` – menjalankan eksperimen, uji konsistensi, ringkasan
- `app/` – Streamlit (`Prediksi.py`, `pages/1_Hasil_Eksperimen.py`)
- `results/` – fold_scores, summary, ig_folds, ig_ranking, stats, confusion, best_model.json, blackbox, consistency, ringkasan_untuk_artikel.md, grafik PNG
- `models/` – model.joblib, model_meta.json

Semua proses acak memakai `random_state=42`. Entropy di scikit-learn setara kriteria C4.5, bukan C4.5 penuh. Aplikasi bukan alat diagnosis medis.
