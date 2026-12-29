# Ringkasan hasil eksperimen untuk artikel

Data: Pima Indians Diabetes (Kaggle, 768 data). Protokol: stratified 10-fold × 3 (30 lipatan), grid search 5-fold di dalam data latih (skor F1), imputasi median dan seleksi fitur di dalam pipeline. Baseline mayoritas: akurasi 65,1%.

## Tabel hasil (rerata ± SD, %)

| Skenario | Rerata fitur | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| S1 Entropy, semua fitur | 8,00 | 74,69 ± 5,53 | 66,67 ± 10,67 | 57,18 ± 13,71 | 60,60 ± 10,32 | 78,96 ± 6,90 |
| S2 Gini, semua fitur | 8,00 | 74,34 ± 5,73 | 64,34 ± 9,62 | 60,76 ± 15,93 | 61,54 ± 10,83 | 78,70 ± 6,54 |
| S3 Entropy, IG top-k | 4,63 | 74,51 ± 5,22 | 65,08 ± 10,78 | 64,25 ± 13,23 | 63,43 ± 7,50 | 80,23 ± 5,72 |
| S4 Gini, IG top-k | 4,60 | 74,77 ± 5,25 | 63,45 ± 7,14 | 66,11 ± 16,24 | 63,81 ± 10,47 | 80,19 ± 6,40 |

## Peringkat Information Gain

| Peringkat | Fitur | Skor rerata | SD | Peringkat rerata |
|---:|---|---:|---:|---:|
| 1 | Glucose | 0,1264 | 0,0140 | 1,00 |
| 2 | BMI | 0,0840 | 0,0122 | 2,00 |
| 3 | Age | 0,0604 | 0,0126 | 3,10 |
| 4 | Insulin | 0,0384 | 0,0130 | 4,53 |
| 5 | Pregnancies | 0,0291 | 0,0141 | 5,13 |
| 6 | SkinThickness | 0,0152 | 0,0124 | 6,37 |
| 7 | BloodPressure | 0,0128 | 0,0138 | 6,80 |
| 8 | DiabetesPedigreeFunction | 0,0090 | 0,0066 | 7,07 |

## Uji statistik berpasangan (α = 0,05)

| Pasangan | Metrik | Selisih rerata (poin %) | Uji | Nilai p | Signifikan | p Holm | Signifikan (Holm) |
|---|---|---:|---|---:|---|---:|---|
| S1 vs S3 | recall | +7,07 | paired t-test | 0,0082 | ya | 0,0573 | tidak |
| S1 vs S3 | auc | +1,27 | paired t-test | 0,0836 | tidak | 0,5015 | tidak |
| S2 vs S4 | recall | +5,35 | paired t-test | 0,0025 | ya | 0,0200 | ya |
| S2 vs S4 | auc | +1,49 | Wilcoxon | 0,1086 | tidak | 0,5431 | tidak |
| S1 vs S2 | recall | +3,58 | paired t-test | 0,2028 | tidak | 0,8111 | tidak |
| S1 vs S2 | auc | -0,25 | Wilcoxon | 0,9515 | tidak | 1,0000 | tidak |
| S3 vs S4 | recall | +1,86 | paired t-test | 0,5133 | tidak | 1,0000 | tidak |
| S3 vs S4 | auc | -0,04 | paired t-test | 0,9506 | tidak | 1,0000 | tidak |

Catatan: skor antarlipatan tidak sepenuhnya independen (data latih tumpang tindih), sehingga nilai p cenderung terlalu kecil; nilai p dibaca bersama selisih reratanya. Kolom p Holm adalah koreksi Holm-Bonferroni untuk 8 uji.

## Matriks konfusi gabungan

| Skenario | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| S1 | 460 | 1261 | 239 | 344 |
| S2 | 489 | 1224 | 276 | 315 |
| S3 | 517 | 1200 | 300 | 287 |
| S4 | 532 | 1191 | 309 | 272 |

## Model untuk aplikasi web

S4 Gini, IG top-k; fitur: Pregnancies, Glucose, BMI; parameter: {'selector__k': 3, 'tree__max_depth': 5, 'tree__min_samples_leaf': 10}; dilatih ulang pada seluruh 768 data.

Skor IG pada model akhir (seluruh data, satu kali hitung): Glucose 0,1177; BMI 0,0810; Pregnancies 0,0610; Age 0,0514; DiabetesPedigreeFunction 0,0146; Insulin 0,0128; SkinThickness 0,0124; BloodPressure 0,0018. Estimator mutual information berbasis tetangga terdekat peka terhadap data, sehingga fitur terpilih model akhir dapat berbeda dari peringkat rerata 30 lipatan; perbedaan ini perlu dijelaskan di artikel.

Catatan penafsiran:

- Skenario terbaik (S4) dipilih dari estimasi CV yang sama dengan yang dilaporkan, sehingga angkanya sedikit optimistis; selisih tipis terhadap ambang (accuracy 74%, AUC 0,80) sebaiknya ditulis sebagai capaian batas.
- Bandingkan skenario pemenang dengan pesaing terdekat pada tabel uji: selisih yang tidak signifikan berarti keduanya setara secara statistik.
- Uji konsistensi memakai 50 baris dari data latih model akhir; uji ini memeriksa kesamaan keluaran aplikasi dan model offline, bukan kemampuan generalisasi.

## Indikator keberhasilan proposal

| Indikator | Angka | Status |
|---|---|---|
| Kinerja model | accuracy 74,77%, AUC 0,8019 (S4) | tercapai |
| Pengaruh seleksi fitur | recall S1→S3 +7,07 poin, S2→S4 +5,35 poin | tercapai |
| Kekuatan bukti | 8 uji dengan nilai p, α = 0,05, selisih rerata | tercapai |
| Aplikasi web (black-box) | 9/9 kasus lulus | tercapai |
| Aplikasi web (konsistensi) | 50/50 data identik | tercapai |

## Bagian proposal yang angkanya perlu diganti

- Abstrak (kalimat hasil uji awal)
- Tabel 3.3 dan Lampiran 2 (hasil uji awal)
- PPT slide 13 (hasil awal)
- Naskah presentasi, penutup slide 17

Grafik: grafik_recall_auc.png, grafik_ig.png
