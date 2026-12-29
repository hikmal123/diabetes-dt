"""Buat ringkasan angka, tabel, dan grafik siap pakai untuk artikel."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dtd.paths import results_dir  # noqa: E402

INDICATORS = ["Kinerja model", "Pengaruh seleksi fitur", "Kekuatan bukti",
              "Aplikasi web (black-box)", "Aplikasi web (konsistensi)"]
NAMES = {"S1": "S1 Entropy, semua fitur", "S2": "S2 Gini, semua fitur",
         "S3": "S3 Entropy, IG top-k", "S4": "S4 Gini, IG top-k"}


def _pct(x):
    return f"{x * 100:.2f}".replace(".", ",")


def _ms(s, sc, m):
    return f"{_pct(s.loc[sc, m + '_mean'])} ± {_pct(s.loc[sc, m + '_sd'])}"


def _figures(s, ig, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(s))
    w = 0.38
    ax.bar([i - w / 2 for i in x], s.recall_mean * 100, w, yerr=s.recall_sd * 100,
           capsize=3, label="Recall", color="#4C72B0")
    ax.bar([i + w / 2 for i in x], s.auc_mean * 100, w, yerr=s.auc_sd * 100,
           capsize=3, label="AUC", color="#DD8452")
    ax.set_xticks(list(x), s.index)
    ax.set_ylabel("Nilai (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Recall dan AUC per skenario (rerata ± SD, 30 lipatan)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "grafik_recall_auc.png", dpi=200)
    plt.close(fig)

    g = ig.sort_values("score_mean")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(g.feature, g.score_mean, xerr=g.score_sd, capsize=3, color="#55A868")
    ax.set_xlabel("Skor Information Gain (mutual information)")
    ax.set_title("Peringkat Information Gain (rerata 30 lipatan data latih)")
    fig.tight_layout()
    fig.savefig(out / "grafik_ig.png", dpi=200)
    plt.close(fig)


def make_summary(extra_dir=None, out_dir=None) -> Path:
    r = results_dir()
    extra = Path(extra_dir) if extra_dir else r
    out = Path(out_dir) if out_dir else r
    s = pd.read_csv(r / "summary.csv", index_col="scenario")
    st = pd.read_csv(r / "stats.csv")
    ig = pd.read_csv(r / "ig_ranking.csv")
    cf = pd.read_csv(r / "confusion.csv", index_col="scenario")
    best = json.loads((r / "best_model.json").read_text(encoding="utf-8"))
    bb = pd.read_csv(extra / "blackbox.csv") if (extra / "blackbox.csv").exists() else None
    cs = pd.read_csv(extra / "consistency.csv") if (extra / "consistency.csv").exists() else None
    _figures(s, ig, out)

    b = best["scenario"]
    acc, auc = s.loc[b, "accuracy_mean"], s.loc[b, "auc_mean"]
    gains = {(a, c): (s.loc[c, "recall_mean"] - s.loc[a, "recall_mean"]) * 100
             for a, c in [("S1", "S3"), ("S2", "S4")]}
    feat_cut = {(a, c): (s.loc[a, "n_features_mean"] - s.loc[c, "n_features_mean"],
                         (s.loc[a, "accuracy_mean"] - s.loc[c, "accuracy_mean"]) * 100)
                for a, c in [("S1", "S3"), ("S2", "S4")]}
    sel_ok = any(v >= 5 for v in gains.values()) or any(
        n >= 3 and d <= 1 for n, d in feat_cut.values())
    ok = lambda c: "tercapai" if c else "belum tercapai"  # noqa: E731
    bb_txt = (f"{(bb.hasil == 'lulus').sum()}/{len(bb)} kasus lulus" if bb is not None
              else "belum dijalankan")
    cs_txt = (f"{int(cs.match.sum())}/{len(cs)} data identik" if cs is not None
              else "belum dijalankan")

    L = ["# Ringkasan hasil eksperimen untuk artikel", "",
         "Data: Pima Indians Diabetes (Kaggle, 768 data). Protokol: stratified 10-fold × 3 "
         "(30 lipatan), grid search 5-fold di dalam data latih (skor F1), imputasi median dan "
         "seleksi fitur di dalam pipeline. Baseline mayoritas: akurasi 65,1%.", "",
         "## Tabel hasil (rerata ± SD, %)", "",
         "| Skenario | Rerata fitur | Accuracy | Precision | Recall | F1 | AUC |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for sc in s.index:
        L.append(f"| {NAMES.get(sc, sc)} | {s.loc[sc, 'n_features_mean']:.2f}".replace(".", ",")
                 + "".join(f" | {_ms(s, sc, m)}" for m in
                           ["accuracy", "precision", "recall", "f1", "auc"]) + " |")
    L += ["", "## Peringkat Information Gain", "",
          "| Peringkat | Fitur | Skor rerata | SD | Peringkat rerata |", "|---:|---|---:|---:|---:|"]
    for i, row in enumerate(ig.itertuples(), 1):
        L.append(f"| {i} | {row.feature} | {row.score_mean:.4f} | {row.score_sd:.4f} | "
                 f"{row.rank_mean:.2f} |".replace(".", ","))
    L += ["", "## Uji statistik berpasangan (α = 0,05)", "",
          "| Pasangan | Metrik | Selisih rerata (poin %) | Uji | Nilai p | Signifikan | p Holm | Signifikan (Holm) |",
          "|---|---|---:|---|---:|---|---:|---|"]
    for row in st.itertuples():
        L.append(f"| {row.a} vs {row.b} | {row.metric} | {row.mean_diff * 100:+.2f} | {row.test} | "
                 f"{row.p_value:.4f} | {'ya' if row.significant else 'tidak'} | {row.p_holm:.4f} | "
                 f"{'ya' if row.significant_holm else 'tidak'} |".replace(".", ","))
    L += ["", "Catatan: skor antarlipatan tidak sepenuhnya independen (data latih tumpang tindih), "
          "sehingga nilai p cenderung terlalu kecil; nilai p dibaca bersama selisih reratanya. "
          "Kolom p Holm adalah koreksi Holm-Bonferroni untuk 8 uji.", "", "## Matriks konfusi gabungan", "",
          "| Skenario | TP | TN | FP | FN |", "|---|---:|---:|---:|---:|"]
    for sc in cf.index:
        L.append(f"| {sc} | {cf.loc[sc, 'tp']} | {cf.loc[sc, 'tn']} | {cf.loc[sc, 'fp']} | "
                 f"{cf.loc[sc, 'fn']} |")
    L += ["", "## Model untuk aplikasi web", "",
          f"{NAMES.get(b, b)}; fitur: {', '.join(best['features'])}; parameter: "
          f"{best['best_params']}; dilatih ulang pada seluruh {best['n_train']} data.", ""]
    if best.get("ig_scores_final"):
        sc = sorted(best["ig_scores_final"].items(), key=lambda kv: -kv[1])
        L += ["Skor IG pada model akhir (seluruh data, satu kali hitung): "
              + "; ".join(f"{f} {v:.4f}".replace(".", ",") for f, v in sc) + ". "
              "Estimator mutual information berbasis tetangga terdekat peka terhadap data, "
              "sehingga fitur terpilih model akhir dapat berbeda dari peringkat rerata 30 "
              "lipatan; perbedaan ini perlu dijelaskan di artikel.", ""]
    L += ["Catatan penafsiran:", "",
          f"- Skenario terbaik ({b}) dipilih dari estimasi CV yang sama dengan yang dilaporkan, "
          "sehingga angkanya sedikit optimistis; selisih tipis terhadap ambang (accuracy 74%, "
          "AUC 0,80) sebaiknya ditulis sebagai capaian batas.",
          "- Bandingkan skenario pemenang dengan pesaing terdekat pada tabel uji: selisih yang "
          "tidak signifikan berarti keduanya setara secara statistik.",
          "- Uji konsistensi memakai 50 baris dari data latih model akhir; uji ini memeriksa "
          "kesamaan keluaran aplikasi dan model offline, bukan kemampuan generalisasi.", "",
          "## Indikator keberhasilan proposal", "", "| Indikator | Angka | Status |", "|---|---|---|",
          f"| {INDICATORS[0]} | accuracy {_pct(acc)}%, AUC {auc:.4f} ({b}) | "
          f"{ok(acc >= 0.74 and auc >= 0.80)} |".replace("AUC 0.", "AUC 0,"),
          f"| {INDICATORS[1]} | recall S1→S3 {gains[('S1', 'S3')]:+.2f} poin, S2→S4 "
          f"{gains[('S2', 'S4')]:+.2f} poin | {ok(sel_ok)} |".replace(".", ","),
          f"| {INDICATORS[2]} | {len(st)} uji dengan nilai p, α = 0,05, selisih rerata | "
          f"{ok(len(st) > 0 and st.p_value.notna().all())} |",
          f"| {INDICATORS[3]} | {bb_txt} | {ok(bb is not None and (bb.hasil == 'lulus').all())} |",
          f"| {INDICATORS[4]} | {cs_txt} | "
          f"{ok(cs is not None and len(cs) >= 50 and cs.match.all())} |",
          "", "## Bagian proposal yang angkanya perlu diganti", "",
          "- Abstrak (kalimat hasil uji awal)", "- Tabel 3.3 dan Lampiran 2 (hasil uji awal)",
          "- PPT slide 13 (hasil awal)", "- Naskah presentasi, penutup slide 17", "",
          "Grafik: grafik_recall_auc.png, grafik_ig.png"]
    md = out / "ringkasan_untuk_artikel.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    return md


if __name__ == "__main__":
    print(make_summary())
