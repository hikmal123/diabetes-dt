"""Jalankan eksperimen utama (4 skenario, CV bersarang 10x3) dan simpan model terbaik."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dtd.data import load_data  # noqa: E402
from dtd.experiment import fold_ig_scores, run_all  # noqa: E402
from dtd.final_model import fit_final, save_model, select_best  # noqa: E402
from dtd.paths import results_dir  # noqa: E402
from dtd.stats import compare_all, pooled_confusion, summarize  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    X, y = load_data()
    out = results_dir()

    folds = run_all(X, y, n_jobs=args.n_jobs)
    folds.to_csv(out / "fold_scores.csv", index=False)
    summary = summarize(folds)
    summary.to_csv(out / "summary.csv")
    compare_all(folds).to_csv(out / "stats.csv", index=False)
    pooled_confusion(folds).to_csv(out / "confusion.csv")

    ig = fold_ig_scores(X, y)
    ig.to_csv(out / "ig_folds.csv", index=False)
    rank = (ig.groupby("feature").agg(score_mean=("score", "mean"), score_sd=("score", "std"),
                                      rank_mean=("rank", "mean"))
              .sort_values("score_mean", ascending=False))
    rank.to_csv(out / "ig_ranking.csv")

    best = select_best(summary)
    model, meta = fit_final(X, y, best)
    save_model(model, meta)
    (out / "best_model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.round(4).to_string())
    print("Model terbaik:", best, meta["features"], meta["best_params"])
    print(f"Selesai dalam {time.time() - t0:.0f} detik")


if __name__ == "__main__":
    main()
