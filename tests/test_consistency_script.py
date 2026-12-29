import pandas as pd

from dtd.data import load_data
from dtd.final_model import load_model
from scripts.check_consistency import check_consistency, sample_rows
from scripts.make_proposal_summary import INDICATORS, make_summary


def test_check_consistency_returns_n_rows_all_match():
    df = check_consistency(n=50)
    assert len(df) == 50
    assert df["match"].all()


def test_check_consistency_rows_have_valid_selected_features():
    X, y = load_data()
    _, meta = load_model()
    rows = sample_rows(X, y, meta, 50)
    assert len(rows) == 50
    assert X.loc[rows, meta["features"]].notna().all().all()
    assert set(y.loc[rows]) == {0, 1}


def test_summary_lists_all_success_indicators(tmp_path):
    pd.DataFrame({"kasus": ["a"], "hasil": ["lulus"]}).to_csv(tmp_path / "blackbox.csv", index=False)
    pd.DataFrame({"match": [True] * 50}).to_csv(tmp_path / "consistency.csv", index=False)
    md = make_summary(extra_dir=tmp_path, out_dir=tmp_path)
    text = md.read_text(encoding="utf-8")
    for name in INDICATORS:
        assert name in text


def test_summary_writes_figures(tmp_path):
    make_summary(extra_dir=tmp_path, out_dir=tmp_path)
    for f in ("grafik_recall_auc.png", "grafik_ig.png"):
        assert (tmp_path / f).stat().st_size > 1000


def test_summary_contains_article_caveats(tmp_path):
    text = make_summary(extra_dir=tmp_path, out_dir=tmp_path).read_text(encoding="utf-8")
    assert "Holm" in text
    assert "Skor IG pada model akhir" in text
    assert "data latih model akhir" in text
