from streamlit.testing.v1 import AppTest

from dtd.paths import ROOT

PAGE = str(ROOT / "app" / "pages" / "1_Hasil_Eksperimen.py")


def test_missing_results_shows_info_not_exception(tmp_path, monkeypatch):
    monkeypatch.setenv("DT_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    assert at.info and "run_experiment.py" in at.info[0].value


def test_results_page_renders_tables():
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    assert len(at.dataframe) + len(at.table) >= 4


def test_statistical_caveat_visible():
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    text = " ".join(m.value for m in [*at.markdown, *at.caption])
    assert "tidak sepenuhnya independen" in text
    assert "setara C4.5" in text
    assert "65,1%" in text
