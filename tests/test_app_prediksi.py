import json

import pytest
from streamlit.testing.v1 import AppTest

from dtd.data import load_data
from dtd.final_model import fit_final, save_model
from dtd.paths import ROOT, models_dir
from dtd.predict import DISCLAIMER

APP = str(ROOT / "app" / "Prediksi.py")


def _meta():
    return json.loads((models_dir() / "model_meta.json").read_text())


def _run(values=None):
    at = AppTest.from_file(APP, default_timeout=60).run()
    for k, v in (values or {}).items():
        at.number_input(key=k).set_value(v)
    at.button[0].click().run()
    return at


def _texts(at):
    return " ".join(e.value for e in [*at.error, *at.success, *at.warning, *at.caption])


def _mid(meta):
    return {f: (meta["ranges"][f]["min"] + meta["ranges"][f]["max"]) / 2 for f in meta["features"]}


def test_valid_input_shows_result():
    at = _run(_mid(_meta()))
    assert not at.exception and not at.error
    assert (at.success or at.warning)
    assert "last_result" in at.session_state


def test_empty_field_shows_error_no_result():
    meta = _meta()
    v = _mid(meta)
    v.pop(meta["features"][0])
    at = _run(v)
    assert at.error and "wajib diisi" in at.error[0].value
    assert not at.success and not at.warning


def test_below_min_shows_error():
    meta = _meta(); f = meta["features"][0]; v = _mid(meta)
    v[f] = meta["ranges"][f]["min"] - 1
    at = _run(v)
    assert at.error and not (at.success or at.warning)


def test_above_max_shows_error():
    meta = _meta(); f = meta["features"][0]; v = _mid(meta)
    v[f] = meta["ranges"][f]["max"] + 1
    at = _run(v)
    assert at.error and not (at.success or at.warning)


def test_boundary_min_and_max_accepted():
    meta = _meta()
    for key in ("min", "max"):
        at = _run({f: meta["ranges"][f][key] for f in meta["features"]})
        assert not at.error and (at.success or at.warning)


def test_disclaimer_always_visible():
    meta = _meta()
    at0 = AppTest.from_file(APP, default_timeout=60).run()
    assert DISCLAIMER in _texts(at0)
    assert DISCLAIMER in _texts(_run(_mid(meta)))
    assert DISCLAIMER in _texts(_run({}))


@pytest.mark.parametrize("scenario,n", [("S1", 8), ("S3", None)])
def test_form_fields_follow_meta(scenario, n, tmp_path, monkeypatch):
    monkeypatch.setenv("DT_MODEL_DIR", str(tmp_path))
    model, meta = fit_final(*load_data(), scenario)
    save_model(model, meta)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert len(at.number_input) == (n or len(meta["features"]))


def test_missing_model_shows_instruction(tmp_path, monkeypatch):
    monkeypatch.setenv("DT_MODEL_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.error and "run_experiment.py" in at.error[0].value
