from dtd.ui import risk_scale


def test_risk_scale_positions_marker_at_probability():
    h = risk_scale(0.73, "Berisiko")
    assert "left:73%" in h and "73" in h and "Berisiko" in h
    assert "left:50%" in h  # batas keputusan


def test_risk_scale_clamps_out_of_range():
    assert "left:100%" in risk_scale(1.7, "Berisiko")
    assert "left:0%" in risk_scale(-0.2, "Tidak berisiko")


def test_risk_scale_class_follows_label_and_is_accessible():
    hi, lo = risk_scale(0.8, "Berisiko"), risk_scale(0.1, "Tidak berisiko")
    assert "risk-high" in hi and "risk-low" in lo
    assert 'role="img"' in hi and "aria-label" in hi


def test_risk_scale_escapes_label():
    assert "<script>" not in risk_scale(0.5, "<script>x</script>")
