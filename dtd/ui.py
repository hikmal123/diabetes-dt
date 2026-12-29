"""Tampilan bersama untuk halaman Streamlit: gaya lembar hasil laboratorium."""
import html

import streamlit as st

INK, PAPER, LINE = "#12263A", "#F7F9F9", "#CBD7D5"
RISK, SAFE = "#B4372A", "#1F6F5C"

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;800&display=swap');
:root {{ --ink:{INK}; --paper:{PAPER}; --line:{LINE}; --risk:{RISK}; --safe:{SAFE}; }}
html, body, .stApp, .stApp * {{ font-family:'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background:var(--paper); color:var(--ink); font-variant-numeric:tabular-nums; }}
.block-container {{ padding-top:3rem; max-width:760px; }}
.stApp h1 {{ font-weight:800; letter-spacing:-0.025em; font-size:2.1rem; line-height:1.15; padding:0 0 .4rem; }}
.stApp h3 {{ font-weight:600; font-size:1.1rem; border-top:1px solid var(--line);
  padding-top:1.1rem; margin-top:1.6rem; letter-spacing:-0.01em; }}
.stApp [data-testid="stCaptionContainer"] {{ color:#46606F; font-size:.86rem; opacity:1; }}
.stApp [data-testid="stCaptionContainer"] * {{ color:#46606F; opacity:1; }}
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-icons"] {{ font-family:'Material Symbols Rounded' !important; }}
.stApp [data-testid="stNumberInput"] input {{ font-size:1.05rem; font-weight:500; }}
.stApp [data-testid="stNumberInput"] > div > div {{ border:1px solid #8FA5A3; border-radius:4px; background:#fff; }}
.stApp [data-testid="stNumberInput"] > div > div:focus-within {{ border-color:var(--ink); box-shadow:0 0 0 2px var(--ink); }}
.stApp .stButton > button {{ border-radius:4px; font-weight:600; padding:.6rem 1.6rem; min-height:2.9rem; }}
.stApp .stButton > button[kind="primary"] {{ background:var(--ink); border-color:var(--ink); color:#fff; }}
.stApp .stButton > button[kind="primary"]:hover {{ background:#1D3B57; border-color:#1D3B57; }}
.stApp .stButton > button:focus-visible {{ outline:3px solid var(--safe); outline-offset:2px; }}
.stApp [data-testid="stAlert"] {{ border-radius:4px; border:1px solid var(--line); border-left-width:5px; background:#fff; }}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ border-left-color:var(--risk); background:#FBEDEA; }}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{ border-left-color:var(--safe); background:#E7F3EF; }}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{ border-left-color:var(--risk); background:#FBEDEA; }}
.stApp [data-testid="stAlert"] svg {{ display:none; }}
.stApp [data-testid="stAlert"] * {{ background:transparent !important; }}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ background:#FBEDEA !important; }}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{ background:#E7F3EF !important; }}
.stApp [data-testid="stAlert"] p {{ color:var(--ink); font-weight:500; }}
.stApp [data-testid="stMetric"] {{ border-left:3px solid var(--ink); padding-left:.9rem; }}
.stApp [data-testid="stMetricValue"] {{ font-weight:800; letter-spacing:-0.02em; }}
.stApp [data-testid="stSidebar"] {{ background:#E9EFEE; }}
.readout {{ margin:1.2rem 0 .4rem; padding:1.3rem 1.4rem 1rem; background:#fff;
  border:1px solid var(--line); border-radius:4px; }}
.readout-top {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:.4rem 1.2rem; }}
.readout-num {{ font-size:3.6rem; font-weight:800; letter-spacing:-0.04em; line-height:1; }}
.readout-num small {{ font-size:1.5rem; font-weight:600; margin-left:2px; }}
.readout-label {{ font-size:1.25rem; font-weight:600; }}
.readout-note {{ font-size:.86rem; color:#46606F; margin-top:.15rem; }}
.scale {{ position:relative; height:12px; margin:1.2rem 0 .3rem; background:#E4ECEB; border-radius:2px; }}
.scale-fill {{ position:absolute; inset:0 auto 0 0; border-radius:2px 0 0 2px; }}
.scale-tick {{ position:absolute; top:-6px; bottom:-6px; width:2px; margin-left:-1px; background:var(--ink); }}
.scale-marker {{ position:absolute; top:-9px; width:6px; height:30px; margin-left:-3px;
  background:var(--ink); border:2px solid #fff; border-radius:3px; box-sizing:content-box; }}
.scale-axis {{ display:flex; justify-content:space-between; font-size:.78rem; color:#46606F; }}
.risk-high .readout-num, .risk-high .readout-label {{ color:var(--risk); }}
.risk-high .scale-fill {{ background:var(--risk); }}
.risk-low .readout-num, .risk-low .readout-label {{ color:var(--safe); }}
.risk-low .scale-fill {{ background:var(--safe); }}
@media (max-width:640px) {{ .stApp h1 {{ font-size:1.7rem; }} .readout-num {{ font-size:3rem; }} }}
"""


def apply_theme() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def risk_scale(prob: float, label_text: str) -> str:
    """Panel hasil: angka probabilitas dan skala 0–100% dengan batas keputusan 50%."""
    p = min(max(float(prob), 0.0), 1.0)
    pct = round(p * 100)
    cls = "risk-high" if label_text == "Berisiko" else "risk-low"
    label = html.escape(label_text)
    return (
        f'<div class="readout {cls}" role="img" '
        f'aria-label="Probabilitas diabetes {pct} persen, {label}">'
        f'<div class="readout-top"><span class="readout-num">{pct}<small>%</small></span>'
        f'<span class="readout-label">{label}</span></div>'
        '<div class="readout-note">Probabilitas diabetes menurut model</div>'
        f'<div class="scale"><div class="scale-fill" style="width:{pct}%"></div>'
        '<div class="scale-tick" style="left:50%"></div>'
        f'<div class="scale-marker" style="left:{pct}%"></div></div>'
        '<div class="scale-axis"><span>0%</span><span>batas keputusan 50%</span>'
        '<span>100%</span></div></div>'
    )
