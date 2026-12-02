"""
app.py
======
PitchSense AI - Professional dark-theme Streamlit dashboard for the Football Tactical Expert System.

Run with:   python -m streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import io
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from plotly.subplots import make_subplots

from expert_system import (
    CSV_COLUMNS, DEFAULT_FACTS, DX_CENTRAL, DX_DISJOINT, DX_EXHAUSTION, DX_INJURY, DX_PASSIVE,
    DX_PREFIX, DX_PRESS_RESIST, DX_PRESSING, DX_THREAT, FACT_COLUMNS, FACT_SPECS, POSITIONS, RULES,
    InferenceEngine, THRESHOLD_TABLE, analyze_timeline, cast_fact, row_to_facts, sample_csv_bytes, sample_dataframe,
    MIN_DEF_LINE_M, PLAYER_FIELDS, TEAM_FIELDS, build_squad_frame, check_consistency, squad_snapshot,
    substitution_capacity, validate_dataframe,
)
from report import alerts_dataframe, build_pdf_report

# ---- logo assets (see ./assets) ------------------------------------------------
ASSETS = Path(__file__).parent / "assets"


@lru_cache(maxsize=None)
def logo_uri(name: str = "logo.png", size: int = 160) -> str:
    """Logo as an inline base64 data-URI for HTML (empty string if the file is missing)."""
    try:
        img = Image.open(ASSETS / name).convert("RGBA")
        img.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except OSError:
        return ""


def logo_img(size: int) -> str:
    uri = logo_uri("logo_tile.png", size * 2)     # dark rounded tile: readable on light AND dark backgrounds
    return f'<img src="{uri}" alt="PitchSense AI logo">' if uri else '<span class="emoji">⚽</span>'


try:
    PAGE_ICON = Image.open(ASSETS / "favicon.png")
except OSError:
    PAGE_ICON = "⚽"

st.set_page_config(page_title="PitchSense AI · Football Tactical Expert System", page_icon=PAGE_ICON, layout="wide")

# ===========================================================================
# 1. THEME (custom CSS)
# ===========================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Theme-agnostic palette: every colour is derived from `currentColor` (Streamlit's own text colour), so the
   cards, borders and muted text automatically adapt when the user switches Light / Dark / System. */
:root{
  --emerald:#10B981;
  --accent:color-mix(in srgb,#10B981 76%,currentColor);
  --ok:color-mix(in srgb,#10B981 80%,currentColor);
  --warn:color-mix(in srgb,#F59E0B 80%,currentColor);
  --bad:color-mix(in srgb,#EF4444 80%,currentColor);
  --card:color-mix(in srgb,currentColor 6%,transparent);
  --card-hi:color-mix(in srgb,currentColor 11%,transparent);
  --border:color-mix(in srgb,currentColor 18%,transparent);
  --muted:color-mix(in srgb,currentColor 62%,transparent);
  --soft:color-mix(in srgb,currentColor 86%,transparent);
}

/* Inter ONLY on text elements, so Streamlit's Material Symbols icons are not broken */
.stApp, .stMarkdown, p, h1, h2, h3, h4, label, input, textarea, select, .kpi, .hero, .chip, .alert, .brand, .rule, .tbl, .trace {
    font-family:'Inter',system-ui,-apple-system,sans-serif;
}

.stApp{background-image:radial-gradient(1100px 520px at 8% -8%, rgba(16,185,129,.14), transparent 60%),
       radial-gradient(900px 420px at 100% 0%, rgba(0,200,83,.06), transparent 60%);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.2rem;max-width:1600px;}
[data-testid="stSidebar"]{border-right:1px solid var(--border);}
h1,h2,h3,h4{letter-spacing:-.01em;}

.brand{display:flex;align-items:center;gap:12px;font-weight:800;font-size:1.3rem;margin-bottom:.6rem;letter-spacing:.02em;}
.brand img{width:40px;height:40px;object-fit:contain;border-radius:10px;box-shadow:0 0 14px rgba(16,185,129,.30);}
.brand .emoji{font-size:1.5rem;}
.brand span.ai{color:var(--accent);}

.hero{background:linear-gradient(135deg,rgba(16,185,129,.16) 0%,var(--card) 58%);border:1px solid var(--border);
      border-radius:18px;padding:20px 26px;display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;
      box-shadow:0 10px 30px rgba(0,0,0,.10);}
.hero-left{display:flex;align-items:center;gap:18px;}
.hero-left img{width:78px;height:78px;object-fit:contain;border-radius:18px;box-shadow:0 0 18px rgba(16,185,129,.32);}
.hero .eyebrow{font-size:.72rem;letter-spacing:.18em;color:var(--accent);font-weight:700;text-transform:uppercase;}
.hero .title{font-size:1.85rem;font-weight:800;line-height:1.2;margin:3px 0;}
.hero .sub{color:var(--muted);font-size:.9rem;}
.pill{border:1px solid color-mix(in srgb,var(--emerald) 55%,transparent);background:color-mix(in srgb,var(--emerald) 13%,transparent);
      color:var(--accent);border-radius:999px;padding:6px 14px;font-size:.78rem;font-weight:700;white-space:nowrap;}

.chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px 0;}
.chip{background:var(--card);border:1px solid var(--border);border-radius:999px;padding:5px 12px;font-size:.78rem;}
.chip .lbl{color:var(--muted);}
.chip b{font-weight:600;}
.chip.bad b{color:var(--bad);} .chip.warn b{color:var(--warn);} .chip.ok b{color:var(--ok);}

.kpi{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:14px 14px;border-top:3px solid var(--emerald);
     box-shadow:0 4px 14px rgba(0,0,0,.08);height:100%;overflow:hidden;}
.kpi.warn{border-top-color:#F59E0B;} .kpi.bad{border-top-color:#EF4444;}
.kpi .label{font-size:.66rem;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);font-weight:600;white-space:nowrap;}
.kpi .value{font-size:1.45rem;font-weight:800;line-height:1.3;white-space:nowrap;margin:2px 0;}
.kpi.bad .value{color:var(--bad);} .kpi.warn .value{color:var(--warn);} .kpi.ok .value{color:var(--ok);}
.kpi .sub{font-size:.72rem;color:var(--muted);white-space:nowrap;}

.section{font-size:.8rem;text-transform:uppercase;letter-spacing:.14em;color:var(--accent);font-weight:700;margin:18px 0 8px 2px;}
[data-testid="stPlotlyChart"]{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:6px;}
.feed{max-height:560px;overflow-y:auto;padding-right:4px;}
.alert{background:var(--card);border:1px solid var(--border);border-left:5px solid var(--c);border-radius:12px;
       padding:12px 14px;margin-bottom:10px;box-shadow:0 4px 14px rgba(0,0,0,.08);}
.alert.dim{opacity:.62;border-left-style:dashed;box-shadow:none;}
.alert-top{display:flex;gap:8px;align-items:center;margin-bottom:4px;}
.badge{font-size:.64rem;font-weight:800;letter-spacing:.08em;padding:2px 8px;border-radius:6px;
       background:color-mix(in srgb,var(--c) 16%,transparent);color:color-mix(in srgb,var(--c) 78%,currentColor);}
.rid{font-size:.72rem;color:var(--muted);font-weight:600;}
.tag{font-size:.66rem;color:var(--accent);background:color-mix(in srgb,var(--emerald) 14%,transparent);border-radius:6px;padding:2px 7px;}
.tag.sup{color:var(--warn);background:color-mix(in srgb,#F59E0B 16%,transparent);}
.alert-title{font-weight:700;font-size:.98rem;}
.alert-rec{color:var(--soft);font-size:.86rem;margin-top:4px;}
.empty{background:var(--card);border:1px dashed color-mix(in srgb,var(--emerald) 55%,transparent);border-radius:12px;padding:22px;
       color:var(--accent);text-align:center;font-weight:600;}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.76rem;color:var(--muted);margin:6px 2px 0;}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px;}

.upload-card{text-align:center;padding:22px 20px 6px 20px;}
.upload-title{font-size:1.3rem;font-weight:800;}
.upload-sub{color:var(--muted);font-size:.92rem;margin-top:4px;}
[data-testid="stFileUploaderDropzone"]{border:2px dashed color-mix(in srgb,var(--emerald) 55%,transparent);
      background:color-mix(in srgb,var(--emerald) 6%,transparent);border-radius:16px;padding:1.8rem;}
[data-testid="stFileUploaderDropzone"] button{background:linear-gradient(135deg,#00C853,#10B981);color:#03180D;
      border:0;font-weight:700;border-radius:10px;}

/* wrapped HTML tables (long text is never cut off) */
.tbl-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:var(--card);}
.tbl{width:100%;border-collapse:collapse;font-size:.84rem;}
.tbl th{background:var(--card-hi);color:var(--muted);text-align:left;padding:9px 12px;font-weight:700;font-size:.72rem;
        letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;}
.tbl td{padding:9px 12px;border-top:1px solid var(--border);vertical-align:top;}
.tbl td:first-child{white-space:nowrap;font-weight:600;}

.tbl td.num,.tbl th.num{text-align:right;font-variant-numeric:tabular-nums;}
.tbl-scroll{max-height:460px;overflow:auto;}
.fat{display:flex;align-items:center;gap:8px;min-width:120px;}
.fat .bar{flex:1;height:7px;border-radius:4px;background:var(--card-hi);overflow:hidden;}
.fat .bar i{display:block;height:100%;border-radius:4px;}
.fat b{font-variant-numeric:tabular-nums;min-width:30px;text-align:right;font-weight:600;}

/* knowledge-base rule cards */
.rules-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:12px;}
.rule{background:var(--card);border:1px solid var(--border);border-left:5px solid var(--c);border-radius:12px;padding:12px 14px;}
.rule-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px;}
.rule-id{font-weight:800;font-size:1.02rem;color:color-mix(in srgb,var(--c) 78%,currentColor);}
.rule-name{font-weight:700;flex:1;min-width:140px;}
.meta-row{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;}
.meta{font-size:.68rem;color:var(--muted);border:1px solid var(--border);border-radius:6px;padding:1px 7px;}
.meta.sup{color:var(--warn);border-color:color-mix(in srgb,#F59E0B 45%,transparent);}
.cond{display:flex;gap:10px;align-items:baseline;padding:3px 0;font-size:.86rem;line-height:1.45;}
.cond span:last-child{flex:1;min-width:0;overflow-wrap:anywhere;}
.kw{flex:0 0 46px;text-align:center;font-size:.66rem;font-weight:800;letter-spacing:.06em;border-radius:5px;padding:2px 6px;
    background:color-mix(in srgb,#3B82F6 18%,transparent);color:color-mix(in srgb,#3B82F6 75%,currentColor);}
.kw.then{background:color-mix(in srgb,var(--emerald) 18%,transparent);color:var(--accent);}
.rule code{background:var(--card-hi);border-radius:4px;padding:0 4px;font-size:.8rem;}
.rule details{margin-top:8px;}
.rule summary{cursor:pointer;color:var(--accent);font-size:.8rem;font-weight:600;}
.why{font-size:.84rem;color:var(--soft);margin-top:4px;line-height:1.5;}

/* colour-coded inference trace */
.trace{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px 14px;
       font-family:Consolas,'SFMono-Regular','Courier New',monospace;font-size:.82rem;}
.tr{display:flex;gap:12px;align-items:baseline;padding:3px 0;}
.tr.cycle{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);}
.tr.cycle:first-child{margin-top:0;border-top:0;padding-top:3px;}
.trtag{flex:0 0 92px;text-align:center;font-size:.66rem;font-weight:800;letter-spacing:.05em;border-radius:6px;padding:2px 6px;}
.trtag.abstract{background:color-mix(in srgb,#3B82F6 18%,transparent);color:color-mix(in srgb,#3B82F6 75%,currentColor);}
.trtag.cycle{background:color-mix(in srgb,currentColor 12%,transparent);color:var(--soft);}
.trtag.fire{background:color-mix(in srgb,var(--emerald) 20%,transparent);color:var(--accent);}
.trtag.resolve{background:color-mix(in srgb,#F59E0B 20%,transparent);color:var(--warn);}
.trtxt{flex:1;min-width:0;overflow-wrap:anywhere;}

.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{font-weight:600;}
.stTabs [aria-selected="true"]{color:var(--accent)!important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--emerald)!important;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--border);border-radius:12px;}
.stDownloadButton button,.stButton button{background:linear-gradient(135deg,#00C853,#10B981);color:#03180D;border:0;
      font-weight:700;border-radius:10px;}
.stDownloadButton button:hover,.stButton button:hover{filter:brightness(1.1);color:#03180D;}
[data-testid="stDataFrame"]{border:1px solid var(--border);border-radius:12px;}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ===========================================================================
# 2. SMALL UI HELPERS
# ===========================================================================
SEV_COLOR = {"Critical": "#EF4444", "High": "#F59E0B", "Medium": "#3B82F6", "Info": "#10B981"}
SEV_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Info": 3}
esc = html.escape


def tone_hi(v: float, warn: float, bad: float) -> str:
    """Tone when a HIGHER value is worse."""
    return "bad" if v > bad else "warn" if v > warn else "ok"


def tone_lo(v: float, warn: float, bad: float) -> str:
    """Tone when a LOWER value is worse."""
    return "bad" if v < bad else "warn" if v < warn else "ok"


def kpi(label: str, value: str, sub: str, tone: str) -> str:
    return (f'<div class="kpi {tone}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{esc(str(value))}</div><div class="sub">{esc(sub)}</div></div>')


def chip(label: str, value: str, tone: str = "") -> str:
    return f'<span class="chip {tone}"><span class="lbl">{esc(label)}:</span> <b>{esc(str(value))}</b></span>'


def html_table(df: pd.DataFrame, *, html_cols: tuple[str, ...] = (), formats: dict[str, str] | None = None,
               max_height: bool = False) -> str:
    """
    Render a DataFrame as an HTML table whose cells WRAP (st.dataframe cuts long text off with "...").

    html_cols  - columns whose cells already contain trusted HTML (badges, bars); all other cells are escaped
    formats    - optional {column: "{:.2f}"} number formats
    max_height - scroll inside the table (for long tables) instead of stretching the page
    """
    formats = formats or {}
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in html_cols}

    def cell(col, v) -> str:
        if col in html_cols:
            return f"<td>{v}</td>"
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            text = "—"
        elif col in formats:
            text = formats[col].format(v)
        elif isinstance(v, float):
            text = f"{v:g}"
        else:
            text = str(v)
        return f'<td class="num">{esc(text)}</td>' if col in numeric else f"<td>{esc(text)}</td>"

    head = "".join(f'<th class="num">{esc(str(c))}</th>' if c in numeric else f"<th>{esc(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(cell(c, v) for c, v in zip(df.columns, row)) + "</tr>"
                   for row in df.itertuples(index=False))
    wrap = "tbl-wrap tbl-scroll" if max_height else "tbl-wrap"
    return f'<div class="{wrap}"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def severity_badge(label: str) -> str:
    """Coloured severity pill for table cells ("OK" is shown in green)."""
    return f'<span class="badge" style="--c:{SEV_COLOR.get(label, "#10B981")}">{esc(label.upper())}</span>'


def fatigue_bar(v: float) -> str:
    colour = "#EF4444" if v > 85 else "#F59E0B" if v > 70 else "#10B981"
    return (f'<div class="fat"><div class="bar"><i style="width:{min(max(v, 0), 100):.0f}%;background:{colour}"></i></div>'
            f'<b>{v:g}%</b></div>')


def rule_card(r) -> str:
    """One production rule as a readable IF / AND / THEN card."""
    conds = "".join(f'<div class="cond"><span class="kw">{"IF" if i == 0 else "AND"}</span><span>{esc(c.describe())}</span></div>'
                    for i, c in enumerate(r.conditions))
    rec = re.sub(r"\{(\w+)\}", r"<code>\1</code>", esc(r.recommendation))
    meta = [f"Priority {r.priority}", f"Scope: {r.scope}", r.source]
    meta_html = "".join(f'<span class="meta">{esc(m)}</span>' for m in meta)
    if r.supersedes:
        meta_html += f'<span class="meta sup">supersedes {esc(", ".join(r.supersedes))}</span>'
    return (f'<div class="rule" style="--c:{SEV_COLOR[r.severity]}">'
            f'<div class="rule-head"><span class="rule-id">{r.rule_id}</span><span class="rule-name">{esc(r.name)}</span>'
            f'<span class="badge">{r.severity.upper()}</span></div><div class="meta-row">{meta_html}</div>{conds}'
            f'<div class="cond"><span class="kw then">THEN</span><span>Diagnosis = <b>{esc(r.diagnosis)}</b></span></div>'
            f'<div class="cond"><span class="kw then">AND</span><span>Recommendation = “{rec}”</span></div>'
            f'<details><summary>Football reasoning</summary><div class="why">{esc(r.rationale)}</div></details></div>')


_TRACE_LINE = re.compile(r"\[(ABSTRACT|CYCLE|FIRE|RESOLVE)(?: (\d+))?\]\s*(.*)")


def trace_html(lines: list[str]) -> str:
    """Colour-coded inference trace (one row per log line)."""
    rows = []
    for line in lines:
        m = _TRACE_LINE.match(line)
        if not m:
            rows.append(f'<div class="tr"><span class="trtxt">{esc(line)}</span></div>')
            continue
        kind, num, rest = m.groups()
        label = f"CYCLE {num}" if kind == "CYCLE" else kind
        rows.append(f'<div class="tr {kind.lower()}"><span class="trtag {kind.lower()}">{label}</span>'
                    f'<span class="trtxt">{esc(rest)}</span></div>')
    return f'<div class="trace">{"".join(rows)}</div>'


def alert_card(f) -> str:
    c = SEV_COLOR[f.rule.severity]
    chained = any(cond.fact.startswith(DX_PREFIX) for cond, _ in f.evidence)
    tag = '<span class="tag">🔗 chained</span>' if chained else ""
    if f.superseded_by:
        tag += f'<span class="tag sup">↳ superseded by {f.superseded_by}</span>'
    cls = "alert dim" if f.superseded_by else "alert"
    return (f'<div class="{cls}" style="--c:{c}"><div class="alert-top">'
            f'<span class="badge">{f.rule.severity.upper()}</span>'
            f'<span class="rid">{f.rule.rule_id}</span>{tag}</div>'
            f'<div class="alert-title">{esc(f.rule.diagnosis)}</div>'
            f'<div class="alert-rec">➡ {esc(f.recommendation)}</div></div>')


# ===========================================================================
# 3. TACTICAL PITCH (Plotly)  -  pitch is 105 x 68 m, our goal on the LEFT
# ===========================================================================
def build_pitch(wm: dict, fired: set[str], squad: pd.DataFrame) -> go.Figure:
    LINE = "rgba(255,255,255,.85)"
    RED, AMBER, SKY, YELLOW, LIME = "#EF4444", "#FBBF24", "#38BDF8", "#FDE047", "#ECFCCB"

    mid_x = min(float(wm["Midfield_Line_Height_m"]), 92.0)
    gap = float(wm["Space_Between_Lines"])
    raw_def = mid_x - gap                                # defensive line = midfield line minus the gap
    def_x = max(MIN_DEF_LINE_M, raw_def)
    clamped = raw_def < MIN_DEF_LINE_M                   # impossible geometry: the line is drawn at the minimum

    shapes: list[dict] = []
    anns: list[dict] = []
    fig = go.Figure()

    # ---- drawing helpers ----------------------------------------------------
    def rect(x0, x1, y0, y1, fill=None, line=None, width=2, dash=None):
        shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, layer="below",
                           fillcolor=fill or "rgba(0,0,0,0)",
                           line=dict(color=line or "rgba(0,0,0,0)", width=width if line else 0, dash=dash)))

    def glow(x0, x1, y0, y1, rgb="239,68,68", k=1.0):
        """Layered translucent rectangles = glowing warning zone."""
        for pad, a in [(4, .05), (3, .07), (2, .10), (1, .14)]:
            rect(x0 - pad, x1 + pad, y0 - pad, y1 + pad, fill=f"rgba({rgb},{round(a * k, 3)})")
        rect(x0, x1, y0, y1, fill=f"rgba({rgb},.26)", line=f"rgba({rgb},.95)", width=2, dash="dot")

    def arrow(x0, y0, x1, y1, color, width=3):
        anns.append(dict(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                         arrowhead=3, arrowsize=1.3, arrowwidth=width, arrowcolor=color, text=""))

    def label(x, y, text, color, anchor="center"):
        anns.append(dict(x=x, y=y, text=text, showarrow=False, xanchor=anchor, font=dict(color=color, size=11),
                         bgcolor="rgba(11,15,25,.82)", bordercolor=color, borderwidth=1, borderpad=3))

    def line_trace(xs, ys, color=LINE, width=2, dash=None):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash),
                                 hoverinfo="skip", showlegend=False))

    # ---- grass stripes + markings -------------------------------------------
    for i in range(10):
        rect(i * 10.5, (i + 1) * 10.5, 0, 68, fill="#166534" if i % 2 == 0 else "#15803D")
    rect(0, 105, 0, 68, line=LINE)                                     # outline
    shapes.append(dict(type="line", x0=52.5, x1=52.5, y0=0, y1=68, line=dict(color=LINE, width=2), layer="below"))
    shapes.append(dict(type="circle", x0=52.5 - 9.15, x1=52.5 + 9.15, y0=34 - 9.15, y1=34 + 9.15,
                       line=dict(color=LINE, width=2), layer="below"))
    for x0, x1 in [(0, 16.5), (88.5, 105)]:                            # penalty areas
        rect(x0, x1, 13.84, 54.16, line=LINE)
    for x0, x1 in [(0, 5.5), (99.5, 105)]:                             # six-yard boxes
        rect(x0, x1, 24.84, 43.16, line=LINE)
    rect(-2, 0, 30.34, 37.66, line=LINE)                               # goals
    rect(105, 107, 30.34, 37.66, line=LINE)
    t = np.linspace(-0.9273, 0.9273, 40)                               # penalty arcs
    line_trace(11 + 9.15 * np.cos(t), 34 + 9.15 * np.sin(t))
    line_trace(94 - 9.15 * np.cos(t), 34 + 9.15 * np.sin(t))
    fig.add_trace(go.Scatter(x=[11, 94, 52.5], y=[34, 34, 34], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(size=5, color="white")))

    # ---- tactical lines -------------------------------------------------------
    for x, col in [(def_x, SKY), (mid_x, YELLOW)]:
        shapes.append(dict(type="line", x0=x, x1=x, y0=0, y1=68, layer="below",
                           line=dict(color=col, width=2, dash="dash")))
    label(def_x, 72, f"DEF LINE · {def_x:.0f} m" + (" ⚠" if clamped else ""), SKY, anchor="right")
    label(mid_x, 72, f"MID LINE · {mid_x:.0f} m", YELLOW, anchor="left")
    gap_col = RED if gap > 15 else "#E5E7EB"
    anns.append(dict(x=mid_x, y=-3, ax=def_x, ay=-3, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                     arrowhead=2, arrowside="end+start", arrowwidth=2, arrowcolor=gap_col, text=""))
    label((def_x + mid_x) / 2, -6.2, f"gap {gap:.1f} m" + (f" (drawn {mid_x - def_x:.0f} m: check inputs)" if clamped else ""), gap_col)
    anns.append(dict(x=104, y=-6.2, text="Attacking direction ►", showarrow=False, xanchor="right",
                     font=dict(color="#9CA3AF", size=10)))
    anns.append(dict(x=0, y=-6.2, text="◄ OUR GOAL", showarrow=False, xanchor="left",
                     font=dict(color="#9CA3AF", size=10)))

    # ---- warning zones driven by the expert system's conclusions ----------------
    if DX_PASSIVE in fired:
        rect(0, mid_x, 0, 68, fill="rgba(251,146,60,.10)")
        label(mid_x / 2, 62, "PASSIVE DEEP BLOCK", "#FB923C")
    if DX_CENTRAL in fired:
        glow(def_x, mid_x, 18, 50)
        label((def_x + mid_x) / 2, 54, "CENTRAL CORRIDOR OPEN", RED)
        n = min(3, max(1, int(wm["Opponent_Through_Ball_Count"]) // 2))
        for y in [34, 26, 42][:n]:                                      # through-ball lanes
            arrow(mid_x + 16, y + 6, def_x - 3, y, RED)
    if DX_DISJOINT in fired:
        glow(def_x, mid_x, 3, 65, rgb="239,68,68", k=.8)
        label((def_x + mid_x) / 2, 8, "EXPOSED BACKLINE", RED)
        step_x = min(def_x + 7, mid_x)
        shapes.append(dict(type="line", x0=step_x, x1=step_x, y0=0, y1=68, layer="below",
                           line=dict(color=AMBER, width=2, dash="dot")))
        arrow(def_x, 2, step_x, 2, AMBER, width=3)
        label(step_x, 65.5, "+7 m STEP-UP", AMBER)
    if wm["Our_Pressing_Intensity"] == "High":                          # our press (green arrows)
        for y in (16, 34, 52):
            arrow(mid_x + 1, y, mid_x + 11, y, LIME, width=3)
        label(mid_x + 6, 60, "HIGH PRESS", LIME)
    if DX_PRESSING in fired:                                            # unpressed fast build-up
        zx0 = min(mid_x + 6, 78.0)
        zx1 = min(zx0 + 16, 101.0)
        glow(zx0, zx1, 22, 46)
        label((zx0 + zx1) / 2, 50, "UNPRESSED BUILD-UP", RED)
        for y in (26, 34, 42):
            arrow(min(mid_x + 38, 101), y, zx0 - 1, y, RED)
    if DX_THREAT in fired:                                              # worst case: goal threat
        glow(0.5, 24, 8, 60, k=1.4)
        arrow(34, 34, 1.5, 34, RED, width=5)
        label(26, 63.5, f"⚠ IMMINENT GOAL THREAT · xG {wm['Opponent_xG_Created']:.2f}", RED, anchor="left")

    # ---- our players: one marker per real player, coloured by status ----------------------------------------
    strike_x = min(mid_x + 22, 98.0)
    slot_x = {"Center Back": def_x, "Defensive Mid": def_x + 0.6 * (mid_x - def_x), "Playmaker": min(mid_x + 4, 96.0),
              "Winger": min(mid_x + 9, 97.0), "Striker": strike_x}
    slot_y = {"Center Back": (20, 48), "Defensive Mid": (25, 43), "Playmaker": (27, 41), "Striker": (27, 41)}
    wing_y = [10, 58, 20, 48]
    fill_by_status = {"Critical": RED, "High": "#F59E0B", "Medium": "#A78BFA", "OK": SKY}
    xs, ys, fills, names, hovers, where = [], [], [], [], [], {}
    for pos in POSITIONS:
        group = squad[squad["Position"] == pos]
        for k, (_, pl) in enumerate(group.iterrows()):
            if pos == "Winger":
                y = wing_y[k % len(wing_y)]
            else:
                lo, hi = slot_y[pos]
                y = (lo + hi) / 2 if len(group) == 1 else lo + (hi - lo) * k / (len(group) - 1)
            xs.append(slot_x[pos]); ys.append(y)
            fills.append(fill_by_status.get(pl["Status"], SKY))
            names.append(esc(str(pl["Player"]).split()[-1]))
            alerts = _bullets(str(pl["Player alerts"]))
            hovers.append(f"<b>{esc(str(pl['Player']))}</b> · {pos}<br>Fatigue {pl['Fatigue %']}% · Pass acc. {pl['Pass acc. %']}% · "
                          f"{pl['Distance km']:.1f} km<br>Status: {pl['Status']}" + ("" if alerts == "—" else f"<br>{alerts}"))
            where[pl["Player"]] = (slot_x[pos], y)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=names, textposition="bottom center",
                             textfont=dict(color="white", size=10), hovertext=hovers, hoverinfo="text", showlegend=False,
                             marker=dict(size=17, color=fills, line=dict(color="white", width=2))))

    if DX_PRESS_RESIST in fired:                                        # suggested passing triangle
        line_trace([def_x, def_x, def_x + 9, def_x], [25, 43, 34, 25], color=AMBER, width=2, dash="dash")
        label(def_x + 10, 34, "PASSING TRIANGLE", AMBER, anchor="left")

    # ---- the analysed player: ring colour = condition -------------------------------------------------------------
    if wm["Player_Name"] in where:
        px, py = where[wm["Player_Name"]]
        critical = bool({DX_EXHAUSTION, DX_INJURY} & fired)
        ring = RED if critical else "#FB923C" if wm["Player_Sprint_Fatigue"] > 70 else YELLOW
        fig.add_trace(go.Scatter(x=[px], y=[py], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=34, symbol="circle-open", line=dict(color=ring, width=4))))
        label(px, py + 7, f"{esc(wm['Player_Name'])} · {wm['Player_Sprint_Fatigue']}%", ring)

    fig.update_layout(
        shapes=shapes, annotations=anns, height=560, margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[-4, 109], fixedrange=True, constrain="domain"),
        yaxis=dict(visible=False, range=[-9, 76], fixedrange=True, scaleanchor="x", scaleratio=1),
        hoverlabel=dict(bgcolor="#111827", font_color="#E5E7EB"),
    )
    return fig


PITCH_LEGEND = (
    '<div class="legend">'
    '<span><i style="background:#38BDF8"></i>Player OK</span>'
    '<span><i style="background:#A78BFA"></i>Medium</span><span><i style="background:#F59E0B"></i>High</span>'
    '<span><i style="background:#EF4444"></i>Critical</span>'
    '<span><i style="background:#FDE047"></i>Ring = analysed player</span>'
    '<span><i style="background:rgba(239,68,68,.6)"></i>Vulnerability zone / opponent threat</span>'
    '<span><i style="background:#FBBF24"></i>Suggested adjustment</span>'
    '<span><i style="background:#ECFCCB"></i>Our press</span></div>'
)


# ===========================================================================
# 4. TIMELINE CHARTS
# ===========================================================================
CHART_TEXT = "#7B8798"                  # mid-grey: readable on white AND on dark backgrounds
CHART_GRID = "rgba(128,128,128,.22)"


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Shared look for the analysis charts.

    Layout rule of thumb (this is what prevented overlapping text):
      * title sits at the very top-left, the legend sits just ABOVE the plot area (below the title),
      * the top margin reserves room for both, and every axis has automargin so tick labels and axis
        titles push the plot inward instead of being drawn on top of each other / cut off.
    """
    fig.update_layout(
        template="none", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=84, b=16), hovermode="x unified",
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)) if title else None,
        legend=dict(orientation="h", x=0.0, xanchor="left", y=1.03, yanchor="bottom", font=dict(size=11)),
        font=dict(family="Inter, sans-serif", color=CHART_TEXT),
        hoverlabel=dict(bgcolor="#111827", font=dict(color="#E5E7EB")))
    fig.update_xaxes(gridcolor=CHART_GRID, zeroline=False, linecolor=CHART_GRID, automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor=CHART_GRID, zeroline=False, automargin=True, title_standoff=10)
    return fig


def _bullets(joined: str) -> str:
    """'A · B · C' -> '• A<br>• B<br>• C' (Plotly hover labels do not wrap long lines on their own)."""
    return joined if joined in ("", "—") else "• " + joined.replace(" · ", "<br>• ")


def _hline(fig, y, yref, color, text):
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref=yref, y0=y, y1=y, line=dict(color=color, width=1, dash="dot"))
    fig.add_annotation(xref="paper", x=0.005, yref=yref, y=y, text=text, showarrow=False, yshift=9,
                       xanchor="left", font=dict(color=color, size=10))


def _vline(fig, x):
    fig.add_shape(type="line", xref="x", x0=x, x1=x, yref="paper", y0=0, y1=1, line=dict(color="#EAB308", width=1.5, dash="dash"))


def fatigue_xg_chart(df: pd.DataFrame, summary: pd.DataFrame, minute: int) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df["Minute"], y=df["Opponent_xG_Created"], name="Opponent xG (per 15')", width=5,
                         marker_color="rgba(239,68,68,.6)"), secondary_y=True)
    fig.add_trace(go.Scatter(x=df["Minute"], y=df["Player_Sprint_Fatigue"], name="Sprint fatigue %", mode="lines+markers",
                             line=dict(color="#10B981", width=3), marker=dict(size=8)), secondary_y=False)
    worst = summary.dropna(subset=["Worst"])
    fig.add_trace(go.Scatter(x=worst["Minute"], y=[108] * len(worst), mode="markers", name="Alerts",
                             marker=dict(symbol="diamond", size=12, color=[SEV_COLOR[s] for s in worst["Worst"]],
                                         line=dict(color="white", width=1)),
                             text=worst["Diagnoses"].map(_bullets), hovertemplate="%{text}<extra>Alerts</extra>"), secondary_y=False)
    _hline(fig, 85, "y", "#F59E0B", "Fatigue 85% (R2)")
    _hline(fig, XG_LINE, "y2", "#F87171", f"xG {XG_LINE} (R8)")
    _vline(fig, minute)
    fig.update_yaxes(title_text="Sprint fatigue (%)", range=[0, 116], secondary_y=False)
    xg_top = max(1.25, math.ceil(float(df["Opponent_xG_Created"].max()) * 1.15 / 0.25) * 0.25)   # tidy 0.25 steps
    fig.update_yaxes(title_text="Opponent xG", range=[0, xg_top], dtick=0.25, tickformat=".2f",
                     showgrid=False, secondary_y=True)
    fig.update_xaxes(title_text="Match minute", tickmode="array", tickvals=df["Minute"].tolist(),
                     range=[df["Minute"].min() - 8, df["Minute"].max() + 8])
    return style_fig(fig, title="Fatigue & opponent xG progression")


def pass_loss_chart(df: pd.DataFrame, minute: int) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df["Minute"], y=df["Ball_Loss_Count"], name="Ball losses (per 15')", width=5,
                         marker_color="rgba(245,158,11,.55)"), secondary_y=True)
    fig.add_trace(go.Scatter(x=df["Minute"], y=df["Pass_Accuracy_Under_Press"], name="Pass accuracy under press %",
                             mode="lines+markers", line=dict(color="#38BDF8", width=3), marker=dict(size=8)), secondary_y=False)
    _hline(fig, 70, "y", "#F87171", "Pass accuracy 70% (R7)")
    _vline(fig, minute)
    fig.update_yaxes(title_text="Pass accuracy (%)", range=[0, 100], secondary_y=False)
    fig.update_yaxes(title_text="Ball losses", range=[0, 16], dtick=4, showgrid=False, secondary_y=True)
    fig.update_xaxes(title_text="Match minute", tickmode="array", tickvals=df["Minute"].tolist(),
                     range=[df["Minute"].min() - 8, df["Minute"].max() + 8])
    return style_fig(fig, title="Press resistance: passing vs turnovers")


XG_LINE = 0.75


def squad_chart(table: pd.DataFrame, label: str) -> go.Figure:
    t = table.sort_values("Fatigue %")                      # highest fatigue ends up at the top
    fig = go.Figure(go.Bar(
        x=t["Fatigue %"], y=t["Player"], orientation="h", text=[f"{v}%" for v in t["Fatigue %"]], textposition="outside",
        marker_color=[SEV_COLOR.get(s, "#10B981") for s in t["Status"]], customdata=t["Player alerts"].map(_bullets),
        hovertemplate="%{y}: %{x}%<br>%{customdata}<extra></extra>"))
    for x, col, txt in [(80, "#F59E0B", "R9 · 80%"), (85, "#EF4444", "R2 · 85%")]:
        fig.add_shape(type="line", x0=x, x1=x, xref="x", yref="paper", y0=0, y1=1, line=dict(color=col, width=1, dash="dot"))
        fig.add_annotation(x=x, xref="x", yref="paper", y=1, text=txt, showarrow=False, yshift=10, font=dict(color=col, size=10))
    fig.update_xaxes(range=[0, 112], title_text="Sprint fatigue (%)")
    style_fig(fig, height=max(300, 62 * len(t) + 130), title=f"Squad fatigue · {label} (bar colour = player-level status)")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def summarize(df: pd.DataFrame, results: list) -> pd.DataFrame:
    rows = []
    for rec, res in zip(df.to_dict("records"), results):
        worst = min((f.rule.severity for f in res.active), key=lambda s: SEV_ORDER[s], default=None)
        rows.append({"Minute": int(rec["Minute"]), "Fatigue %": rec["Player_Sprint_Fatigue"],
                     "Pass acc. %": rec["Pass_Accuracy_Under_Press"], "Distance km": rec["Distance_Covered_km"],
                     "Ball losses": rec["Ball_Loss_Count"], "Opp. xG": rec["Opponent_xG_Created"],
                     "Alerts": len(res.active), "Worst": worst,
                     "Diagnoses": " · ".join(f.rule.diagnosis for f in res.active) or "—"})
    return pd.DataFrame(rows)


# ===========================================================================
# 5. SCENARIOS + SIDEBAR
# ===========================================================================
PLAYER_TABLE_COLUMNS = ["Player_Name", "Player_Position", *PLAYER_FIELDS]
# a player row is: name, position, sprint fatigue %, pass accuracy under press %, distance km, ball losses
DEFAULT_PLAYERS = [("A. Moreno", "Defensive Mid", 60, 78, 8.5, 3), ("L. Haas", "Center Back", 48, 84, 7.0, 2),
                   ("K. Daniels", "Playmaker", 55, 76, 8.0, 4), ("R. Kovac", "Winger", 52, 66, 7.5, 3)]


def players_table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=PLAYER_TABLE_COLUMNS)


def team(build, ppda, space, through, xg, mid, subs) -> dict:
    """Shared team + opponent values of a scenario."""
    return {"Opponent_Build_Up_Time_s": build, "Our_PPDA": ppda, "Space_Between_Lines": space,
            "Opponent_Through_Ball_Count": through, "Opponent_xG_Created": xg, "Midfield_Line_Height_m": mid,
            "Substitutes_Available": subs}


SCENARIOS: dict[str, dict | None] = {
    "Custom (manual input)": None,
    "Balanced match - no alerts": dict(
        team=team(14.0, 9.0, 11.0, 0, 0.05, 50.0, 3),
        players=[("A. Moreno", "Playmaker", 45, 84, 6.2, 2), ("L. Haas", "Center Back", 38, 86, 5.4, 1),
                 ("K. Daniels", "Defensive Mid", 50, 80, 6.8, 3), ("R. Kovac", "Winger", 42, 70, 5.9, 3),
                 ("T. Brandt", "Striker", 40, 62, 5.6, 4)]),
    "Opponent counter-attacks, weak press": dict(
        team=team(6.5, 14.0, 12.0, 1, 0.20, 44.0, 3),
        players=[("K. Daniels", "Defensive Mid", 60, 75, 7.0, 3), ("L. Haas", "Center Back", 52, 82, 6.4, 2),
                 ("A. Moreno", "Playmaker", 58, 78, 7.2, 3), ("R. Kovac", "Winger", 55, 68, 6.8, 4)]),
    "Tired playmaker, press-resistance failure": dict(
        team=team(12.0, 9.0, 10.0, 1, 0.10, 45.0, 2),
        players=[("A. Moreno", "Playmaker", 91, 58, 11.9, 10), ("L. Haas", "Center Back", 55, 84, 8.0, 2),
                 ("K. Daniels", "Defensive Mid", 62, 78, 8.8, 3), ("R. Kovac", "Winger", 58, 66, 8.4, 3)]),
    "Open central corridor + xG spike": dict(
        team=team(11.0, 10.0, 19.0, 5, 0.92, 40.0, 3),
        players=[("L. Haas", "Center Back", 70, 72, 9.5, 5), ("K. Daniels", "Defensive Mid", 64, 76, 8.8, 4),
                 ("A. Moreno", "Playmaker", 60, 78, 8.0, 3)]),
    "Disjointed high press": dict(
        team=team(13.0, 7.0, 17.5, 2, 0.30, 56.0, 3),
        players=[("R. Kovac", "Winger", 55, 66, 8.0, 2), ("T. Brandt", "Striker", 52, 60, 7.6, 4),
                 ("A. Moreno", "Playmaker", 50, 80, 7.5, 2), ("L. Haas", "Center Back", 45, 86, 6.8, 1)]),
    "Two exhausted players, one substitution left": dict(
        team=team(12.0, 9.0, 10.0, 1, 0.15, 46.0, 1),
        players=[("A. Moreno", "Playmaker", 93, 60, 11.0, 10), ("K. Daniels", "Defensive Mid", 90, 66, 10.8, 9),
                 ("L. Haas", "Center Back", 60, 84, 8.0, 2), ("R. Kovac", "Winger", 55, 66, 8.0, 3)]),
    "Exhausted player, no substitutions left": dict(
        team=team(12.0, 9.0, 10.0, 1, 0.15, 46.0, 0),
        players=[("A. Moreno", "Playmaker", 92, 72, 11.8, 9), ("L. Haas", "Center Back", 58, 84, 8.2, 2),
                 ("K. Daniels", "Defensive Mid", 62, 78, 8.8, 3)]),
    "Perfect storm (everything wrong)": dict(
        team=team(6.0, 15.0, 18.0, 5, 1.10, 30.0, 2),
        players=[("A. Moreno", "Defensive Mid", 92, 58, 12.1, 10), ("K. Daniels", "Playmaker", 88, 60, 11.2, 9),
                 ("L. Haas", "Center Back", 78, 70, 9.8, 6), ("R. Kovac", "Winger", 84, 66, 12.0, 7)]),
}

for _k, _v in DEFAULT_FACTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("squad_base", players_table(DEFAULT_PLAYERS))     # table shown in the squad editor
st.session_state.setdefault("squad_ver", 0)                                   # bumped to reset the editor on scenario load


def load_scenario() -> None:
    preset = SCENARIOS[st.session_state["scenario"]]
    if preset:
        for k, v in preset["team"].items():
            st.session_state[k] = cast_fact(k, v)
        st.session_state["squad_base"] = players_table(preset["players"])
        st.session_state["squad_ver"] += 1


def spec_slider(name: str) -> None:
    s = FACT_SPECS[name]
    st.slider(s["label"], s["min"], s["max"], step=s["step"], key=name)


MODES = ["Demo match (sample data)", "Manual simulation", "Upload CSV"]
MODE_PILL = {MODES[0]: "● DEMO MATCH", MODES[1]: "● MANUAL SIMULATION", MODES[2]: "● CSV ANALYSIS"}


def csv_format_table() -> pd.DataFrame:
    """Expected CSV layout, built from the same schema the validator uses."""
    rows = [("Minute", "integer", "15, 30 … 90", "End of the 15-minute window (optional)"),
            ("Player_Name", "text", "any", "Player identifier (several players per file are supported)"),
            ("Player_Position", "text", " / ".join(POSITIONS), "Used to place the player on the pitch")]
    for name, spec in FACT_SPECS.items():
        kind = "decimal" if isinstance(spec["default"], float) else "integer"
        rows.append((name, kind, f'{spec["min"]} – {spec["max"]}', spec["desc"]))
    return pd.DataFrame(rows, columns=["Column", "Type", "Valid range", "Meaning"])


def render_upload_panel() -> pd.DataFrame | None:
    """Main-area uploader: big drop zone while empty, compact once a file is loaded."""
    loaded = st.session_state.get("csv_upload") is not None
    if loaded:
        st.markdown('<style>[data-testid="stFileUploaderDropzone"]{padding:.5rem 1rem !important;}</style>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="upload-card"><div class="upload-title">📂 Upload your match tracking data</div>'
                    '<div class="upload-sub">Drop a CSV file below to analyse a full match, or download the sample '
                    'file to see the expected format.</div></div>', unsafe_allow_html=True)
    _, middle, _ = st.columns([1, 2.4, 1])
    with middle:
        upload = st.file_uploader("Upload match tracking CSV", type="csv", key="csv_upload", label_visibility="collapsed")
        if not loaded:
            st.download_button("⬇ Download sample CSV", sample_csv_bytes(), "pitchsense_match_sample.csv",
                               "text/csv", key="dl_sample_main")
    with st.expander("📋 Expected CSV format"):
        st.markdown(html_table(csv_format_table()), unsafe_allow_html=True)
        st.caption("If `Minute` is missing, 15-minute windows are assumed per player. Invalid rows and out-of-range "
                   "values are cleaned automatically and reported below.")
    df = None
    if upload is not None:
        try:
            df, errs, warns = validate_dataframe(pd.read_csv(upload))
        except Exception as exc:                                         # unreadable / malformed file
            df, errs, warns = None, [f"Could not read the file: {exc}"], []
        for e in errs:
            st.error(e)
        if warns:
            with st.expander(f"⚠ {len(warns)} data warning(s) · the file was cleaned automatically"):
                for w in warns:
                    st.markdown(f"- {w}")
    return df


def render_squad_editor() -> pd.DataFrame:
    """Manual mode: an editable table where the analyst adds, edits and removes players."""
    short = {"Player_Sprint_Fatigue": "Fatigue %", "Pass_Accuracy_Under_Press": "Pass acc. %",
             "Distance_Covered_km": "Distance km", "Ball_Loss_Count": "Ball losses"}
    cfg = {"Player_Name": st.column_config.TextColumn("Player", required=True, max_chars=30),
           "Player_Position": st.column_config.SelectboxColumn("Position", options=POSITIONS, required=True)}
    for col in PLAYER_FIELDS:
        spec = FACT_SPECS[col]
        is_int = not isinstance(spec["default"], float)
        cfg[col] = st.column_config.NumberColumn(short[col], min_value=spec["min"], max_value=spec["max"],
                                                 step=spec["step"], format="%d" if is_int else "%.1f", help=spec["desc"])
    st.markdown('<div class="upload-card"><div class="upload-title">👥 Build your squad</div>'
                '<div class="upload-sub">Add as many players as you need: click the empty row at the bottom to add one, '
                'select a row and press <b>Delete</b> to remove one. Team and opponent values are set in the sidebar '
                'and apply to everyone.</div></div>', unsafe_allow_html=True)
    return st.data_editor(st.session_state["squad_base"], num_rows="dynamic", hide_index=True,
                          key=f"squad_editor_{st.session_state['squad_ver']}", column_config=cfg)


# The two slots sit at the top of the main area (hero, then upload panel). They are created first and filled
# afterwards, because both depend on the data source chosen in the sidebar.
hero_slot = st.container()
upload_slot = st.container()

with st.sidebar:
    st.markdown(f'<div class="brand">{logo_img(40)}<div>PitchSense <span class="ai">AI</span></div></div>', unsafe_allow_html=True)
    mode = st.radio("Data source", MODES, key="mode")
    st.download_button("⬇ Download sample CSV", sample_csv_bytes(), "pitchsense_match_sample.csv", "text/csv")
    st.divider()

# ===========================================================================
# 6. HERO + RUN THE EXPERT SYSTEM
# ===========================================================================
with hero_slot:
    st.markdown(
        f'<div class="hero"><div class="hero-left">{logo_img(78)}<div><div class="eyebrow">PITCHSENSE AI · TACTICAL INTELLIGENCE SUITE</div>'
        '<div class="title">PitchSense AI — Tactical Expert System</div>'
        f'<div class="sub">Forward-chaining inference · {len(RULES)} production rules · fully explainable alerts</div></div></div>'
        f'<div class="pill">{MODE_PILL[mode]}</div></div>', unsafe_allow_html=True)

timeline_df: pd.DataFrame | None = None          # demo / CSV: one row per player AND time window
full_df: pd.DataFrame | None = None              # same, before filtering to the analysed player
manual_df = pd.DataFrame(columns=FACT_COLUMNS)   # manual: one row per player (a single "live" window)
if mode == "Upload CSV":
    with upload_slot:
        timeline_df = render_upload_panel()
elif mode == MODES[0]:
    timeline_df = sample_dataframe()
else:
    with upload_slot:
        manual_df, manual_notes = build_squad_frame(render_squad_editor(), {k: st.session_state[k] for k in TEAM_FIELDS})
        if manual_notes:
            with st.expander(f"ℹ️ {len(manual_notes)} note(s) about the squad table"):
                for note in manual_notes:
                    st.markdown(f"- {note}")

analysed_manual: str | None = None
with st.sidebar:
    if mode == "Manual simulation":
        st.selectbox("Demo scenario", list(SCENARIOS), key="scenario", on_change=load_scenario)
        with st.expander("🎯 Opponent", expanded=True):
            for n in ("Opponent_Build_Up_Time_s", "Opponent_Through_Ball_Count", "Opponent_xG_Created"):
                spec_slider(n)
        with st.expander("🧩 Our team shape", expanded=True):
            for n in ("Our_PPDA", "Space_Between_Lines", "Midfield_Line_Height_m", "Substitutes_Available"):
                spec_slider(n)
        if len(manual_df):
            analysed_manual = st.selectbox("Analysed player", manual_df["Player_Name"].tolist())
    if timeline_df is not None:
        full_df = timeline_df
        players = sorted(timeline_df["Player_Name"].unique())
        player = st.selectbox("Player", players) if len(players) > 1 else players[0]
        timeline_df = timeline_df[timeline_df["Player_Name"] == player].reset_index(drop=True)
        minutes = timeline_df["Minute"].astype(int).tolist()
        minute = st.select_slider("Match minute (analysed window)", options=minutes, value=minutes[-1])

engine = InferenceEngine(RULES)
results: list = []
summary: pd.DataFrame | None = None

if mode == "Upload CSV" and timeline_df is None:
    st.stop()                                    # nothing to analyse yet: the upload panel above explains what to do
if mode == "Manual simulation" and manual_df.empty:
    st.warning("Add at least one player in the squad table above to see the analysis.")
    st.stop()

if timeline_df is not None:                      # demo / CSV: analyse the chosen player in the chosen window
    results = analyze_timeline(timeline_df, engine)
    summary = summarize(timeline_df, results)
    idx = int(timeline_df.index[timeline_df["Minute"].astype(int) == minute][0])
    result = results[idx]
    squad_source = full_df[full_df["Minute"].astype(int) == minute]
    window_label = f"minute {minute}"
    players_total = full_df["Player_Name"].nunique()
else:                                            # manual: every player of the squad table in one live window
    result = engine.run(row_to_facts(manual_df[manual_df["Player_Name"] == analysed_manual].iloc[0]))
    squad_source = manual_df
    window_label = "current simulation"
    players_total = len(manual_df)

# ---- squad snapshot: every player present in the analysed window (works for 1..N players) -------------------
squad_df, squad_results, squad_team = squad_snapshot(squad_source, engine)

wm = result.working_memory
fired_sorted = sorted(result.fired, key=lambda f: SEV_ORDER[f.rule.severity])
fired_names = {f.rule.diagnosis for f in result.fired}
active_sorted = [f for f in fired_sorted if f.superseded_by is None]
merged_sorted = [f for f in fired_sorted if f.superseded_by is not None]

# ---- context chips -----------------------------------------------------------
ctx = [chip("Player", wm["Player_Name"]), chip("Position", wm["Player_Position"])]
if timeline_df is not None:                      # the metrics describe the last 15 minutes up to `minute`
    ctx.append(chip("Window", f"{max(0, minute - 15)}'–{minute}'"))
ctx += [chip("Opp. build-up", f'{wm["Opponent_Build_Up_Speed"]} ({wm["Opponent_Build_Up_Time_s"]:.1f}s)',
             "bad" if wm["Opponent_Build_Up_Speed"] == "Fast" else ""),
        chip("Ball losses", wm["Ball_Loss_Turnovers"], "bad" if wm["Ball_Loss_Turnovers"] == "High" else ""),
        chip("Through balls", wm["Opponent_Through_Balls"], "bad" if wm["Opponent_Through_Balls"] == "Frequent" else ""),
        chip("Midfield line", f'{wm["Midfield_Line_Height"]} ({wm["Midfield_Line_Height_m"]:.0f} m)'),
        chip("Subs left", wm["Substitutes_Available"])]
st.markdown(f'<div class="chips">{"".join(ctx)}</div>', unsafe_allow_html=True)

data_issues = check_consistency(wm)
if data_issues:
    st.markdown('<div class="alert" style="--c:#F59E0B"><div class="alert-top"><span class="badge">DATA CHECK</span></div>'
                + "".join(f'<div class="alert-rec">⚠ {esc(i)}</div>' for i in data_issues) + "</div>", unsafe_allow_html=True)

# ---- KPI row: a tile only turns red when the RULE that cares about it fired ----------------------------------
worst_sev = active_sorted[0].rule.severity if active_sorted else None
press = wm["Our_Pressing_Intensity"]
bench = wm["Press_Resistance_Benchmark"]
pass_tone = "bad" if DX_PRESS_RESIST in fired_names else "warn" if wm["Pass_Accuracy_Under_Press"] < bench + 8 else "ok"
dist_tone = "bad" if DX_INJURY in fired_names else "warn" if wm["Distance_Covered_km"] > 10 else "ok"
press_tone = {"High": "warn" if DX_DISJOINT in fired_names else "ok", "Medium": "ok",
              "Low": "bad" if DX_PRESSING in fired_names else "warn"}[press]
tiles = [
    kpi("Sprint fatigue", f'{wm["Player_Sprint_Fatigue"]}%', "R2 > 85 · R9 > 80", tone_hi(wm["Player_Sprint_Fatigue"], 70, 85)),
    kpi("Pass acc. under press", f'{wm["Pass_Accuracy_Under_Press"]}%', f'R7 < {bench}% ({wm["Player_Position"]})', pass_tone),
    kpi("Distance covered", f'{wm["Distance_Covered_km"]:.1f} km', "R9 > 11.5 km", dist_tone),
    kpi("Opponent xG (15')", f'{wm["Opponent_xG_Created"]:.2f}', "R8 > 0.75", tone_hi(wm["Opponent_xG_Created"], 0.4, 0.75)),
    kpi("Pressing intensity", press, f'PPDA {wm["Our_PPDA"]:.1f}', press_tone),
    kpi("Active alerts", str(len(active_sorted)),
        (f"Highest: {worst_sev}" + (f" · {len(merged_sorted)} superseded" if merged_sorted else "")) if worst_sev else "All clear",
        "bad" if worst_sev == "Critical" else "warn" if worst_sev in ("High", "Medium") else "ok"),
]
for col, tile in zip(st.columns(6), tiles):
    col.markdown(tile, unsafe_allow_html=True)

# ---- pitch + alert feed ---------------------------------------------------------
left, right = st.columns([1.7, 1])
with left:
    st.markdown('<div class="section">Tactical pitch · live shape & vulnerabilities</div>', unsafe_allow_html=True)
    st.plotly_chart(build_pitch(wm, fired_names, squad_df), theme=None, config={"displayModeBar": False}, key="pitch")
    st.markdown(PITCH_LEGEND, unsafe_allow_html=True)
with right:
    st.markdown('<div class="section">Expert system alerts</div>', unsafe_allow_html=True)
    cards = "".join(alert_card(f) for f in active_sorted) or \
        '<div class="empty">✅ No tactical alerts.<br>Current metrics trigger none of the rules.</div>'
    if merged_sorted:
        cards += ('<div class="section">Superseded by a higher-priority rule</div>'
                  + "".join(alert_card(f) for f in merged_sorted))
    st.markdown(f'<div class="feed">{cards}</div>', unsafe_allow_html=True)

# ===========================================================================
# 7. TABS
# ===========================================================================
tab_time, tab_squad, tab_why, tab_trace, tab_wm, tab_kb, tab_export = st.tabs(
    ["📈 Match Timeline", "👥 Squad View", "💡 Explanation (Why?)", "🔁 Inference Trace", "🧠 Working Memory",
     "📚 Knowledge Base", "📤 Export Report"])

with tab_time:
    if timeline_df is None or len(timeline_df) < 2:
        st.info("A timeline needs **several time windows per player**. Switch the data source to **Demo match**, or "
                "upload a CSV that has more than one `Minute` for the player. (Manual simulation describes a single moment.)")
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(fatigue_xg_chart(timeline_df, summary, minute), theme=None,
                        config={"displayModeBar": False}, key="chart_fatigue")
        c2.plotly_chart(pass_loss_chart(timeline_df, minute), theme=None,
                        config={"displayModeBar": False}, key="chart_pass")
        st.markdown('<div class="section">Alerts by interval (diamonds above = worst severity)</div>', unsafe_allow_html=True)
        timeline_table = summary.assign(Worst=summary["Worst"].map(lambda w: severity_badge(w if isinstance(w, str) else "OK")))   # NaN = no alert
        st.markdown(html_table(timeline_table, html_cols=("Worst",),
                               formats={"Distance km": "{:.1f}", "Opp. xG": "{:.2f}"}), unsafe_allow_html=True)

with tab_squad:
    if len(squad_df) < 2:
        st.info("Squad view needs **several players** in the same window. In **Manual simulation** add players in the squad "
                "table; in **Demo / CSV** mode use a file with more than one `Player_Name`.")
    else:
        st.markdown(f'<div class="section">Team-wide alerts · {window_label}</div>', unsafe_allow_html=True)
        team_cards = "".join(alert_card(f) for f in squad_team) or \
            '<div class="empty">✅ No team-level alerts in this window.</div>'
        st.markdown(f'<div class="feed" style="max-height:340px">{team_cards}</div>', unsafe_allow_html=True)
        if players_total > len(squad_df):
            st.caption(f"Only {len(squad_df)} of {players_total} players have data in this window.")

        exhausted, subs_left = substitution_capacity(squad_results)
        if exhausted > subs_left:                # more players need replacing than the bench allows
            st.markdown(
                '<div class="alert" style="--c:#F59E0B"><div class="alert-top"><span class="badge">SUBSTITUTIONS</span></div>'
                f'<div class="alert-title">{exhausted} exhausted player(s), {subs_left} substitution(s) left</div>'
                '<div class="alert-rec">' + ("Use the remaining substitutions on the top of the ranking below and protect the others by cutting their workload."
                                             if subs_left else "No substitutions left: protect the exhausted players by cutting their workload (R11).")
                + "</div></div>", unsafe_allow_html=True)

        st.markdown('<div class="section">Player ranking · who needs attention first</div>', unsafe_allow_html=True)
        top = squad_df.iloc[0]
        if top["Status"] != "OK":
            c = SEV_COLOR[top["Status"]]
            st.markdown(
                f'<div class="alert" style="--c:{c}"><div class="alert-top"><span class="badge">{top["Status"].upper()}</span>'
                f'<span class="rid">PRIORITY #1</span></div>'
                f'<div class="alert-title">{esc(top["Player"])} · {esc(top["Position"])}</div>'
                f'<div class="alert-rec">➡ {esc(top["Recommendation"])}</div></div>', unsafe_allow_html=True)
        shown = squad_df.drop(columns=["Recommendation"]).assign(
            Status=squad_df["Status"].map(severity_badge), **{"Fatigue %": squad_df["Fatigue %"].map(fatigue_bar)})
        st.markdown(html_table(shown, html_cols=("Status", "Fatigue %"), formats={"Distance km": "{:.1f}"}),
                    unsafe_allow_html=True)
        st.plotly_chart(squad_chart(squad_df, window_label), theme=None, config={"displayModeBar": False}, key="chart_squad")

with tab_why:
    if not result.fired:
        st.info("No rule fired, so there is nothing to explain yet. See below why each rule did not fire.")
    for f in fired_sorted:
        merged_note = f" · covered by {f.superseded_by}" if f.superseded_by else ""
        with st.expander(f"{f.rule.rule_id} · {f.rule.diagnosis}  ({f.rule.severity}){merged_note}", expanded=True):
            if f.superseded_by:
                st.info(f"Conflict resolution: {f.superseded_by} has a higher priority and its advice either includes or "
                        f"contradicts this rule's advice, so this one is shown as superseded instead of as a separate recommendation.")
            st.markdown(f"**Rule:** {f.rule.name}  ·  **Fired in cycle:** {f.cycle}  ·  **Type:** {f.rule.source}")
            st.code(f.rule.as_text(), language=None, wrap_lines=True)
            st.markdown("**Evidence (why the IF-part was true):**")
            st.markdown(html_table(pd.DataFrame([
                {"Condition": c.describe(), "Actual value": "—" if c.fact.startswith(DX_PREFIX) else str(a), "Satisfied": "✅"}
                for c, a in f.evidence])), unsafe_allow_html=True)
            st.markdown(f"**Football reasoning:** {f.rule.rationale}")
            if any(c.fact.startswith(DX_PREFIX) for c, _ in f.evidence):
                st.caption("🔗 Reached by chaining on conclusions made by earlier rules.")
    st.markdown('<div class="section">Why did the other rules NOT fire?</div>', unsafe_allow_html=True)
    for rule, reasons in result.not_fired:
        with st.expander(f"{rule.rule_id} · {rule.diagnosis} (not triggered)"):
            for reason in reasons:
                st.markdown(f"- ❌ {reason}")

with tab_trace:
    st.markdown("The engine's step-by-step reasoning for the analysed window: **abstract → match → resolve → fire**.")
    with st.expander("ℹ️ How to read this log"):
        st.markdown(
            "- **ABSTRACT**: raw numbers are converted into labels the rules understand (e.g. *PPDA 12.8 → pressing = Low*).\n"
            "- **CYCLE n**: one turn of the engine. The **agenda** lists the rules whose IF-part is true right now and that "
            "have not fired yet. The engine picks the one with the **highest priority** (conflict resolution).\n"
            "- **FIRE**: the chosen rule fires. Its diagnosis is stored as a new fact (`Diagnosis::… = True`), which can make "
            "other rules applicable in the next cycle: that is **forward chaining**.\n"
            "- **RESOLVE**: once inference has finished, a higher-priority rule takes precedence over rules whose advice it "
            "includes or contradicts (*supersedes*), so you never get two contradicting recommendations.\n"
            "- The log ends when the agenda is empty: no rule can fire any more (a *fixed point*).")
    st.markdown(trace_html(result.trace), unsafe_allow_html=True)

with tab_wm:
    st.markdown("All facts currently in working memory and where each came from.")
    st.markdown(html_table(pd.DataFrame([{"Fact": k, "Value": str(v), "Origin": result.origin[k]} for k, v in wm.items()]),
                           max_height=True), unsafe_allow_html=True)

with tab_kb:
    st.markdown(f"**{len(RULES)} production rules.** Each card reads *IF* all conditions are true *THEN* a diagnosis is made and "
                "a recommendation is given. R1-R3 are the core rules; R4-R{len(RULES)} extend them, several by chaining on earlier diagnoses.")
    with st.expander("ℹ️ How to read a rule card"):
        st.markdown(
            "- **Severity**: how urgent the alert is (Critical > High > Medium).\n"
            "- **Priority**: when several rules are applicable at once, the highest priority fires first (conflict resolution).\n"
            "- **Scope**: *Player* rules are about one player (used by the Squad view); *Team* rules are about the whole side.\n"
            "- **Core / Extended**: Core rules come from the project specification; Extended rules were added later.\n"
            "- **Supersedes**: when both fire, this rule takes precedence over the listed ones (its advice includes or contradicts theirs).\n"
            "- Words in `code style` (e.g. `Player_Name`) are filled in with the real value when the rule fires.")
    st.markdown('<div class="rules-grid">' + "".join(rule_card(r) for r in RULES) + "</div>", unsafe_allow_html=True)
    st.markdown('<div class="section">Symbolic abstraction thresholds</div>', unsafe_allow_html=True)
    st.caption("Expert-knowledge assumptions used to turn raw tracking numbers into labels such as Fast / Low / High. "
               "They are domain heuristics, not statistically fitted values, and can be tuned per league or team.")
    st.markdown(html_table(pd.DataFrame(THRESHOLD_TABLE, columns=["Symbolic fact", "Label", "Raw-data condition"])),
                unsafe_allow_html=True)
    st.markdown('<div class="section">Data dictionary</div>', unsafe_allow_html=True)
    st.markdown(html_table(pd.DataFrame([{"Fact": k, "Scope": v["scope"], "Valid range": f'{v["min"]} – {v["max"]}',
                                          "Definition": v["desc"]} for k, v in FACT_SPECS.items()])), unsafe_allow_html=True)

with tab_export:
    st.markdown('<div class="section">Export</div>', unsafe_allow_html=True)
    export_df = full_df if full_df is not None else manual_df
    alerts_df = alerts_dataframe(export_df.to_dict("records"), analyze_timeline(export_df, engine))
    win = minute if timeline_df is not None else None
    squad_for_export = squad_df if len(squad_df) > 1 else None
    timeline_for_export = summary if summary is not None and len(summary) > 1 else None
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(wm["Player_Name"])).strip("_") or "player"
    pdf_sig = repr((mode, win, sorted((k, str(v)) for k, v in wm.items()),
                    int(pd.util.hash_pandas_object(export_df, index=False).sum())))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**📄 PDF match report**")
        st.caption("Summary, metrics, squad view, timeline and the full explanation for the analysed window.")
        if st.button("Prepare PDF report", key="make_pdf"):
            try:
                st.session_state["pdf_report"] = dict(
                    sig=pdf_sig, name=f"pitchsense_report_{safe_name}_{win or 'sim'}.pdf",
                    data=build_pdf_report(result, source=mode, minute=win, timeline=timeline_for_export,
                                          squad=squad_for_export, team_alerts=squad_team))
            except Exception as exc:                                  # never crash the dashboard on export
                st.error(f"Could not build the PDF: {exc}")
        pdf_state = st.session_state.get("pdf_report")
        if pdf_state and pdf_state["sig"] == pdf_sig:
            st.download_button("⬇ Download PDF", pdf_state["data"], pdf_state["name"], "application/pdf", key="dl_pdf")
        elif pdf_state:
            st.caption("⚠ The data changed since the last PDF was prepared. Click the button again to refresh it.")
    with c2:
        st.markdown("**🧾 Alerts table (CSV)**")
        st.caption(f"Every fired rule: {len(alerts_df)} row(s) for "
                   f"{'the whole match, all players' if full_df is not None else 'the current simulation, all players'}.")
        st.download_button("⬇ Download alerts CSV", alerts_df.to_csv(index=False).encode("utf-8-sig"),
                           f"pitchsense_alerts_{safe_name}.csv", "text/csv", key="dl_alerts")
    with c3:
        st.markdown("**📊 Data tables (CSV)**")
        if squad_for_export is None and summary is None:
            st.caption("Squad and timeline tables need several players or several time windows.")
        if squad_for_export is not None:
            st.download_button(f"⬇ Squad ({window_label})", squad_df.to_csv(index=False).encode("utf-8-sig"),
                               f"pitchsense_squad_{win or 'sim'}.csv", "text/csv", key="dl_squad")
        if timeline_for_export is not None:
            st.download_button("⬇ Timeline summary", summary.drop(columns=["Worst"]).to_csv(index=False).encode("utf-8-sig"),
                               f"pitchsense_timeline_{safe_name}.csv", "text/csv", key="dl_timeline")
    with st.expander("Preview: alerts table"):
        st.markdown(html_table(alerts_df, max_height=True), unsafe_allow_html=True)
