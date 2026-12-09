import hashlib
import html
import importlib.util
import io
import json
import logging
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_utils as du
import mailer
import theme
import results_loader

APP_NAME = "Sentinel Vision"

def _output_base():
    val = os.environ.get("SENTINEL_OUTPUT_BASE", "")
    if not val:
        try:
            val = st.secrets.get("SENTINEL_OUTPUT_BASE", "")
        except Exception:
            val = ""
    return str(val).strip()

OUTPUT_BASE = _output_base()

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_data
def load_sop_kb():
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sop_kb.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else data.get("sops", [])
    except Exception:
        pass
    return []

@st.cache_data(show_spinner=False)
def prepare_cached(raw, profile):
    return du.prepare(raw, profile)

@st.cache_data(show_spinner=False)
def load_real_data(base, profile):
    here = Path(os.path.dirname(os.path.abspath(__file__)))
    candidates = []
    if base:
        candidates.append(Path(base) / profile / "11_diagnosis" / f"{profile}_diagnosis.csv")
    candidates.append(here / f"{profile}_diagnosis.csv")
    for path in candidates:
        if path.is_file():
            try:
                d = pd.read_csv(path, low_memory=False)
            except Exception:
                continue
            if du.is_diagnosis(d):
                return d
    return pd.DataFrame()

def load_metro_reference_data(base):
    here = Path(os.path.dirname(os.path.abspath(__file__)))
    direct_scenarios_dir = Path(r"C:\stage 4,2\stage 4,2\DEPI_project\out\metro\10_scenarios")
    roots = []
    if base:
        base_path = Path(base)
        roots.extend([
            base_path / "metro" / "11_diagnosis",
            base_path / "metro" / "10_scenarios",
            base_path / "metro",
            base_path,
        ])
    roots.extend([
        direct_scenarios_dir,
        here,
        here / "10_scenarios",
        here / "data",
        here / "metro",
        here / "11_diagnosis",
    ])

    def _load(filename):
        seen = set()
        for root in roots:
            candidate = root / filename
            key = str(candidate.resolve())
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file():
                try:
                    return pd.read_csv(candidate, low_memory=False)
                except Exception:
                    continue
        return pd.DataFrame()

    return _load("metro_diagnosis.csv"), _load("metro_scenarios_test.csv")

def _window_key(values):
    numeric = pd.to_numeric(values, errors="coerce")
    out = values.astype("string").str.strip()
    valid = numeric.notna()
    out.loc[valid] = numeric.loc[valid].round().astype("Int64").astype("string")
    return out

def apply_metro_references(frame, diagnosis_ref, scenarios_ref):
    result = frame.copy()
    if "window_id" not in result.columns:
        return result
    keys = _window_key(result["window_id"])

    if not diagnosis_ref.empty and {"window_id_start", "culprit_1_sensor"}.issubset(diagnosis_ref.columns):
        diag = diagnosis_ref.copy()
        diag["_window_key"] = _window_key(diag["window_id_start"])
        diag = diag.dropna(subset=["_window_key"]).drop_duplicates("_window_key", keep="last").set_index("_window_key")
        for col in ("culprit_1_sensor", "culprit_2_sensor", "culprit_3_sensor",
                    "culprit_1_error", "culprit_1_zscore_max", "culprit_1_direction"):
            if col in diag.columns:
                result[col] = keys.map(diag[col])
        if "culprit_1_sensor" in result.columns:
            primary = result["culprit_1_sensor"].replace(r"^\s*$", pd.NA, regex=True)
            if "culprit_sensor" in result.columns:
                result["culprit_sensor"] = primary.combine_first(result["culprit_sensor"])
            else:
                result["culprit_sensor"] = primary

    if not scenarios_ref.empty and {"window_id", "scenario"}.issubset(scenarios_ref.columns):
        scenarios = scenarios_ref.copy()
        scenarios["_window_key"] = _window_key(scenarios["window_id"])
        scenarios = scenarios.dropna(subset=["_window_key"]).drop_duplicates("_window_key", keep="last").set_index("_window_key")
        for source_col, target_col in (("scenario", "detected_scenario"),
                                       ("sensors", "scenario_sensors"),
                                       ("ground_truth", "reference_ground_truth")):
            if source_col in scenarios.columns:
                result[target_col] = keys.map(scenarios[source_col])
    return result

@st.cache_data(show_spinner=False)
def diagnosis_cached(src_df, profile, thr):
    return du.from_diagnosis(src_df, profile, thr)

@st.cache_data(show_spinner=False)
def top_sops(query):
    return None

def wide(fn, *args, **kw):
    try:
        return fn(*args, width="stretch", **kw)
    except TypeError:
        return fn(*args, use_container_width=True, **kw)

def sop_for(row):
    return du.recommend_sop(row["detected_scenario"], row["culprit_sensor"], sop_data)

def sop_card(sop, max_steps=None):
    st.markdown(f"**{sop.get('title', '')}**")
    st.write(sop.get("description", ""))
    for i, step in enumerate(sop.get("steps", [])[:max_steps], 1):
        st.markdown(f"{i}. {step}")

def appbar(large=False):
    st.markdown(
        f'<div class="appbar{" appbar-lg" if large else ""}"><div class="appbrand">' + theme.icon("ai", "anim-glow", 44 if large else 24) + '<span class="appbrand-text">' + html.escape(APP_NAME.upper()) + '</span></div>'
        '<div class="appbar-caption">INTELLIGENT INDUSTRIAL MONITORING</div></div>',
        unsafe_allow_html=True,
    )

def appbar_html():
    return ('<div class="appbar"><div class="appbrand">' + theme.icon("ai", "anim-glow", 24) + '<span class="appbrand-text">' + html.escape(APP_NAME.upper()) + '</span></div>'
            '<div class="appbar-caption">INTELLIGENT INDUSTRIAL MONITORING</div></div>')

VIDEO_FILES = {
    "pump": ("water_pump.mp4", "Water Pump"),
    "iot": ("hydroponics.mp4", "Hydroponics"),
    "metro": ("metro.mp4", "Metro Air Compressor"),
}

INTRO_SECONDS = 5
INTRO_CLIPS = {"metro": "metro_5s.mp4", "pump": "pump_5s.mp4", "iot": "iot_5s.mp4"}

def render_profile_video(profile):
    if profile not in VIDEO_FILES:
        return False
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "videos")
    for path, trim in ((os.path.join(base, "intro", INTRO_CLIPS[profile]), False), (os.path.join(base, VIDEO_FILES[profile][0]), True)):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            if trim:
                st.video(path, autoplay=True, loop=False, muted=True, start_time=0, end_time=INTRO_SECONDS)
            else:
                st.video(path, autoplay=True, loop=False, muted=True)
            return True
    return False

def next_page_after_load(profile):
    return "intro" if profile in VIDEO_FILES else "dashboard"

def reset_to_landing():
    for key in ("_raw", "_file_key", "_uploaded_name", "_profile", "figs_zip"):
        st.session_state.pop(key, None)
    st.session_state.page = "landing"
    st.rerun()

if "appearance" not in st.session_state:
    st.session_state.appearance = "Light"
if "page" not in st.session_state:
    st.session_state.page = "landing"
if "_raw" not in st.session_state:
    st.session_state._raw = None
if "_file_key" not in st.session_state:
    st.session_state._file_key = None
if "_uploaded_name" not in st.session_state:
    st.session_state._uploaded_name = None
if "_profile" not in st.session_state:
    st.session_state._profile = None

sop_data = list(results_loader.load_sop_docs().values())
sop_scenarios = [s.get("scenario") for s in sop_data]
FIGS = {}

if st.session_state.page == "landing":
    _mode_land = theme.resolve_mode(st.session_state.appearance)
    st.markdown(theme.css(_mode_land, "generic", rich=True, landing=True), unsafe_allow_html=True)
    if st.button(" ", icon=":material/dark_mode:" if _mode_land == "light" else ":material/light_mode:",
                 help="Switch to Dark Mode" if _mode_land == "light" else "Switch to Light Mode",
                 key="landing_theme_toggle", type="tertiary"):
        st.session_state.appearance = "Dark" if st.session_state.appearance == "Light" else "Light"
        st.rerun()
    appbar(large=True)
    st.markdown(
        '<section class="landing-shell">'
        '<div class="landing-eyebrow">PREDICTIVE INTELLIGENCE PLATFORM</div>'
        '<div class="landing-icons">'
        f'<div class="li">{theme.icon("train", "anim-bob", 30)}</div>'
        f'<div class="li">{theme.icon("gear", "anim-spin", 30)}</div>'
        f'<div class="li">{theme.icon("leaf", "anim-bob", 30)}</div>'
        '</div>'
        '<h1 class="landing-title">Predict Before Failure.</h1>'
        '<p class="landing-copy">Turn your existing sensors into early failure warnings.</p>'
        '<p class="landing-support">Transform industrial sensor data into actionable maintenance insights with AI-powered predictive analytics.</p>'
        '</section>',
        unsafe_allow_html=True,
    )

    left_space, start_col, upload_col, right_space = st.columns([1, 2.25, 3, 1], vertical_alignment="center")
    with start_col:
        st.markdown('<div class="get-started"><span class="gs-inner">Get Started <span class="arrow">→</span></span></div>', unsafe_allow_html=True)
    with upload_col:
        st.markdown('<div class="upload-heading">Upload Data</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload Data", type=["csv"], label_visibility="collapsed", key="landing_csv_upload"
        )
        st.markdown('<div class="upload-note">CSV files only · Any file linked to our system is recognised automatically</div>', unsafe_allow_html=True)
        st.markdown('<div class="upload-heading" style="margin-top:14px">Email</div>', unsafe_allow_html=True)
        landing_email = st.text_input(
            "Email", value=st.session_state.get("_alert_email", ""), placeholder="name@company.com",
            label_visibility="collapsed", key="landing_email",
        )
        st.session_state["_alert_email"] = landing_email.strip()

    if uploaded is not None:
        file_key = (uploaded.name, uploaded.size)
        if st.session_state.get("_file_key") != file_key:
            try:
                with st.spinner("Reading and identifying your dataset..."):
                    uploaded.seek(0)
                    loaded = du.read_big_csv(uploaded)
                    detected = du.detect_profile(loaded, uploaded.name)
                    st.session_state._raw = loaded
                    st.session_state._file_key = file_key
                    st.session_state._uploaded_name = uploaded.name
                    st.session_state._profile = detected
                    st.session_state.page = next_page_after_load(detected)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read this CSV file: {exc}")

    st.stop()

if st.session_state.page == "intro":
    _raw_intro = st.session_state.get("_raw")
    _prof_intro = st.session_state.get("_profile")
    if _raw_intro is None or _prof_intro not in VIDEO_FILES:
        st.session_state.page = "dashboard" if _raw_intro is not None else "landing"
        st.rerun()
    _mode_intro = theme.resolve_mode(st.session_state.appearance)
    st.markdown(theme.css(_mode_intro, _prof_intro, rich=True) + theme.intro_css(INTRO_SECONDS, _prof_intro), unsafe_allow_html=True)
    _, _heading = VIDEO_FILES[_prof_intro]
    _ic_name, _ic_anim = theme.HERO_ICON.get(_prof_intro, theme.HERO_ICON["generic"])
    with st.container(key="intro_video"):
        _has_video = render_profile_video(_prof_intro)
    st.markdown(
        '<div class="intro-overlay"><div class="intro-side">'
        + theme.icon(_ic_name, "anim-" + _ic_anim, 84)
        + f'<div class="intro-brand">{html.escape(APP_NAME.upper())}</div>'
        f'<h1 class="intro-name">{html.escape(_heading)}</h1>'
        f'<div class="intro-sub">File loaded · {html.escape(str(st.session_state.get("_uploaded_name") or "Demo dataset"))}</div>'
        f'</div><div class="intro-loader"><div class="lbl"><span>LOADING YOUR DASHBOARD</span><span>{html.escape(APP_NAME.upper())}</span></div>'
        '<div class="track"><i></i></div></div></div>',
        unsafe_allow_html=True,
    )
    time.sleep(INTRO_SECONDS if _has_video else 3)
    st.session_state.page = "dashboard"
    st.rerun()

raw = st.session_state.get("_raw")
if raw is None:
    st.session_state.page = "landing"
    st.rerun()

profile = st.session_state.get("_profile") or du.detect_profile(raw, str(st.session_state.get("_uploaded_name") or ""))
if profile not in du.PROFILES:
    profile = "generic"

sb = st.sidebar
sb.markdown(
    '<div class="sidebar-heading"><div class="sidebar-eyebrow">AI-POWERED SYSTEM</div>'
    '<div class="sidebar-title">Control Panel</div>'
    '<div class="sidebar-description">Configure your monitoring workspace.</div></div>',
    unsafe_allow_html=True,
)
view = sb.radio("Workspace", ["Technician View", "Engineer & Scientist View"], index=0)
is_stake = view == "Engineer & Scientist View"
sb.markdown("---")

if st.session_state.appearance == "Light":
    theme_icon, theme_help = ":material/dark_mode:", "Switch to Dark Mode"
else:
    theme_icon, theme_help = ":material/light_mode:", "Switch to Light Mode"
if sb.button(" ", icon=theme_icon, help=theme_help, key="theme_toggle", type="tertiary", width="stretch"):
    st.session_state.appearance = "Dark" if st.session_state.appearance == "Light" else "Light"
    st.rerun()
appearance = st.session_state.appearance
sb.markdown("---")
_metrics = results_loader.load_metrics(profile) 

metrics_path = os.path.join(results_loader.results_dir(), "metrics_summary.csv")
thr = du.DIAG_THR

if os.path.exists(metrics_path):
    _metrics_df = pd.read_csv(metrics_path)
    _match = _metrics_df[_metrics_df['dataset'].str.lower() == profile.lower()]
    if not _match.empty:
        thr = float(_match['threshold'].iloc[0])

if sb.button("Refresh analysis", use_container_width=True):
    st.cache_data.clear()
    st.rerun()
if sb.button("Change dataset", use_container_width=True):
    reset_to_landing()
sb.markdown("---")
sb.caption(f"Current file: {st.session_state.get('_uploaded_name') or 'Demo dataset'}")

with sb.expander("Explore demo data"):
    demo_choice = sb.selectbox("Demo equipment", ["Metro air compressor", "Water pump", "Hydroponics"], key="demo_profile_choice")
    if sb.button("Load selected demo", key="load_demo_data", use_container_width=True):
        demo_profile = {"Metro air compressor": "metro", "Water pump": "pump", "Hydroponics": "iot"}[demo_choice]
        st.session_state._raw = du.make_demo(demo_profile)
        st.session_state._profile = demo_profile
        st.session_state._uploaded_name = f"{demo_choice} demo"
        st.session_state._file_key = ("demo", demo_profile)
        st.session_state.page = next_page_after_load(demo_profile)
        st.rerun()

load_error = None
using_demo = str(st.session_state.get("_uploaded_name", "")).lower().endswith(" demo")
profile = st.session_state.get("_profile") or du.detect_profile(raw, str(st.session_state.get("_uploaded_name") or ""))
if profile not in du.PROFILES:
    profile = "generic"

try:
    df, notes = results_loader.load_pipeline_results(profile)
except Exception as e:
    st.error(f"Error loading results from results_loader: {e}")
    st.stop()

is_diag = du.is_diagnosis(df)
if is_diag:
    df, notes_diag, sensors = diagnosis_cached(df, profile, thr)
    notes.extend(notes_diag)
else:
    sensors = du.get_sensor_cols(df, profile)

df = du.add_status(df, thr, sop_scenarios)

if is_diag:
    _p = pd.to_numeric(df["prediction"], errors="coerce").fillna(0) > 0
    df.loc[_p, "status"] = "Critical"
    df.loc[~_p & (df["status"] == "Critical"), "status"] = "Warning"

metro_diagnosis_ref = pd.DataFrame()
metro_scenarios_ref = pd.DataFrame()
if profile == "metro":
    metro_diagnosis_ref, metro_scenarios_ref = load_metro_reference_data(OUTPUT_BASE)
    df = apply_metro_references(df, metro_diagnosis_ref, metro_scenarios_ref)
    if metro_diagnosis_ref.empty:
        notes.append("Metro root-cause reference not found: place metro_diagnosis.csv beside the app or in the configured Metro output folder.")
    if metro_scenarios_ref.empty:
        notes.append("Metro scenario reference not found: place metro_scenarios_test.csv beside the app or in the configured Metro output folder.")

info = du.PROFILES[profile]
mode = theme.resolve_mode(appearance)
ACC, ACC2 = theme.accents(profile, mode)
SC = theme.status(mode, profile)
PALM = theme.pal(profile)[mode]
_L = theme.SCALES.get(profile, theme.SCALES["generic"])
GRID = theme.rgba(_L["muted"], .25)
st.markdown(theme.css(mode, profile, rich=True, data_bg=theme.data_background(df, sensors, mode, profile)), unsafe_allow_html=True)

BAND = {"metro": ("#2B1B12", "#5A3A26", "#7C5236", "#E3A978"),
        "pump": ("#0F2A47", "#1D4E7A", "#2E6DA4", "#BBDEFB"),
        "iot": ("#1E4A33", "#2D6B4A", "#4A8A66", "#C8E6C9")}
if profile in BAND:
    _b1, _b2, _b3, _bic = BAND[profile]
    if mode == "dark":
        _b1, _b2, _b3 = (theme.mix(c, "#FFFFFF", .14) for c in (_b1, _b2, _b3))
    _ph = theme._photo_uri(profile)
    _al = (.86, .74, .62) if _ph else (1, 1, 1)
    BAND_BG = (f"linear-gradient(135deg,{theme.rgba(_b1, _al[0])},{theme.rgba(_b2, _al[1])},{theme.rgba(_b3, _al[2])})"
               + (f",url('{_ph}') center/cover no-repeat" if _ph else ""))
    _kpi_bg = "#FFFFFF" if mode == "light" else PALM["card"]
    st.markdown(f"""<style>
.hero-band,.hero-band *{{color:#F7F1E9!important}}
.hero-band .ic{{color:{_bic}!important}}
.hero-band .appbrand-text{{background:none!important;-webkit-text-fill-color:#F7F1E9!important}}
.hero-band .appbar{{border-bottom:1px solid rgba(247,241,233,.55)}}
.hero-band .metro-hero{{background:none!important;border:0!important;box-shadow:none!important;padding:0!important}}
.hero-band .badge{{background:rgba(247,241,233,.12)!important;border-color:rgba(247,241,233,.55)!important}}
.hero-band code{{background:rgba(0,0,0,.28)!important}}
.hero-band .band-note{{font-size:.88rem;line-height:1.6;margin-top:6px;opacity:.92}}
.kpis{{margin-top:-80px;position:relative;z-index:2}}
.kpi{{background:{_kpi_bg}!important;box-shadow:0 10px 26px -16px rgba(0,0,0,.55)}}
</style>""", unsafe_allow_html=True)

subtitle = "Charts and health analytics for engineers and scientists" if is_stake else "Key insights, diagnostics and SOP retrieval for technicians"
badges = [info["label"], "Demo data" if using_demo else "Uploaded data"]
if profile in BAND:
    import re as _re

    def _band_note(text):
        return '<div class="band-note">' + _re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(str(text))) + '</div>'

    _notes_html = "".join(_band_note(n) for n in notes)
    if using_demo:
        _notes_html += _band_note("Currently showing generated demo data. You can upload your own CSV using Change dataset.")
    st.markdown(f'<div class="hero-band" style="background:{BAND_BG};margin:-2.2rem -2rem 0;padding:2.2rem 2rem 110px;">'
                + appbar_html() + theme.hero(profile, info["label"], subtitle, badges) + _notes_html + '</div>', unsafe_allow_html=True)
else:
    appbar()
    st.markdown(theme.hero(profile, info["label"], subtitle, badges), unsafe_allow_html=True)
    for note in notes:
        st.caption(note)
    if using_demo:
        st.caption("Currently showing generated demo data. You can upload your own CSV using Change dataset.")

if df.empty:
    st.error("The dataset contains no usable rows. Please upload a CSV with at least one data row.")
    st.stop()

total = len(df)
n_crit = int((df.status == "Critical").sum())
n_warn = int((df.status == "Warning").sum())
n_ok = total - n_crit - n_warn
health = (1 - df.anomaly_score.mean()) * 100
worst = df.loc[df.anomaly_score.idxmax()]

OPEN_ON = {
    "metro": "strongest",
    "pump": "main_sensor",
    "iot": "strongest",
}
if profile in OPEN_ON and {"prediction", "reconstruction_error", "culprit_sensor"}.issubset(df.columns):
    _al = df[pd.to_numeric(df["prediction"], errors="coerce") == 1]
    _al = _al[_al["culprit_sensor"] != "Unknown"]
    if not _al.empty:
        if OPEN_ON[profile] == "main_sensor":
            _al = _al[_al["culprit_sensor"] == _al["culprit_sensor"].value_counts().idxmax()]
        worst = df.loc[pd.to_numeric(_al["reconstruction_error"], errors="coerce").idxmax()]

tone = "bad" if n_crit else "ok"
st.markdown(
    '<div class="kpis">'
    + theme.kpi("windows", f"{total:,}", "Time windows checked")
    + theme.kpi("ok", f"{n_ok:,}", "Healthy windows", "ok")
    + theme.kpi("alert", f"{n_crit + n_warn:,}", "Alerts (warning + critical)", tone)
    + theme.kpi("health", f"{health:.0f}%", "Average machine health")
    + '</div>', unsafe_allow_html=True,
)

def show(fig, key, title=None, height=360, legend="top", unified=False):
    theme.style_fig(fig, mode, title, height, (ACC, ACC2), legend=legend, profile=profile)
    if unified:
        fig.update_layout(hovermode="x unified")
    FIGS[key] = fig
    wide(st.plotly_chart, fig, key=key, config=theme.plot_config(key))

def png_bytes(fig, scale=2, width=1100, height=None):
    f = go.Figure(fig)
    card = theme.SURFACE[profile][mode]["card"]
    f.update_layout(paper_bgcolor=card, plot_bgcolor=card)
    return f.to_image(format="png", scale=scale, width=width, height=height or int(f.layout.height or 450))

STATUS_COLORS = {"Healthy": SC["ok"], "Warning": SC["warn"], "Critical": SC["bad"]}
SLICE_TXT = ({"Healthy": _L["night"], "Warning": _L["white"], "Critical": _L["white"]} if mode == "light"
             else {"Healthy": _L["white"], "Warning": _L["night"], "Critical": _L["night"]})
CHART_STATUS = theme.CHART_COLORS
THR_COLOR = SC["bad"]
LEGEND_COLORS = None
if profile in CHART_STATUS:
    STATUS_COLORS = dict(CHART_STATUS[profile][mode])
    SLICE_TXT = {k: _L["night"] for k in STATUS_COLORS}
    THR_COLOR = STATUS_COLORS["Critical"]
    LEGEND_COLORS = {"ok": STATUS_COLORS["Healthy"], "warn": STATUS_COLORS["Warning"], "bad": STATUS_COLORS["Critical"]}

def _ts_col():
    for c in ("timestamp", "timestamp_start"):
        if c in df.columns:
            return c
    return None

def status_bins(nbins=16):
    n = max(4, min(nbins, total))
    g = pd.cut(np.arange(total), bins=n, labels=False)
    t = pd.crosstab(g, df.status.values).reindex(columns=["Normal", "Warning", "Critical"], fill_value=0)
    t.index = [str(df.window_id.iloc[np.where(g == i)[0][0]]) if (g == i).any() else str(i) for i in t.index]
    return t

def fig_culprit_bar(limit=6):
    vc = culprit_counts().head(limit)
    if vc.empty:
        return None
    names = [du.friendly(profile, n) for n in vc.index]
    fig = go.Figure(go.Bar(x=vc.values, y=names, orientation="h", marker=dict(color=vc.values, colorscale=theme.scale(mode, profile=profile), cmin=-float(vc.max()) * .45, cmax=float(vc.max()), line_width=0),
                           text=vc.values, textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Alert windows", showspikes=False)
    return fig

def fig_timeline():
    y_all = df.anomaly_score.to_numpy(dtype="float64")
    wid = pd.to_numeric(df.window_id, errors="coerce").to_numpy(dtype="float64")
    unique_x = np.isfinite(wid).all() and len(np.unique(wid)) == total and bool(np.all(np.diff(wid) > 0))
    x_all = wid if unique_x else np.arange(1, total + 1, dtype="float64")
    name = "Anomaly score"
    if total > 2500:
        groups = np.array_split(np.arange(total), 1500)
        pk = np.array([g[int(np.argmax(y_all[g]))] for g in groups])
        xs, ys = x_all[pk], y_all[pk]
        name = "Anomaly score (peak of each slice)"
    else:
        xs, ys = x_all, y_all
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", name=name, line=dict(color=ACC, width=1.6)))
    hot = np.flatnonzero(ys > thr)
    if len(hot) > 400:
        hot = hot[np.linspace(0, len(hot) - 1, 400).astype(int)]
    if len(hot):
        fig.add_trace(go.Scatter(x=xs[hot], y=ys[hot], mode="markers", name="Critical", marker=dict(color=STATUS_COLORS["Critical"], size=6)))
    fig.add_hrect(y0=thr, y1=max(1.02, thr + 0.5), fillcolor=STATUS_COLORS["Critical"], opacity=.07, line_width=0)
    fig.add_hline(y=thr, line_dash="dash", line_color=THR_COLOR, annotation_text=f"Threshold ({thr:.2f})", annotation_position="top left")
    fig.update_xaxes(title="Window ID" if unique_x else "Window sequence (oldest to newest)")
    fig.update_yaxes(title="Anomaly score", range=[0, max(1.02, thr + 0.5)])
    return fig

def culprit_counts(): 
    alerts = df[df.status != "Normal"]
    vc = alerts.culprit_sensor.astype(str).value_counts()
    return vc[vc.index != "Unknown"]
 
STATUS_ORDER = [("Normal", "Healthy"), ("Warning", "Warning"), ("Critical", "Critical")]

def _slice_ids(k):
    k = max(2, min(k, total))
    return pd.cut(np.arange(total), bins=k, labels=False)

def fig_heatmap():
    if not sensors:
        return None
    z = ((df[sensors].astype(float) - df[sensors].median()) / df[sensors].std().replace(0, 1)).abs()
    g = _slice_ids(12)
    m = z.groupby(g).mean().T
    m = m.loc[m.max(axis=1).sort_values(ascending=False).head(8).index]
    fig = go.Figure(go.Heatmap(z=m.values, x=[f"Part {i + 1}" for i in range(m.shape[1])], y=[du.friendly(profile, c) for c in m.index],
                               colorscale=theme.scale(mode, profile=profile), xgap=3, ygap=3, colorbar=dict(thickness=12, outlinewidth=0, title="Deviation"),
                               hovertemplate="%{y}<br>%{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="", showspikes=False)
    fig.update_xaxes(title="Time (oldest to newest)", showspikes=False)
    return fig

GT_NAMES = ["gt", "ground_truth", "groundtruth", "label", "y_true", "actual", "target", "true_label"]
PRED_NAMES = ["prediction", "pred", "y_pred", "predicted", "predicted_label"]
POSITIVE_VALUES = {"1", "1.0", "true", "anomaly", "abnormal", "fault", "faulty", "yes", "positive", "tp", "fn"}

def _find_col(cols, names):
    low = {str(c).strip().lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None

def _to_binary(s):
    if pd.api.types.is_numeric_dtype(s):
        return (pd.to_numeric(s, errors="coerce").fillna(0) > 0).astype(int)
    return s.astype(str).str.strip().str.lower().isin(POSITIVE_VALUES).astype(int)

def _confusion_counts():
    base = df if is_diag else raw
    if base is not None:
        gt_col, pr_col = _find_col(base.columns, GT_NAMES), _find_col(base.columns, PRED_NAMES)
        if gt_col is not None and pr_col is not None:
            if pd.to_numeric(base[gt_col], errors="coerce").notna().sum() > 0 or not base[gt_col].dropna().empty:
                gt, pr = _to_binary(base[gt_col]), _to_binary(base[pr_col])
                tn = int(((gt == 0) & (pr == 0)).sum())
                fp = int(((gt == 0) & (pr == 1)).sum())
                fn = int(((gt == 1) & (pr == 0)).sum())
                tp = int(((gt == 1) & (pr == 1)).sum())
                return tn, fp, fn, tp

    metrics_path = os.path.join(results_loader.results_dir(), "metrics_summary.csv")
    if os.path.exists(metrics_path):
        _mdf = pd.read_csv(metrics_path)
        _match = _mdf[_mdf['dataset'].str.lower() == profile.lower()]
        if not _match.empty:
            try:
                return int(_match['tn'].iloc[0]), int(_match['fp'].iloc[0]), int(_match['fn'].iloc[0]), int(_match['tp'].iloc[0])
            except Exception:
                pass
    return None

def confusion_metrics():
    c = _confusion_counts()
    if c is None:
        return None
    tn, fp, fn, tp = c
    
    metrics_path = os.path.join(results_loader.results_dir(), "metrics_summary.csv")
    if os.path.exists(metrics_path):
        _mdf = pd.read_csv(metrics_path)
        _match = _mdf[_mdf['dataset'].str.lower() == profile.lower()]
        if not _match.empty and int(_match['tn'].iloc[0]) == tn:
            return {
                "Accuracy": float(_match['accuracy'].iloc[0]),
                "Precision": float(_match['precision'].iloc[0]),
                "Recall (sensitivity)": float(_match['recall'].iloc[0]),
                "F1 score": float(_match['f1'].iloc[0]),
                "AUC": float(_match['auc'].iloc[0])
            }

    div = lambda a, b: a / b if b else 0.0
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    mcc_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "Accuracy": div(tp + tn, tp + tn + fp + fn),
        "Precision": precision,
        "Recall (sensitivity)": recall,
        "Specificity": specificity,
        "F1 score": div(2 * precision * recall, precision + recall),
        "False alarm rate (FPR)": div(fp, fp + tn),
        "Miss rate (FNR)": div(fn, fn + tp),
        "Balanced accuracy": (recall + specificity) / 2,
        "MCC": div(tp * tn - fp * fn, mcc_den),
    }

def show_confusion_metrics():
    m = confusion_metrics()
    if m is None:
        return
    items = list(m.items())
    for i in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (name, val) in zip(cols, items[i:i + 3]):
            col.metric(name, f"{val:.3f}" if name == "MCC" else f"{val * 100:.1f}%")

def fig_confusion():
    c = _confusion_counts()
    if c is None:
        return None
    tn, fp, fn, tp = c
    
    fig = go.Figure(go.Heatmap(
        z=[[tn, fp], [fn, tp]], x=["Predicted normal", "Predicted anomaly"], y=["Actually normal", "Actually anomaly"],
        xgap=4, ygap=4, showscale=False,
        colorscale=theme.scale(mode, profile=profile)))
    
    max_val = max(tn, fp, fn, tp, 1)
    c_tn = "white" if tn > max_val * 0.5 else "black"
    c_fp = "white" if fp > max_val * 0.5 else "black"
    c_fn = "white" if fn > max_val * 0.5 else "black"
    c_tp = "white" if tp > max_val * 0.5 else "black"
    
    fig.add_annotation(x="Predicted normal", y="Actually normal", text=f"TN<br>{tn}", showarrow=False, font=dict(size=18, color=c_tn))
    fig.add_annotation(x="Predicted anomaly", y="Actually normal", text=f"FP<br>{fp}", showarrow=False, font=dict(size=18, color=c_fp))
    fig.add_annotation(x="Predicted normal", y="Actually anomaly", text=f"FN<br>{fn}", showarrow=False, font=dict(size=18, color=c_fn))
    fig.add_annotation(x="Predicted anomaly", y="Actually anomaly", text=f"TP<br>{tp}", showarrow=False, font=dict(size=18, color=c_tp))
    
    fig.update_yaxes(autorange="reversed", title="", showspikes=False)
    fig.update_xaxes(title="", showspikes=False)
    return fig

def fig_roc():
    gt_col = _find_col(df.columns, GT_NAMES)
    
     
    if gt_col is not None and "reconstruction_error" in df.columns:
        d = pd.DataFrame({"gt": df[gt_col], "score": pd.to_numeric(df["reconstruction_error"], errors="coerce")}).dropna()
        y = _to_binary(d["gt"])
        pos = int(y.sum())
        neg = len(y) - pos
        
        if pos > 0 and neg > 0:
            t = pd.DataFrame({"score": d["score"], "tp": y, "fp": 1 - y}).groupby("score")[["tp", "fp"]].sum().sort_index(ascending=False)
            tpr = np.r_[0.0, t["tp"].cumsum().to_numpy() / pos]
            fpr = np.r_[0.0, t["fp"].cumsum().to_numpy() / neg]
            auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
            fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC = {auc:.3f})", line=dict(color=ACC, width=2.4)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=THR_COLOR, dash="dash")))
            fig.update_xaxes(title="False positive rate", range=[0, 1])
            fig.update_yaxes(title="True positive rate", range=[0, 1.02])
            return fig

     
    metrics_path = os.path.join(results_loader.results_dir(), "metrics_summary.csv")
    if os.path.exists(metrics_path):
        _mdf = pd.read_csv(metrics_path)
        _match = _mdf[_mdf['dataset'].str.lower() == profile.lower()]
        if not _match.empty:
            try:
                auc_val = float(_match['auc'].iloc[0])
                tp = float(_match['tp'].iloc[0])
                fp = float(_match['fp'].iloc[0])
                fn = float(_match['fn'].iloc[0])
                tn = float(_match['tn'].iloc[0])
                
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                
                
                x_vals = [0, fpr, 1]
                y_vals = [0, tpr, 1]
                
                fig = go.Figure(go.Scatter(x=x_vals, y=y_vals, mode="lines+markers", name=f"Model (AUC = {auc_val:.3f})", line=dict(color=ACC, width=2.4), marker=dict(size=10)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=THR_COLOR, dash="dash")))
                fig.update_xaxes(title="False positive rate", range=[0, 1])
                fig.update_yaxes(title="True positive rate", range=[0, 1.02])
                return fig
            except Exception:
                pass
    return None

    metrics_path = os.path.join(results_loader.results_dir(), "metrics_summary.csv")
    if os.path.exists(metrics_path):
        _mdf = pd.read_csv(metrics_path)
        _match = _mdf[_mdf['dataset'].str.lower() == profile.lower()]
        if not _match.empty and 'auc' in _match.columns:
            auc_val = _match['auc'].iloc[0]
            fig = go.Figure()
            fig.add_annotation(text=f"AUC Score: {auc_val:.3f}<br><span style='font-size:14px'>(Calculated from pipeline metrics)</span>", 
                               x=0.5, y=0.5, showarrow=False, font=dict(size=24, color=ACC))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig
    return None
    
    d = pd.DataFrame({"gt": df[gt_col], "score": pd.to_numeric(df["reconstruction_error"], errors="coerce")}).dropna()
    y = _to_binary(d["gt"])
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    t = pd.DataFrame({"score": d["score"], "tp": y, "fp": 1 - y}).groupby("score")[["tp", "fp"]].sum().sort_index(ascending=False)
    tpr = np.r_[0.0, t["tp"].cumsum().to_numpy() / pos]
    fpr = np.r_[0.0, t["fp"].cumsum().to_numpy() / neg]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC = {auc:.3f})", line=dict(color=ACC, width=2.4)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=THR_COLOR, dash="dash")))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return fig

def fig_key_scatter():
    if not sensors:
        return None
    cor = df[sensors].corrwith(df.anomaly_score).abs().fillna(0)
    if cor.empty or cor.max() <= 0:
        return None
    c = cor.idxmax()
    d = df.iloc[:: max(1, total // 1500)]
    fig = go.Figure(go.Scatter(x=d[c], y=d.anomaly_score, mode="markers", name="Window",
                               marker=dict(size=6, opacity=.7, color=d.anomaly_score, colorscale=theme.scale(mode, profile=profile), cmin=-.35, cmax=1,
                                           colorbar=dict(thickness=10, outlinewidth=0, title="Score"))))
    fig.add_hline(y=thr, line_dash="dash", line_color=THR_COLOR)
    fig.update_xaxes(title=du.friendly(profile, c), showspikes=False)
    fig.update_yaxes(title="Anomaly score")
    return fig

def fig_box_status():
    fig = go.Figure()
    for key, label in STATUS_ORDER:
        s = df.loc[df.status == key, "anomaly_score"]
        if len(s) > 4000:
            s = s.sample(4000, random_state=0)
        if len(s) >= 3:
            fig.add_trace(go.Box(y=s, name=label, marker_color=STATUS_COLORS[label], line=dict(color=STATUS_COLORS[label]), boxmean=True, boxpoints="outliers"))
    if not fig.data:
        return None
    fig.update_xaxes(title="", showspikes=False)
    fig.update_yaxes(title="Anomaly score")
    return fig

def fig_hist_score():
    counts, edges = np.histogram(df.anomaly_score.to_numpy(dtype="float64"), bins=40)
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges) * .96, marker=dict(color=ACC, line_width=0),
                           hovertemplate="score %{x:.2f}<br>%{y:,} windows<extra></extra>"))
    fig.add_vline(x=thr, line_dash="dash", line_color=THR_COLOR)
    fig.update_xaxes(title="Anomaly score", showspikes=False)
    fig.update_yaxes(title="Windows")
    return fig

def fig_stacked_period(n=10):
    t = status_bins(n)
    fig = go.Figure()
    for col, name in STATUS_ORDER:
        fig.add_trace(go.Bar(x=[f"Part {i + 1}" for i in range(len(t))], y=t[col], name=name,
                             marker_color=STATUS_COLORS[name], marker_line_width=0))
    fig.update_layout(barmode="stack", bargap=.2)
    fig.update_xaxes(title="Time (oldest to newest)", showspikes=False)
    fig.update_yaxes(title="Windows")
    return fig

st.markdown("""<style>
.insight{padding:18px 20px;border:1px solid var(--border);border-left:5px solid var(--accent);border-radius:var(--radius-md);background:var(--glass);height:100%}
.insight h4{margin:0 0 8px;font-size:1.02rem;color:var(--text)!important}
.insight p,.insight li{color:var(--text)!important;font-size:.9rem;line-height:1.65}
.insight ul{margin:6px 0 12px 18px;padding:0}
.insight .why{margin-top:10px;padding-top:10px;border-top:1px dashed var(--border);color:var(--muted)!important}
</style>""", unsafe_allow_html=True)

def _fmt_minutes(m):
    m = float(m)
    if m >= 2880:
        return f"{m / 1440:.1f} days"
    if m >= 120:
        return f"{m / 60:.1f} hours"
    return f"{m:.0f} min"

def _when(i):
    r = df.iloc[int(i)]
    out = f"window {int(r['window_id'])}"
    _tc = _ts_col()
    if _tc:
        try:
            out += f" ({pd.to_datetime(r[_tc]):%d %b %Y, %H:%M})"
        except Exception:
            pass
    return out

def _card(title, bullets, why):
    li = "".join(f"<li>{b}</li>" for b in bullets)
    return f'<div class="insight"><h4>{html.escape(title)}</h4><ul>{li}</ul><p class="why"><b>Why it matters:</b> {why}</p></div>'

def insight_anomaly():
    alert = (df.status != "Normal").values
    n_alert = int(alert.sum())
    crit_idx = np.flatnonzero(df.status.values == "Critical")
    peak_i = int(df.anomaly_score.values.argmax())
    run = best = 0
    for v in alert:
        run = run + 1 if v else 0
        best = max(best, run)
    k = max(1, total // 3)
    a_first, a_last = alert[:k].mean() * 100, alert[-k:].mean() * 100
    b = [f"The file has <b>{total:,}</b> windows; <b>{n_alert:,}</b> ({n_alert / total * 100:.1f}%) crossed into warning or critical, <b>{n_crit:,}</b> of them critical (score above {thr:.2f})."]
    if len(crit_idx):
        b.append(f"The first critical window is <b>{_when(crit_idx[0])}</b>; the highest score is <b>{df.anomaly_score.iloc[peak_i]:.2f}</b> at <b>{_when(peak_i)}</b>.")
    else:
        b.append(f"No window is critical. The highest score is <b>{df.anomaly_score.iloc[peak_i]:.2f}</b> at <b>{_when(peak_i)}</b>.")
    if a_last > a_first * 1.5 + 2:
        trend = f"Alerts are <b>increasing</b>: {a_first:.0f}% of the first third of the file versus {a_last:.0f}% of the last third."
    elif a_first > a_last * 1.5 + 2:
        trend = f"Alerts are <b>decreasing</b>: {a_first:.0f}% in the first third of the file versus {a_last:.0f}% in the last third."
    else:
        trend = f"Alert rate is <b>steady</b> ({a_first:.0f}% in the first third, {a_last:.0f}% in the last third)."
    b.append(trend)
    b.append(f"The longest unbroken stretch of alert windows is <b>{best}</b> in a row.")
    if best >= 5:
        why = "Long unbroken stretches point to progressive degradation or a sustained operating change, so look at the sensors in the next chart for a drifting component."
    elif n_alert:
        why = "Alerts come as short, isolated spikes. That pattern is typical of transient events or sensor noise, so confirm each spike against raw sensor values before acting."
    else:
        why = "A flat, low score means the model sees behaviour consistent with its normal baseline."
    return _card("What this shows", b, why)

def _drift_parts():
    z = ((df[sensors].astype(float) - df[sensors].median()) / df[sensors].std().replace(0, 1)).abs()
    kk = max(2, min(12, total))
    g = pd.cut(np.arange(total), bins=kk, labels=False)
    m = z.groupby(g).mean().T
    return m

def insight_sensors():
    if not sensors:
        return None
    m = _drift_parts()
    names = lambda c: html.escape(du.friendly(profile, c))
    b = []
    vc = culprit_counts()
    if not vc.empty:
        top = vc.head(3)
        share = top.iloc[0] / vc.sum() * 100
        rest = ", ".join(f"<b>{names(n)}</b>" for n in top.index[1:])
        b.append(f"<b>{names(top.index[0])}</b> is the root-cause sensor in <b>{share:.0f}%</b> of alert windows" + (f", followed by {rest}." if rest else "."))
    else:
        share = 0
    s_max = m.max(axis=1).idxmax()
    k_max = int(m.loc[s_max].values.argmax())
    b.append(f"<b>{names(s_max)}</b> drifts furthest from its normal level, peaking in part <b>{k_max + 1} of {m.shape[1]}</b> of the file (about {m.loc[s_max].max():.1f}x its usual variation).")
    cor = df[sensors].corrwith(df.anomaly_score).abs().fillna(0).sort_values(ascending=False)
    if len(cor) and cor.iloc[0] > 0:
        b.append(f"<b>{names(cor.index[0])}</b> follows the anomaly score most closely (|r| = {cor.iloc[0]:.2f}), which makes it the best first signal to monitor or model.")
    if share >= 50:
        why = "One sensor dominates, which usually means a local fault in one component (or that sensor itself). Inspect it first."
    elif share:
        why = "Several sensors share the blame, which suggests system-wide degradation or a change in operating conditions rather than a single failing part."
    else:
        why = "No single sensor stands out, so compare the darkest cells of the chart against the time of the alerts."
    return _card("What this shows", b, why)

def engineer_insights():
    st.caption("The two key charts for this file. The text next to each one is generated from your data.")
    st.markdown(theme.legend(thr, mode, profile, colors=LEGEND_COLORS), unsafe_allow_html=True)
    blocks = [
        ("1 - WHEN THE MACHINE BEHAVES ABNORMALLY", lambda: fig_timeline(), "k_timeline", "Anomaly score of every window", 400, "top", True, insight_anomaly),
        ("2 - WHICH SENSORS DRIFT, AND WHEN", lambda: fig_heatmap(), "k_heatmap", "Sensor drift from normal over time", 420, None, False, insight_sensors),
    ]
    for title, make, key, ctitle, height, legend, unified, text_fn in blocks:
        st.markdown(theme.section(title), unsafe_allow_html=True)
        fig, card = make(), text_fn()
        if fig is None or card is None:
            st.markdown("<div style='background-color: #2E2E2E; color: #FFFFFF; padding: 15px; border-radius: 8px; border-left: 6px solid #FFA500; margin-bottom: 10px;'>This chart needs numeric sensor columns, which were not found in this file.</div>", unsafe_allow_html=True)
            continue
        c1, c2 = st.columns([1.7, 1], gap="large")
        with c1:
            show(fig, key, ctitle, height, legend=legend, unified=unified)
        with c2:
            st.markdown(card, unsafe_allow_html=True)

def chart_cell(number, title, fig, key, note, missing, height=400, legend="top", unified=False):
    st.markdown(theme.section(f"{number} - {title.upper()}"), unsafe_allow_html=True)
    if fig is None:
        st.markdown(f"<div style='background-color: #2E2E2E; color: #FFFFFF; padding: 15px; border-radius: 8px; border-left: 6px solid #FFA500; margin-bottom: 10px;'>{missing}</div>", unsafe_allow_html=True)
        return
    st.markdown(f'<div class="gal-note">{html.escape(note)}</div>', unsafe_allow_html=True)
    show(fig, key, None, height, legend=legend, unified=unified)

if is_stake:
    st.markdown('<div class="workspace-heading"><div class="workspace-eyebrow">ENGINEER &amp; SCIENTIST WORKSPACE</div><h2>Machine Health Overview</h2><p>Equipment health charts and maintenance priorities, explored in detail for engineers and scientists.</p></div>', unsafe_allow_html=True)
    recent = df.tail(max(5, total // 20))
    rate = (recent.status == "Critical").mean()
    if rate >= .3:
        label, col = "Action needed", "bad"
        msg = "Several of the latest readings are far from normal. Maintenance should inspect soon."
    elif (recent.status != "Normal").any():
        label, col = "Keep watching", "warn"
        msg = "A few recent readings look unusual. No emergency, but monitoring is recommended."
    else:
        label, col = "All good", "ok"
        msg = "Recent readings look normal. No action is needed right now."
    st.markdown(f'<div class="banner" style="--c:var(--{col})"><div class="t"><span class="dot"></span>{label}</div><div>{msg}</div></div>', unsafe_allow_html=True)
    st.markdown(theme.legend(thr, mode, profile, colors=LEGEND_COLORS), unsafe_allow_html=True)
    _need_sensors = "This chart needs numeric sensor columns, which were not found in this file."
    chart_cell(1, "Anomaly score over time", fig_timeline(), "timeline",
               "The anomaly score of every window. When the line crosses the dashed threshold, the machine behaves abnormally.",
               "No anomaly scores were found.", height=420, legend="top", unified=True)
    chart_cell(2, "ROC curve", fig_roc(), "g_roc",
               "How well the reconstruction error separates real faults from normal windows. Closer to the top-left corner is better.",
               "Not available: this dataset has no ground-truth labels.", height=420, legend="top")
    c3a, c4a = st.columns(2, gap="large")
    with c3a:
        chart_cell(3, "Confusion matrix", fig_confusion(), "g_confusion",
                   "Compares the real labels in your file with the model's predictions: TN, FP, FN, TP.",
                   "Not available: this dataset has no ground-truth labels, so model accuracy cannot be measured.",
                   legend=None)
        show_confusion_metrics()
    with c4a:
        chart_cell(4, "Parts that raise the most alerts", fig_culprit_bar(), "top_parts",
                   "Longer bars are the sensors that were the root cause of more alert windows.",
                   "No single part stands out.", legend=None)
    chart_cell(5, "Sensor drift heatmap", fig_heatmap(), "g_heatmap",
               "One colour, light to strong: the stronger the cell, the further the sensor was from its normal level in that period.",
               _need_sensors, height=430, legend=None)
    c6a, c7a = st.columns(2, gap="large")
    with c6a:
        chart_cell(6, "Score vs the key sensor", fig_key_scatter(), "g_scatter",
                   "Every dot is a time window, plotted against the sensor that follows the score most closely.",
                   _need_sensors, legend=None)
    with c7a:
        chart_cell(7, "Score range for each status", fig_box_status(), "g_box_status",
                   "Middle line is the typical score, the box is where most windows sit, dots are unusual windows.",
                   "Not enough windows in each status to draw this chart.", legend=None)
    c8a, c9a = st.columns(2, gap="large")
    with c8a:
        chart_cell(8, "Status per period", fig_stacked_period(), "g_stack_period",
                   "Each column is one period of the file, split into healthy, warning and critical windows.",
                   "Not enough windows to split into periods.")
    with c9a:
        chart_cell(9, "Score distribution", fig_hist_score(), "g_hist",
                   "How often each score occurs. Windows to the right of the dashed line are critical.",
                   "No anomaly scores were found.", legend=None)
    st.markdown(theme.section("10 - DATA TABLE"), unsafe_allow_html=True)
    wide(st.dataframe, df)
    st.markdown(theme.section("WHAT TO DO"), unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Where to look first")
        vc = culprit_counts().head(3)
        if vc.empty:
            st.write("No single part stands out.")
        else:
            for name, cnt in vc.items():
                pct = cnt / vc.max() * 100
                st.markdown(f'**{html.escape(du.friendly(profile, name))}**  \n<div class="bar"><i style="width:{pct:.0f}%"></i></div><small>{cnt} alert windows</small>', unsafe_allow_html=True)
    with c4:
        st.subheader("Recommended action")
        if worst["status"] == "Normal":
            st.success("Nothing urgent. Keep normal monitoring.")
        else:
            sop_card(sop_for(worst), max_steps=3)

with st.expander("How to read this page"):
    st.markdown("<div style='background-color:#f0f0f0; color:black; padding:15px; border-radius:8px; border-left:6px solid #cccccc;'>The machine produces a score for every short time window. A score close to 0 is normal, while a score close to 1 indicates unusual behaviour. Health percentage is calculated as 100 minus the anomaly score. Red markers indicate windows where the score crossed the alert threshold.</div>", unsafe_allow_html=True)

if not is_stake:
    st.markdown('<div class="workspace-heading"><div class="workspace-eyebrow">TECHNICIAN WORKSPACE</div><h2>Key Insights &amp; Diagnostics</h2><p>The key charts for this file, each explained from your own data, followed by root-cause diagnosis, SOP and the data table.</p></div>', unsafe_allow_html=True)
    sel_id = worst["window_id"]
    t_key, t_diag, t_data = st.tabs(["Key insights", "Diagnosis & SOP", "Data"])
    with t_key:
        engineer_insights()
    row = df[df.window_id == sel_id].iloc[0]
    with t_diag:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Window", row["window_id"])
        c2.metric("Anomaly score", f"{row['anomaly_score']:.3f}")
        rul_hours = pd.to_numeric(pd.Series([row.get("estimated_rul_hours", np.nan)]), errors="coerce").iloc[0]
        c3.metric("Estimated RUL", f"{rul_hours:,.1f} hours" if pd.notna(rul_hours) else "Not available")
        root_sensor = row.get("culprit_1_sensor", row.get("culprit_sensor", pd.NA))
        root_sensor = str(root_sensor).strip() if pd.notna(root_sensor) else ""
        if root_sensor.lower() in {"", "nan", "none", "<na>"}:
            root_sensor = "Not identified"
        c4.metric("Root-cause sensor", root_sensor)
        if row["status"] == "Critical":
            st.markdown(f"<div style='background-color:#4a1515; color:white; padding:15px; border-radius:8px; border-left:6px solid #ff4b4b; font-weight:bold;'>CRITICAL: anomaly detected in window {sel_id}.</div>", unsafe_allow_html=True)
        elif row["status"] == "Warning":
            st.markdown(f"<div style='background-color:#4a3b15; color:white; padding:15px; border-radius:8px; border-left:6px solid #ffa500; font-weight:bold;'>Warning: unusual behaviour detected in window {sel_id}.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='background-color:#154a28; color:white; padding:15px; border-radius:8px; border-left:6px solid #00cc66; font-weight:bold;'>Normal model assessment for window {sel_id}.</div>", unsafe_allow_html=True)

        detected_scenario = row.get("detected_scenario", pd.NA)
        detected_scenario = str(detected_scenario).strip() if pd.notna(detected_scenario) else ""
        scenario_sensors = row.get("scenario_sensors", pd.NA)
        scenario_sensors = str(scenario_sensors).strip() if pd.notna(scenario_sensors) else ""
        if scenario_sensors and scenario_sensors.lower() not in {"none", "nan", "<na>"}:
            st.caption(f"Scenario sensors: `{scenario_sensors}`")

        st.markdown("### Anomaly Details")
        anomalies_df = df[df["status"].isin(["Critical", "Warning"])].copy()
        if anomalies_df.empty:
            st.caption("No critical or warning windows in this file.")
        else:
            _cols = ["window_id", _ts_col(), "anomaly_score", "culprit_sensor", "detected_scenario",
                     "scenario_sensors", "reference_ground_truth", "estimated_rul_hours"]
            _cols = [c for c in dict.fromkeys(_cols) if c and c in anomalies_df.columns]
            styled_anomalies = anomalies_df.sort_values("anomaly_score", ascending=False)[_cols].style.set_properties(**{'color': 'white', 'background-color': '#1E1E1E'})
            wide(st.dataframe, styled_anomalies)
        st.markdown("### Recommended Standard Operating Procedure")
        sop_card(sop_for(row))
        _scenario_for_sop = detected_scenario or str(row.get("detected_scenario", "Unknown"))
        _sensor_for_sop = root_sensor
        hits = top_sops(f"Scenario: {_scenario_for_sop} Culprit Sensor: {_sensor_for_sop}")

        for rank, s in enumerate(hits or [], 1):
            with st.expander(f"{rank}. {s.get('title')} (similarity {s.get('similarity_score', 0):.3f})"):
                st.write(s.get("description"))
                for i, step in enumerate(s.get("steps", []), 1):
                    st.markdown(f"{i}. {step}")
    with t_data:
       wide(st.dataframe, df)
       st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8"), "window_results.csv", "text/csv")
if is_stake:
    _ids = df.window_id.tolist()
    _default_idx = _ids.index(worst["window_id"]) if worst["window_id"] in _ids else len(_ids) - 1
else:
    sel_id = worst["window_id"]

logger = logging.getLogger("sentinel.alerts")

email_status = mailer.provider_status()
email_configured = bool(email_status.get("order"))

critical_windows = df[df.status.astype(str).str.title() == "Critical"].copy()
warning_windows = df[df.status.astype(str).str.title() == "Warning"].copy()
critical_count = int(len(critical_windows))
warning_count = int(len(warning_windows))
alert_summary = {"warning": warning_count, "critical": critical_count}

if critical_count:
    selected_alerts = critical_windows.sort_values("anomaly_score", ascending=False)
elif warning_count:
    selected_alerts = warning_windows.sort_values("anomaly_score", ascending=False)
else:
    selected_alerts = df.iloc[0:0].copy()
alert_kind = "Critical" if critical_count else ("Warning" if warning_count else None)

auto_rows = selected_alerts.head(10).to_dict("records")
auto_primary_row = auto_rows[0] if auto_rows else None

recipients_text = st.session_state.get("_alert_email", "").strip()
valid_recipients, invalid_recipients = (
    mailer.parse_recipients(recipients_text) if recipients_text else ([], [])
)
recipients_ok = bool(valid_recipients) and not invalid_recipients

try:
    _dataset_bytes = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype="uint64").tobytes()
except Exception:
    _dataset_bytes = df.to_csv(index=False).encode("utf-8", errors="replace")
_dataset_fingerprint = hashlib.sha256(_dataset_bytes).hexdigest()
_alert_identity = "|".join([
    recipients_text.lower(), str(profile), _dataset_fingerprint,
    str(warning_count), str(critical_count), str(alert_kind or "none"),
])
alert_sig = hashlib.sha256(_alert_identity.encode("utf-8")).hexdigest()

def send_automatic_alert(target_rows, primary_row):
    valid, invalid = mailer.parse_recipients(recipients_text)
    if invalid or not valid or not target_rows or primary_row is None:
        return False

    primary = dict(primary_row)
    sensor_name = du.friendly(profile, str(primary.get("culprit_sensor", "Unknown")))
    display_rows = []
    for _target_row in target_rows:
        _friendly_row = dict(_target_row)
        _friendly_row["culprit_sensor"] = du.friendly(
            profile, str(_friendly_row.get("culprit_sensor", "Unknown"))
        )
        display_rows.append(_friendly_row)

    message_text, message_html = mailer.build_message(
        info["label"], display_rows, sop_for(pd.Series(primary)), primary,
        theme.accents(profile, "light")[0],
        dataset_context=info.get("blurb", "Sensor-based equipment monitoring."),
        sensor_label=sensor_name,
        alert_summary=alert_summary,
        dashboard_url=mailer.get_dashboard_url(),
        dataset_profile=profile,
    )

    attachments = []
    fig_key = next((key for key in ("timeline", "k_timeline", "health") if key in FIGS), None)
    if fig_key and importlib.util.find_spec("kaleido"):
        try:
            attachments.append((
                f"{fig_key}.png",
                png_bytes(FIGS[fig_key], scale=2, width=1100, height=420),
            ))
        except Exception:
            pass

    subject = mailer.build_subject(primary, info["label"])
    try:
        ok, message = mailer.send_alert(valid, subject, message_text, message_html, attachments)
    except Exception as exc:
        logger.warning("Automatic alert failed: %s", exc)
        return False
    if ok:
        logger.info("Automatic %s alert accepted: %s", alert_kind, message)
        return True
    logger.warning("Automatic alert failed: %s", message)
    return False

if email_configured and recipients_ok and auto_rows:
    sent_signatures = st.session_state.get("_sent_alert_signatures", [])
    if alert_sig not in sent_signatures:
        failed_sig = st.session_state.get("_failed_alert_signature")
        failed_at = st.session_state.get("_failed_alert_at", 0)
        if not (failed_sig == alert_sig and time.time() - failed_at < 60):
            if send_automatic_alert(auto_rows, auto_primary_row):
                st.session_state["_sent_alert_signatures"] = (sent_signatures + [alert_sig])[-200:]
                st.session_state.pop("_failed_alert_signature", None)
                st.session_state.pop("_failed_alert_at", None)
            else:
                st.session_state["_failed_alert_signature"] = alert_sig
                st.session_state["_failed_alert_at"] = time.time()

st.markdown(theme.section("EXPORT"), unsafe_allow_html=True)
st.subheader("Export figures")
st.caption("Charts can also be downloaded as high-resolution PNG images using the camera icon in the chart toolbar.")
if importlib.util.find_spec("kaleido"):
    if st.button("Build ZIP with all figures (PNG)"):
        try:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                for name, fig in FIGS.items():
                    zf.writestr(f"{name}.png", png_bytes(fig, scale=3, width=1200))
            st.session_state["figs_zip"] = buf.getvalue()
        except Exception as exc:
            st.error(f"PNG export failed: {exc}")
    if st.session_state.get("figs_zip"):
        st.download_button("Download figures.zip", st.session_state["figs_zip"], "figures.zip", "application/zip")
else:
    st.markdown("<div style='background-color: #2E2E2E; color: #FFFFFF; padding: 15px; border-radius: 8px; border-left: 6px solid #FFA500; margin-bottom: 10px;'>Install kaleido (see requirements.txt) to export all figures at once as a ZIP.</div>", unsafe_allow_html=True)