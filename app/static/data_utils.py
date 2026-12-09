"""Dataset profiles, loading, scoring and SOP matching (no Streamlit dependency)."""
import math
import re

import numpy as np
import pandas as pd

MAX_WINDOWS = 5000          # big raw files are aggregated down to at most this many windows
ID_LIKE = {"window_id", "anomaly_score", "estimated_rul_minutes", "index", "id"}

PROFILES = {
    "metro": {
        "label": "Metro · Air Compressor",
        "blurb": "Air compressor (APU) of a metro train: pressure, valve and motor signals.",
        "sensors": ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"],
        "friendly": {
            "TP2": "Compressor outlet pressure", "TP3": "Pneumatic panel pressure",
            "H1": "Filter pressure drop", "DV_pressure": "Air-dryer release pressure",
            "Reservoirs": "Air reservoir pressure", "Oil_temperature": "Compressor oil temperature",
            "Motor_current": "Motor electrical load",
        },
    },
    "pump": {
        "label": "Water Pump",
        "blurb": "Industrial water pump monitored through its sensor array.",
        "sensors": [], "friendly": {},
    },
    "iot": {
        "label": "Hydroponics",
        "blurb": "Hydroponic farm: water, nutrient and climate sensors.",
        "sensors": [], "friendly": {
            "ph": "Water acidity (pH)", "ec": "Nutrient strength (EC)", "tds": "Dissolved solids (TDS)",
        },
    },
    "generic": {"label": "Generic sensor data", "blurb": "Unrecognised sensor dataset.", "sensors": [], "friendly": {}},
}
CHOICES = {"Auto-detect": None, "Metro (air compressor)": "metro", "Water pump": "pump", "Hydroponics": "iot"}


def friendly(profile: str, col: str) -> str:
    f = PROFILES.get(profile, PROFILES["generic"])["friendly"]
    return f.get(col) or f.get(str(col).lower()) or str(col)


# Words that tie a file to one kind of equipment. "strong" words count more than "weak" ones.
KEYWORDS = {
    "metro": {
        "strong": {"tp2", "tp3", "h1", "dv_pressure", "dv_eletric", "dv_electric", "motor_current", "compressor", "apu",
                   "metro", "metropt", "oil_temperature", "pneumatic", "dryer", "mpg", "lps", "caudal_impulses", "pressure_switch"},
        "weak": {"train", "reservoirs", "towers", "oil", "air", "comp", "rail", "subway"},
    },
    "pump": {
        "strong": {"pump", "impeller", "cavitation", "machine_status", "broken", "recovering", "bearing", "volute", "centrifugal"},
        "weak": {"seal", "vibration", "flow", "discharge", "suction", "motor", "water"},
    },
    "iot": {
        "strong": {"ph", "ec", "tds", "hydroponic", "hydroponics", "hydroponically", "nutrient", "nutrients", "greenhouse", "iot",
                   "humidity", "moisture", "co2", "ppm", "water_level", "water_temp", "air_temp", "lettuce", "irrigation",
                   "fertigation", "nft", "lux"},
        "weak": {"plant", "plants", "crop", "farm", "grow", "light", "soil", "leaf", "tank", "reservoir", "temperature"},
    },
}
_COMPOUND = ("dv_pressure", "motor_current", "oil_temperature", "machine_status", "water_level", "water_temp", "air_temp", "pressure_switch")


def _text_blob(df: pd.DataFrame, filename: str = "") -> str:
    """Everything in a file that can say what it is about: its name, column names and (sampled) text values."""
    if df is None:
        return str(filename or "")
    parts = [str(filename), " ".join(str(c) for c in df.columns)]
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])][:15]
    for c in text_cols:
        parts.append(" ".join(df[c].dropna().astype(str).head(300).tolist())[:4000])
    return " ".join(parts).lower()


def profile_scores(df: pd.DataFrame, filename: str = "") -> dict:
    blob = _text_blob(df, filename)
    cols = {str(c).lower() for c in df.columns}
    tokens = {t for t in re.split(r"[^a-z0-9]+", blob) if t}
    scores = {}
    for prof, kw in KEYWORDS.items():
        s = 0
        for w in kw["strong"]:
            if (w in tokens) or ("_" in w and w in blob):
                s += 3
        for w in kw["weak"]:
            if w in tokens:
                s += 1
        scores[prof] = s
    # structural hints: well-known column layouts
    if len({"tp2", "tp3", "h1", "dv_pressure", "motor_current"} & cols) >= 3:
        scores["metro"] += 12
    if sum(c.startswith("sensor_") for c in cols) >= 5 or "machine_status" in cols:
        scores["pump"] += 12
    if re.search(r"sensor_\d+", blob):
        scores["pump"] += 4          # e.g. a diagnosis / SOP file that mentions sensor_04
    return scores


def detect_profile(df: pd.DataFrame, filename: str = "") -> str:
    """Works for ANY file about a system (sensor data, diagnosis, SOP, RUL ...): column names, file name and the
    text inside the file are all used, so every file that belongs to the IoT / pump / metro system lands on that dashboard."""
    scores = profile_scores(df, filename)
    best = max(scores, key=lambda k: (scores[k], k == "metro", k == "pump"))
    return best if scores[best] >= 3 else "generic"


def get_sensor_cols(df: pd.DataFrame, profile: str):
    lower = {str(c).lower(): c for c in df.columns}
    if profile == "metro":
        cols = [lower[s.lower()] for s in PROFILES["metro"]["sensors"] if s.lower() in lower]
        if cols:
            return cols
    num = [c for c in df.select_dtypes("number").columns
           if str(c).lower() not in ID_LIKE and not str(c).lower().startswith("unnamed")]
    if profile == "pump":
        s = [c for c in num if str(c).lower().startswith("sensor_")]
        num = s or num
    num = [c for c in num if df[c].nunique(dropna=True) > 1]
    return num[:20]


# ------------------------------------------------------- model diagnosis files
DIAG_REQUIRED = {"reconstruction_error", "prediction"}
DIAG_THR = 0.70      # the dashboard's fixed alert threshold; the model's own threshold is mapped onto it


def is_diagnosis(df: pd.DataFrame) -> bool:
    """True for the model's output file (one row per window with reconstruction_error, prediction, culprit_*...)."""
    cols = {str(c).strip().lower() for c in df.columns}
    return DIAG_REQUIRED <= cols


def from_diagnosis(raw: pd.DataFrame, profile: str, thr: float = DIAG_THR):
    """Turn a model diagnosis file into the frame the dashboard expects, WITHOUT re-aggregating or re-scoring it.

    Returns (df, notes, sensors).
      * anomaly_score  : reconstruction_error rescaled so the model's own threshold lands exactly on `thr`
                         (error <= threshold -> 0..thr, error > threshold -> thr..1), hence score > thr  <=>  prediction == 1.
      * culprit_sensor : culprit_1_sensor from the file ("Unknown" for windows without one).
      * sensors        : one column per culprit sensor holding its reconstruction error where it was a top-3 culprit
                         (0 elsewhere), used by the drift heatmap and the sensor insights.
    """
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    notes = ["Model diagnosis file detected: predictions, thresholds and culprit sensors are used exactly as provided."]
    if "window_id" not in d.columns:
        d.insert(0, "window_id", d["window_id_start"] if "window_id_start" in d.columns else np.arange(len(d)))
    if "timestamp" not in d.columns and "timestamp_start" in d.columns:
        d["timestamp"] = pd.to_datetime(d["timestamp_start"], errors="coerce")

    err = pd.to_numeric(d["reconstruction_error"], errors="coerce").fillna(0).clip(lower=0)
    pred = pd.to_numeric(d["prediction"], errors="coerce").fillna(0) > 0
    if "threshold" in d.columns and pd.to_numeric(d["threshold"], errors="coerce").notna().any():
        model_thr = pd.to_numeric(d["threshold"], errors="coerce").ffill().bfill()
    else:
        pos = err[pred]
        model_thr = pd.Series(pos.min() if len(pos) else err.quantile(0.99), index=d.index)
    model_thr = model_thr.where(model_thr > 0, np.nan).fillna(err.max() if err.max() > 0 else 1.0)
    r = (err / model_thr).to_numpy(dtype="float64")
    d["anomaly_score"] = np.clip(np.where(r <= 1, thr * r, thr + (1 - thr) * (1 - np.exp(-(r - 1) / 5))), 0, 1)

    if "culprit_1_sensor" in d.columns:
        d["culprit_sensor"] = d["culprit_1_sensor"].fillna("Unknown").astype(str)
    else:
        d["culprit_sensor"] = "Unknown"

    contrib = {}
    for k in (1, 2, 3):
        sc, ec = f"culprit_{k}_sensor", f"culprit_{k}_error"
        if sc in d.columns and ec in d.columns:
            e = pd.to_numeric(d[ec], errors="coerce").fillna(0)
            for name in d[sc].dropna().astype(str).unique():
                contrib[name] = contrib.get(name, 0) + e.where(d[sc].astype(str) == name, 0)
    sensors = []
    for name in sorted(contrib, key=lambda n: -float(contrib[n].sum())):
        col = name if name not in d.columns else f"{name} (error)"
        d[col] = contrib[name].astype("float32")
        sensors.append(col)

    if "estimated_rul_minutes" not in d.columns:
        d["estimated_rul_minutes"] = np.nan
    return d, notes, sensors


# ---------------------------------------------------------------- loading
def read_big_csv(file, max_windows=MAX_WINDOWS, chunk_rows=250_000):
    """Read a (possibly ~1 GB) CSV. Raw files without window_id are averaged into <= max_windows windows,
    chunk by chunk, so memory stays small. Model diagnosis files are one row per window already, so they are
    returned untouched (averaging them would blur the gt / prediction labels)."""
    file.seek(0)
    head = pd.read_csv(file, nrows=5)
    file.seek(0)
    if is_diagnosis(head):
        full = pd.read_csv(file, low_memory=False)
        return full.loc[:, ~full.columns.astype(str).str.startswith("Unnamed")]
    file.seek(0)
    n_lines, tail = 0, b""
    while True:                      # count newlines in 32 MB blocks (fast even for multi-GB files)
        block = file.read(32 * 1024 * 1024)
        if not block:
            break
        n_lines += block.count(b"\n")
        tail = block[-1:]
    if tail and tail != b"\n":
        n_lines += 1                 # last line without trailing newline
    n_rows = max(n_lines - 1, 1)
    file.seek(0)
    size = max(1, math.ceil(n_rows / max_windows))
    parts, offset, windowed = [], 0, False
    for ch in pd.read_csv(file, chunksize=chunk_rows, low_memory=False):
        ch = ch.loc[:, ~ch.columns.astype(str).str.startswith("Unnamed")]
        if "window_id" in ch.columns:
            windowed = True
            parts.append(ch)
            continue
        ch = ch.copy()
        ch["window_id"] = (offset + np.arange(len(ch))) // size
        offset += len(ch)
        num = ch.select_dtypes("number").columns.difference(["window_id"])
        agg = {c: "mean" for c in num}
        agg.update({c: "last" for c in ch.columns if c not in num and c != "window_id"})
        parts.append(ch.groupby("window_id", as_index=False).agg(agg))
    df = pd.concat(parts, ignore_index=True)
    if not windowed:  # a window may straddle two chunks -> merge the partial rows
        num = df.select_dtypes("number").columns.difference(["window_id"])
        agg = {c: "mean" for c in num}
        agg.update({c: "last" for c in df.columns if c not in num and c != "window_id"})
        df = df.groupby("window_id", as_index=False).agg(agg)
    num_cols = df.select_dtypes("float64").columns
    df[num_cols] = df[num_cols].astype("float32")
    return df


# ---------------------------------------------------------------- scoring
def _robust_scores(df, sensors):
    X = df[sensors].astype("float64")
    med = X.median()
    mad = (X - med).abs().median() * 1.4826
    std = X.std()
    scale = mad.copy()
    scale[scale < 1e-9] = std[scale < 1e-9]
    scale[scale < 1e-9] = 1.0
    z = ((X - med) / scale).abs().fillna(0)
    return 1 - np.exp(-z.max(axis=1) / 4), z.idxmax(axis=1)


def prepare(raw: pd.DataFrame, profile: str):
    """Return (df, notes). Adds window_id / anomaly_score / culprit_sensor / RUL when they are missing."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    notes = []
    if "window_id" not in df.columns:
        df.insert(0, "window_id", np.arange(len(df)))
    if "status" in df.columns:
        df = df.rename(columns={"status": "status_source"})
    sensors = get_sensor_cols(df, profile)
    if sensors:
        score, culprit = _robust_scores(df, sensors)
    else:
        score, culprit = pd.Series(0.1, index=df.index), pd.Series("Unknown", index=df.index)
    if "anomaly_score" not in df.columns:
        df["anomaly_score"] = score.clip(0, 1)
        notes.append("No `anomaly_score` column found, so a statistical fallback score (robust z-score over the "
                     "sensors) was used. Upload the CSV that holds your model's scores to use them instead.")
    else:
        s = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0)
        if s.min() < 0 or s.max() > 1:
            rng = (s.max() - s.min()) or 1.0
            s = (s - s.min()) / rng
            notes.append("`anomaly_score` was outside 0-1 and has been min-max scaled.")
        df["anomaly_score"] = s
    if "culprit_sensor" not in df.columns:
        df["culprit_sensor"] = culprit
    if "estimated_rul_minutes" not in df.columns:
        df["estimated_rul_minutes"] = (1440 * (1 - df["anomaly_score"])).clip(lower=10).astype(int)
    return df, notes


def add_status(df: pd.DataFrame, thr: float, sop_scenarios=()):
    d = df.copy()
    s = d["anomaly_score"]
    d["status"] = np.where(s > thr, "Critical", np.where(s >= thr * 0.7, "Warning", "Normal"))
    if "detected_scenario" not in d.columns:
        known = set(sop_scenarios)
        out = []
        for st_, c in zip(d["status"], d["culprit_sensor"]):
            if st_ == "Normal":
                out.append("normal")
                continue
            cand = f"{c}_anomaly_{'critical' if st_ == 'Critical' else 'warning'}"
            out.append(cand if cand in known else "general_critical_anomaly")
        d["detected_scenario"] = out
    return d


def recommend_sop(scenario, culprit, sop_list):
    """Exact scenario+sensor match, then sensor, then scenario, then a normal/general SOP."""
    if not sop_list:
        return {"title": "Default Emergency Protocol", "description": "No knowledge base loaded.",
                "steps": ["Halt system", "Inspect manually"]}
    sc, cu = str(scenario).lower(), str(culprit).lower()
    for pred in (lambda i: str(i.get("scenario", "")).lower() == sc and str(i.get("culprit_sensor", "")).lower() == cu,
                 lambda i: str(i.get("culprit_sensor", "")).lower() == cu and cu not in ("", "none", "unknown"),
                 lambda i: str(i.get("scenario", "")).lower() == sc,
                 lambda i: "normal" in str(i.get("scenario", "")).lower() or "general" in str(i.get("id", "")).lower()):
        for item in sop_list:
            if pred(item):
                return item
    return sop_list[0]


# ------------------------------------------------------------------- demo
def make_demo(profile: str, n=600, seed=7):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-01-01", periods=n, freq="5min")
    if profile == "pump":
        cols = {f"sensor_{i:02d}": rng.normal(50 + i * 3, 1.5, n) for i in range(8)}
    elif profile == "iot":
        cols = {"ph": rng.normal(6.2, .08, n), "ec": rng.normal(1.8, .06, n),
                "water_temp": rng.normal(21, .4, n), "humidity": rng.normal(62, 2, n), "light": rng.normal(480, 15, n)}
    else:
        cols = {"TP2": rng.normal(8.5, .15, n), "TP3": rng.normal(9.2, .15, n), "H1": rng.normal(9.1, .15, n),
                "DV_pressure": rng.normal(0.1, .05, n), "Motor_current": rng.normal(4.0, .2, n)}
    df = pd.DataFrame(cols)
    keys = list(cols)
    idx = np.arange(n)
    df[keys[0]] += 2.4 * np.clip((idx - 380) / 70, 0, 1) * (idx < 450)
    df.loc[[120, 121, 310, 470, 471, 472], keys[-1]] += rng.uniform(2, 3.2, 6) * df[keys[-1]].std() * 4
    df.loc[540:565, keys[1]] += 1.6
    df.insert(0, "window_id", np.arange(n))
    df.insert(1, "timestamp", t)
    return df
