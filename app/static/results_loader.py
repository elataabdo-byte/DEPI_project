"""Real pipeline results for the dashboard: the model diagnosis + the RUL predictions.

The diagnosis file has one row per window. The RUL file has one row per anomaly *cluster*
(a run of consecutive anomalous windows) with `detection_time` and `predicted_ttf_hours`.
`attach_rul` links every cluster to its run of windows and adds, per window:
    estimated_rul_minutes  predicted time-to-failure at detection, in minutes (NaN = no RUL)
    rul_status             "Degrading" / "Not Degrading" (NaN for healthy windows)
    rul_cluster_id         cluster id from the RUL file
Nothing is estimated here: windows without a pipeline RUL stay empty.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import data_utils as du

DIAG_COLS = {"reconstruction_error", "prediction"}
RUL_COLS = {"detection_time", "predicted_ttf_hours"}
_EXTS = (".csv", ".xlsx", ".xls")


# ------------------------------------------------------------------ reading
def read_table(src, name=None):
    """Read a CSV or Excel file from a path or an uploaded file object."""
    name = str(name or getattr(src, "name", src) or "").lower()
    if hasattr(src, "seek"):
        src.seek(0)
    if name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(src)
        except Exception:                       # an ".xls" that is really a CSV
            if hasattr(src, "seek"):
                src.seek(0)
    return pd.read_csv(src, low_memory=False)


def _cols(df):
    return {str(c).strip().lower() for c in df.columns}


def is_rul_table(df):
    return RUL_COLS <= _cols(df)


# ------------------------------------------------------------------ RUL -> windows
def attach_rul(diag, rul):
    """Return (diagnosis with RUL columns, note)."""
    d = diag.copy()
    d.columns = [str(c).strip() for c in d.columns]
    r = rul.copy()
    r.columns = [str(c).strip().lower() for c in r.columns]

    t0 = pd.to_datetime(d["timestamp_start"], errors="coerce")
    order = np.argsort(t0.values, kind="stable")
    t0s = t0.values[order]
    gaps = np.diff(t0s).astype("timedelta64[s]").astype(float)
    stride = float(np.nanmedian(gaps)) if len(gaps) else 300.0
    if "timestamp_end" in d.columns:
        t1s = pd.to_datetime(d["timestamp_end"], errors="coerce").values[order]
    else:
        t1s = t0s + np.timedelta64(int(stride), "s")

    pred = pd.to_numeric(d["prediction"], errors="coerce").fillna(0).values[order] > 0
    seg = d["segment"].values[order] if "segment" in d.columns else np.zeros(len(d))
    same_seg = np.r_[False, seg[1:] == seg[:-1]]
    gap = np.r_[np.inf, gaps]
    # a run = consecutive anomalous windows (same segment, next window one stride later)
    cont = pred & np.r_[False, pred[:-1]] & (gap <= 1.5 * stride) & same_seg
    run = np.where(pred, np.cumsum(pred & ~cont), 0)

    P = np.flatnonzero(pred)
    s, e = t0s[P], t1s[P]
    det = pd.to_datetime(r["detection_time"], errors="coerce").values
    j = np.searchsorted(s, det, side="right") - 1
    inside = (j >= 0) & (det <= e[np.clip(j, 0, None)]) if len(P) else np.zeros(len(det), bool)

    ttf = pd.to_numeric(r["predicted_ttf_hours"], errors="coerce").values
    status = r["status"].astype(str).values if "status" in r.columns else np.array([""] * len(r))
    cid = r["cluster_id"].values if "cluster_id" in r.columns else np.arange(len(r))
    by_run, dup = {}, 0
    for k in np.argsort(det, kind="stable"):
        if not inside[k]:
            continue
        rn = run[P[j[k]]]
        if rn in by_run:
            dup += 1                              # two clusters in one run: keep the first
            continue
        by_run[rn] = (ttf[k], status[k], cid[k])

    out_rul_hours = np.full(len(d), np.nan)
    out_status = np.full(len(d), None, dtype=object)
    out_cid = np.full(len(d), np.nan)
    for pos in P:
        hit = by_run.get(run[pos])
        if hit is not None:
            out_rul_hours[pos] = hit[0]           # direct value from predicted_ttf_hours
            out_status[pos] = hit[1]
            out_cid[pos] = hit[2]

    inv = np.empty(len(d), dtype=int)
    inv[order] = np.arange(len(d))                # back to the original row order
    d["estimated_rul_hours"] = out_rul_hours[inv]
    d["estimated_rul_minutes"] = out_rul_hours[inv] * 60.0  # retained for existing email/report consumers
    d["rul_status"] = out_status[inv]
    d["rul_cluster_id"] = out_cid[inv]

    n_clusters, n_match = len(r), int(inside.sum()) - dup
    n_pred = int(sum(1 for v in by_run.values() if not np.isnan(v[0])))
    n_win = int(np.isfinite(out_rul_hours).sum())
    note = (f"Real RUL from the pipeline: {n_match} of {n_clusters} anomaly clusters were matched to the diagnosis, "
            f"{n_pred} of them have a predicted time-to-failure ({n_win:,} windows). Clusters with a stable trend "
            f"have no RUL, so those windows show none instead of an estimate.")
    if n_match < n_clusters:
        note += f" {n_clusters - n_match} clusters could not be matched to an anomalous window."
    return d, note


# ------------------------------------------------------------------ saved results (out/<profile>/...)
DEFAULT_OUT_DIR =DEFAULT_OUT_DIR = r"D:\DEPI Project\DEPI_project\out"

def results_dir():

    path = os.getenv("RESULTS_DIR", "").strip()
    if not path:
        try:
            import mailer
            path = mailer._setting("RESULTS_DIR", "results_dir")
        except Exception:
            path = ""
    if path:
        return path
    if os.path.isdir(DEFAULT_OUT_DIR):
        return DEFAULT_OUT_DIR
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

def _first_file(profile, folders, filename):
    """First existing out/<profile>/<folder>/<filename>; folders are listed newest first."""
    for folder in folders:
        path = os.path.join(results_dir(), str(profile), folder, filename)
        if os.path.isfile(path):
            return path
    return None


def result_files(profile):
    """The files the pipeline wrote for this dataset (None where a file does not exist)."""
    return {
        "diagnosis": _first_file(profile, ["11_diagnosis"], f"{profile}_diagnosis.csv"),
        "scenarios": _first_file(profile, ["10_scenarios"], f"{profile}_scenarios_test.csv"),
        "metrics": _first_file(profile, ["9_train"], f"{profile}_metrics.csv"),
        "rul": _first_file(profile, ["14_rul", "13_rul"], f"{profile}_rul_predictions.csv"),
        "rul_summary": _first_file(profile, ["14_rul", "13_rul"], f"{profile}_rul_summary.json"),
        "sop": _first_file(profile, ["15_sop", "14_sop"], "sop_results.csv"),
    }


def load_metrics(profile):
    """The model metrics saved by training, as a dict, or None."""
    path = result_files(profile)["metrics"]
    if not path:
        return None
    t = pd.read_csv(path, encoding="utf-8-sig")
    return None if t.empty else t.iloc[0].to_dict()


def load_rul_error(profile):
    """(mean absolute error in hours, clusters matched to a failure), or None."""
    path = result_files(profile)["rul_summary"]
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            s = json.load(f)
        return float(s["mean_absolute_error_hours"]), int(s["matched_to_failure"])
    except Exception:
        return None


def sop_library_dir():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "src", "RUL&SOP", "knowledge_base", "knowledge_base", "SOPs")


def load_sop_docs():
    """{sop_id: document} read from the project's own SOP YAML files."""
    docs = {}
    try:
        import yaml
    except ImportError:
        return docs
    for path in glob.glob(os.path.join(sop_library_dir(), "*.yaml")):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                doc = yaml.safe_load(f)
            docs[str(doc["sop_id"])] = doc
        except Exception:
            continue
    return docs


def _key(series):
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def load_pipeline_results(profile):
    """(one row per window: diagnosis + scenario + SOP result + RUL, notes). Raises if there is no diagnosis."""
    files = result_files(profile)
    if not files["diagnosis"]:
        raise ValueError(f"No saved results for this dataset: {profile}_diagnosis.csv was not found in "
                         f"{os.path.join(results_dir(), str(profile), '11_diagnosis')}.")
    d = pd.read_csv(files["diagnosis"], encoding="utf-8-sig", low_memory=False)
    d.columns = [str(c).strip() for c in d.columns]
    keys = _key(d["window_id_start"])
    notes = ["Showing your saved pipeline results; nothing is recalculated from the uploaded file."]

    scen = pd.Series("", index=d.index)
    if files["scenarios"]:
        t = pd.read_csv(files["scenarios"], encoding="utf-8-sig", low_memory=False)
        m = dict(zip(_key(t["window_id"]), t["scenario"].fillna("").astype(str)))
        scen = keys.map(m).fillna("")
    else:
        notes.append("Warning: no scenarios file was found, so the fault scenario is not available.")
    # Prefer the scenario produced by the scenarios stage; never present "normal"
    # as a detected fault scenario. Fall back to a scenario already in diagnosis.
    if "detected_scenario" in d.columns:
        diag_scen = d["detected_scenario"].fillna("").astype(str).str.strip()
        scen = scen.where(scen.str.strip() != "", diag_scen)
    elif "scenario" in d.columns:
        diag_scen = d["scenario"].fillna("").astype(str).str.strip()
        scen = scen.where(scen.str.strip() != "", diag_scen)
    scen = scen.astype(str).str.strip()
    scen = scen.where(~scen.str.lower().isin({"normal", "none", "nan", "not available", ""}), "")
    d["detected_scenario"] = scen

    # The diagnosis output's top-ranked culprit column contains the sensor name.
    if "culprit_sensor" not in d.columns:
        if "culprit_1_sensor" in d.columns:
            d["culprit_sensor"] = d["culprit_1_sensor"]
        else:
            d["culprit_sensor"] = "Unknown"
    d["culprit_sensor"] = d["culprit_sensor"].fillna("Unknown").astype(str).str.strip()

    cols = ["status", "candidate_sop_id", "candidate_sop_title", "sop_id", "sop_title", "steps"]
    for c in cols:
        d["sop_status" if c == "status" else ("sop_steps" if c == "steps" else c)] = ""
    if files["sop"]:
        s = pd.read_csv(files["sop"], encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if "dataset_id" in s.columns:
            s = s[s["dataset_id"].str.lower() == str(profile).lower()]
        s = s.assign(_k=_key(s["window_id"])).drop_duplicates("_k").set_index("_k")
        for c in cols:
            if c in s.columns:
                d["sop_status" if c == "status" else ("sop_steps" if c == "steps" else c)] = keys.map(s[c]).fillna("")
        missing = int((d["sop_status"] == "").sum())
        if missing:
            notes.append(f"Warning: {missing:,} windows have no row in the SOP results file.")
    else:
        notes.append("Warning: no SOP results file was found.")

    if files["rul"]:
        d, note = attach_rul(d, read_table(files["rul"]))
        notes.append(note.replace("Real RUL from the pipeline", "RUL from your pipeline"))
    else:
        d["estimated_rul_hours"] = np.nan
        d["estimated_rul_minutes"] = np.nan
        notes.append("No RUL predictions file was found, so the RUL is shown as not available.")
    return d, notes


def check_same_period(raw, results):
    """The saved results must fall inside the uploaded data's dates. Raises if they clearly do not."""
    col = next((c for c in raw.columns if str(c).strip().lower() in ("timestamp", "time", "datetime", "date")), None)
    unchecked = "Warning: the dates could not be compared, so please confirm these results belong to the uploaded data."
    if col is None:
        return unchecked
    t = pd.to_datetime(raw[col], errors="coerce").dropna()
    rs = pd.to_datetime(results["timestamp_start"], errors="coerce").dropna()
    if t.empty or rs.empty:
        return unchecked
    tol = pd.Timedelta(days=2)
    if rs.min() < t.min() - tol or rs.max() > t.max() + tol:
        raise ValueError(f"The uploaded data covers {t.min():%d %b %Y} to {t.max():%d %b %Y}, but the saved results "
                         f"cover {rs.min():%d %b %Y} to {rs.max():%d %b %Y}. Upload the data these results came from.")
    return f"Results shown for {rs.min():%d %b %Y} to {rs.max():%d %b %Y} (the period your pipeline evaluated)."


def prepare_upload(raw, profile):
    """The upload only identifies the dataset; what is shown comes from out/<profile>/. Returns (DataFrame, notes)."""
    if profile not in ("metro", "pump", "iot"):
        raise ValueError("This file was not recognised as Metro, Water Pump or Hydroponics data.")
    results, notes = load_pipeline_results(profile)
    if du.is_diagnosis(raw):
        return results, notes
    return results, notes + [check_same_period(raw, results)]
