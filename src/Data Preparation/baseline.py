import json
import logging
import pickle
import hashlib
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.covariance import MinCovDet

logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 10

# ==============================================================================
# SECTION 1: IOT (HYDROPONIC)  
# ==============================================================================
IOT_CONTINUOUS_SENSORS = ["pH", "TDS", "DHT_temp", "DHT_humidity", "water_temp"]
IOT_ALL_SENSORS = IOT_CONTINUOUS_SENSORS + ["water_level"]

IOT_PHYSICAL = {
    "pH":           (0, 14),
    "TDS":          (0, 5000),
    "DHT_temp":     (-20, 60),
    "DHT_humidity": (0, 100),
    "water_temp":   (-5, 50),
    "water_level":  (0, 3),
}

IOT_MAHAL_THRESHOLD = 0.995
IOT_IF_CONTAMINATION = 0.01


def run_iot_baseline(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    work_dir = project_root / cfg.get("work_dir", "out/iot")
    input_path = work_dir / "5_validated" / "validated_windowed.csv"
    output_dir = work_dir / "6_baseline"
    fig_dir = output_dir / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    logger.info(f"[IOT] Running Baseline Analysis on {input_path}")

    # STEP 1: LOAD + PHYSICAL FILTER
    df = pd.read_csv(input_path, low_memory=False, on_bad_lines="warn")
    df.columns = [c.strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)

    with open(input_path, "rb") as f:
        source_hash = hashlib.sha256(f.read()).hexdigest()

    in_physical = pd.Series(True, index=df.index)
    for col, (lo, hi) in IOT_PHYSICAL.items():
        if col in df.columns:
            in_physical &= df[col].between(lo, hi)

    reference = df.loc[in_physical].copy().reset_index(drop=True)
    excluded = df.loc[~in_physical].copy().reset_index(drop=True)

    cols_keep = ["id", "timestamp", "segment", "window_id"] + IOT_ALL_SENSORS + \
                ["pH_reducer", "add_water", "nutrients_adder", "humidifier", "ex_fan"]
    cols_keep = [c for c in cols_keep if c in excluded.columns]
    excluded[cols_keep].to_csv(output_dir / "excluded_physical.csv", index=False)

    cols_ref = [c for c in ["id", "timestamp"] if c in reference.columns]
    reference[cols_ref].to_csv(output_dir / "reference_ids.csv", index=False)

    # STEP 2: MAHALANOBIS
    X = reference[IOT_CONTINUOUS_SENSORS].astype(float).values
    mcd = MinCovDet(random_state=42).fit(X)
    mu = mcd.location_
    cov = mcd.covariance_
    cov_inv = np.linalg.inv(cov)
    d2_ref = np.einsum("ij,jk,ik->i", X - mu, cov_inv, X - mu)

    threshold_mahal = float(np.quantile(d2_ref, IOT_MAHAL_THRESHOLD))
    mahal_anomaly = d2_ref > threshold_mahal

    with open(output_dir / "multivariate.json", "w") as f:
        json.dump({
            "sensors": IOT_CONTINUOUS_SENSORS,
            "mean_vector": mu.tolist(),
            "covariance": cov.tolist(),
            "threshold_p995": threshold_mahal,
            "condition_number": float(np.linalg.cond(cov)),
        }, f, indent=2)

    # STEP 3: ISOLATION FOREST
    X_if = reference[IOT_CONTINUOUS_SENSORS].astype(float).copy()
    for col in IOT_CONTINUOUS_SENSORS:
        X_if[f"{col}_diff"] = reference[col].astype(float).diff()
    X_if = X_if.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    scaler = RobustScaler(quantile_range=(5, 95)).fit(X_if.values)
    X_if_s = scaler.transform(X_if.values)

    iso = IsolationForest(
        n_estimators=300,
        contamination=IOT_IF_CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    ).fit(X_if_s)

    if_score = -iso.score_samples(X_if_s)
    threshold_if = float(np.quantile(if_score, 1 - IOT_IF_CONTAMINATION))
    if_anomaly = if_score > threshold_if

    with open(output_dir / "isolation_forest.pkl", "wb") as f:
        pickle.dump({
            "model": iso,
            "scaler": scaler,
            "features": list(X_if.columns),
            "sensors": IOT_CONTINUOUS_SENSORS,
            "contamination": IOT_IF_CONTAMINATION,
            "threshold": threshold_if,
        }, f)

    # STEP 4: AGREEMENT
    reference["mahal_d2"] = d2_ref
    reference["mahal_anomaly"] = mahal_anomaly.astype(int)
    reference["if_score"] = if_score
    reference["if_anomaly"] = if_anomaly.astype(int)
    reference["n_methods_flagging"] = reference["mahal_anomaly"] + reference["if_anomaly"]
    reference["any_anomaly"] = (reference["n_methods_flagging"] > 0).astype(int)
    reference["high_confidence_anomaly"] = (reference["n_methods_flagging"] == 2).astype(int)

    main_output = output_dir / "reference_with_flags.csv"
    reference.to_csv(main_output, index=False)

    # STEP 5: FIGURES
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, IOT_ALL_SENSORS):
        sns.histplot(reference[col], bins=60, kde=True, ax=ax, color="steelblue")
        ax.set_title(f"{col}   (n = {len(reference):,})")
        ax.set_xlabel(col); ax.set_ylabel("count")
    axes.flat[-1].axis("off")
    plt.suptitle("Reference period - sensor distributions", fontsize=14, y=1.00)
    plt.savefig(fig_dir / "01_distributions.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    corr = reference[IOT_CONTINUOUS_SENSORS].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Sensor correlation (Spearman) - reference period")
    plt.savefig(fig_dir / "02_correlation.png")
    plt.close()

    idx_sample = np.random.RandomState(42).choice(len(reference), size=min(3000, len(reference)), replace=False)
    sample = reference.iloc[idx_sample].copy()
    sample["label"] = sample["any_anomaly"].map({0: "normal", 1: "anomaly"})
    g = sns.pairplot(sample[IOT_CONTINUOUS_SENSORS + ["label"]], hue="label", palette={"normal": "lightgray", "anomaly": "crimson"}, plot_kws={"s": 8, "alpha": 0.6}, diag_kind="hist", height=1.8)
    g.fig.suptitle("Pairwise sensor relationships - flagged vs normal", y=1.01)
    g.savefig(fig_dir / "03_pairplot.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(d2_ref, bins=100, ax=ax, color="steelblue")
    ax.axvline(threshold_mahal, color="crimson", linestyle="--", label=f"threshold (p{IOT_MAHAL_THRESHOLD*100:.1f}) = {threshold_mahal:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("Mahalanobis d2"); ax.set_ylabel("count (log scale)")
    ax.set_title(f"Mahalanobis distance - {mahal_anomaly.sum():,} flagged above threshold")
    ax.legend()
    plt.savefig(fig_dir / "04_mahalanobis_distribution.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(if_score, bins=100, ax=ax, color="darkgreen")
    ax.axvline(threshold_if, color="crimson", linestyle="--", label=f"threshold (p{(1-IOT_IF_CONTAMINATION)*100:.0f}) = {threshold_if:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("Isolation Forest anomaly score"); ax.set_ylabel("count (log scale)")
    ax.set_title(f"Isolation Forest scores - {if_anomaly.sum():,} flagged above threshold")
    ax.legend()
    plt.savefig(fig_dir / "05_iforest_distribution.png")
    plt.close()

    pairs = [("pH", "TDS"), ("DHT_temp", "DHT_humidity"), ("pH", "water_temp")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (xcol, ycol) in zip(axes, pairs):
        ax.scatter(reference[xcol], reference[ycol], c="lightgray", s=4, alpha=0.4, label="normal")
        m_m = reference["mahal_anomaly"] == 1
        ax.scatter(reference.loc[m_m, xcol], reference.loc[m_m, ycol], c="crimson", s=20, alpha=0.8, edgecolors="none", label="mahalanobis")
        m_i = reference["if_anomaly"] == 1
        ax.scatter(reference.loc[m_i, xcol], reference.loc[m_i, ycol], c="orange", s=20, alpha=0.8, marker="x", label="iforest")
        ax.set_xlabel(xcol); ax.set_ylabel(ycol)
        ax.set_title(f"{xcol} vs {ycol}")
        ax.legend(loc="best", fontsize=8)
    plt.suptitle("Anomaly locations in sensor space", fontsize=14, y=1.02)
    plt.savefig(fig_dir / "06_scatter_anomalies.png")
    plt.close()

    fig, axes = plt.subplots(len(IOT_CONTINUOUS_SENSORS), 1, figsize=(15, 12), sharex=True)
    m_high = reference["high_confidence_anomaly"] == 1
    for ax, col in zip(axes, IOT_CONTINUOUS_SENSORS):
        ax.plot(reference["timestamp"], reference[col], color="steelblue", lw=0.4, alpha=0.7)
        ax.scatter(reference.loc[m_high, "timestamp"], reference.loc[m_high, col], c="crimson", s=18, alpha=0.9, zorder=5, label="high-confidence anomaly (both methods)")
        ax.set_ylabel(col)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("timestamp")
    plt.suptitle("Time series - high-confidence anomalies", fontsize=14)
    plt.savefig(fig_dir / "07_timeseries_anomalies.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    counts = reference["n_methods_flagging"].value_counts().sort_index()
    colors = ["lightgray", "orange", "crimson"][:len(counts)]
    ax.bar(counts.index.astype(str), counts.values, color=colors)
    ax.set_xlabel("Number of methods flagging the row")
    ax.set_ylabel("Row count")
    ax.set_title("Cross-method agreement")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=10)
    plt.savefig(fig_dir / "08_agreement.png")
    plt.close()

    excl_cols = ["TDS", "DHT_temp", "DHT_humidity", "water_temp"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, col in zip(axes, excl_cols):
        if len(excluded) > 0 and col in excluded.columns:
            ax.scatter(range(len(excluded)), excluded[col], c="crimson", s=30, alpha=0.8, edgecolors="black")
            lo, hi = IOT_PHYSICAL[col]
            ax.axhline(lo, color="gray", linestyle=":", label=f"range [{lo}, {hi}]")
            ax.axhline(hi, color="gray", linestyle=":")
            ax.set_title(f"Excluded {col}   ({len(excluded)} rows)")
            ax.set_ylabel(col); ax.set_xlabel("excluded row index")
            ax.legend(fontsize=8)
    plt.suptitle("Physically-impossible values excluded from reference", fontsize=14, y=1.02)
    plt.savefig(fig_dir / "09_excluded_rows.png")
    plt.close()

    # STEP 6: METADATA
    metadata = {
        "version": datetime.now().strftime("v1_%Y%m%d_%H%M%S"),
        "source_file": str(input_path),
        "source_hash": source_hash,
        "generated": datetime.now().isoformat(),
        "total_rows": int(len(df)),
        "reference_rows": int(len(reference)),
        "excluded_rows": int(len(excluded)),
        "physical_ranges": IOT_PHYSICAL,
        "continuous_sensors": IOT_CONTINUOUS_SENSORS,
        "mahalanobis": {
            "threshold_percentile": IOT_MAHAL_THRESHOLD,
            "threshold_value": threshold_mahal,
            "flagged_rows": int(mahal_anomaly.sum()),
            "flag_rate": float(mahal_anomaly.mean()),
            "condition_number": float(np.linalg.cond(cov)),
        },
        "isolation_forest": {
            "contamination": IOT_IF_CONTAMINATION,
            "n_estimators": 300,
            "threshold_value": threshold_if,
            "flagged_rows": int(if_anomaly.sum()),
            "flag_rate": float(if_anomaly.mean()),
        },
        "agreement": {
            "flagged_by_any": int(reference["any_anomaly"].sum()),
            "flagged_by_both": int(reference["high_confidence_anomaly"].sum()),
        },
    }
    with open(output_dir / "reference_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"[IOT] Baseline completed. Output: {output_dir}")
    return main_output


# ==============================================================================
# SECTION 2: METRO BASELINE  
# ==============================================================================
METRO_MAD_SCALE = 1.4826
METRO_IQR_TO_STD = 1.349
METRO_LEVELS = ("warning", "critical")
METRO_METHODS = ("iqr", "mad")

METRO_DEFAULT_OFFICIAL_FAILURES = (
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
)

METRO_HEALTHY_START = pd.Timestamp("2020-02-01 00:00:00")
METRO_HEALTHY_END = pd.Timestamp("2020-04-10 23:59:59")
METRO_HEALTHY_EXCLUDED_EPISODES = (
    ("2020-03-12 00:00:00", "2020-03-12 14:00:00"),
    ("2020-03-28 23:00:00", "2020-03-29 21:00:00"),
)
METRO_ANALOG_SIGNALS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
METRO_MIN_ROWS_FOR_FROZEN = 3


@dataclass(frozen=True)
class MetroBaselineConfig:
    data_path: Path
    output_dir: Path
    timestamp_col: str | None = "timestamp"
    label_col: str = "ground_truth"
    id_col: str | None = None
    sensors: tuple[str, ...] | None = None
    exclude_cols: tuple[str, ...] = ("segment",)
    state_col: str = "state"
    state_source_col: str = "Motor_current"
    state_labels: tuple[str, ...] = ("off", "unloaded", "loaded")
    state_edges: tuple[float, ...] = (1.0, 4.5)
    digital_max_unique: int = 2
    min_normal_rows: int = 30
    train_fraction: float = 1.0
    iqr_multipliers: tuple[float, float] = (1.5, 3.0)
    mad_multipliers: tuple[float, float] = (3.5, 6.0)
    official_failures: tuple[tuple[str, str], ...] = METRO_DEFAULT_OFFICIAL_FAILURES
    strict: bool = False

    def __post_init__(self) -> None:
        if len(self.state_labels) != len(self.state_edges) + 1:
            raise ValueError("state_labels must have exactly one more item than state_edges.")
        if list(self.state_edges) != sorted(self.state_edges):
            raise ValueError("state_edges must be in ascending order.")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1].")

    @property
    def quality_path(self) -> Path: return self.output_dir / "baseline_quality_report.csv"
    @property
    def baseline_path(self) -> Path: return self.output_dir / "sensor_baseline.csv"
    @property
    def summary_path(self) -> Path: return self.output_dir / "baseline_integrity_summary.json"
    @property
    def state_baseline_path(self) -> Path: return self.output_dir / "sensor_baseline_by_state.csv"
    @property
    def thresholds_path(self) -> Path: return self.output_dir / "sensor_thresholds_by_state.csv"
    @property
    def outliers_path(self) -> Path: return self.output_dir / "outlier_summary_by_state.csv"
    @property
    def failure_check_path(self) -> Path: return self.output_dir / "official_failure_check.csv"


class MetroDataValidationError(Exception):
    pass


def _metro_load_data(cfg: MetroBaselineConfig) -> pd.DataFrame:
    path = Path(cfg.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise MetroDataValidationError(f"File is empty: {path}") from exc
    if df.empty:
        raise MetroDataValidationError(f"File has no rows: {path}")
    if cfg.timestamp_col and cfg.timestamp_col in df.columns:
        df[cfg.timestamp_col] = pd.to_datetime(df[cfg.timestamp_col], errors="coerce")
    logger.info("Loaded %s -> %d rows x %d columns", path.name, *df.shape)
    return df


def _metro_validate_schema(df: pd.DataFrame, cfg: MetroBaselineConfig) -> None:
    required = [cfg.label_col, cfg.state_source_col]
    required += [c for c in (cfg.timestamp_col, cfg.id_col) if c]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise MetroDataValidationError(f"Required columns missing: {missing}. Available: {list(df.columns)}")

    label = df[cfg.label_col]
    if label.isna().any():
        raise MetroDataValidationError(f"'{cfg.label_col}' contains {int(label.isna().sum())} missing values.")
    invalid = set(pd.unique(label)) - {0, 1}
    if invalid:
        raise MetroDataValidationError(f"'{cfg.label_col}' must be 0/1, found other values: {sorted(invalid)}")
    logger.info("Schema OK. Label distribution: %s", label.value_counts().sort_index().to_dict())


def _metro_infer_sensors(df: pd.DataFrame, cfg: MetroBaselineConfig) -> list[str]:
    non_sensor = {cfg.timestamp_col, cfg.label_col, cfg.id_col, cfg.state_col, *cfg.exclude_cols}
    non_sensor.discard(None)

    if cfg.sensors:
        absent = [c for c in cfg.sensors if c not in df.columns]
        if absent:
            raise MetroDataValidationError(f"Configured sensors missing from data: {absent}")
        sensors = list(cfg.sensors)
    else:
        sensors = [c for c in df.columns if c not in non_sensor and pd.api.types.is_numeric_dtype(df[c])]
        if not sensors:
            raise MetroDataValidationError("No numeric sensor columns found.")
        logger.info("Auto-detected %d sensors: %s", len(sensors), sensors)

    non_numeric = [c for c in sensors if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise MetroDataValidationError(f"Sensor columns must be numeric, got non-numeric: {non_numeric}")
    return sensors


def _metro_report(message: str, strict: bool) -> None:
    if strict:
        raise MetroDataValidationError(message)
    logger.warning(message)


def _metro_check_timestamps(df: pd.DataFrame, cfg: MetroBaselineConfig) -> dict:
    ts_col = cfg.timestamp_col
    timestamps = df[ts_col]
    keys = [c for c in (cfg.id_col, ts_col) if c]

    info = {
        "unparseable": int(timestamps.isna().sum()),
        "duplicate_timestamps": int(df.duplicated(subset=keys).sum()),
    }
    groups = [g for _, g in df.groupby(cfg.id_col)[ts_col]] if cfg.id_col else [timestamps]
    info["unordered_groups"] = int(sum(not g.dropna().is_monotonic_increasing for g in groups))

    if info["unparseable"]:
        _metro_report(f"{info['unparseable']} timestamps could not be parsed.", cfg.strict)
    if info["duplicate_timestamps"]:
        _metro_report(f"{info['duplicate_timestamps']} duplicate timestamps.", cfg.strict)
    if info["unordered_groups"]:
        _metro_report("Timestamps are not sorted ascending.", cfg.strict)
    if timestamps.notna().any():
        info["start"], info["end"] = str(timestamps.min()), str(timestamps.max())
    return info


def _metro_check_integrity(df: pd.DataFrame, sensors: list[str], cfg: MetroBaselineConfig) -> dict:
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "sensors": sensors,
        "dtypes": {c: str(df[c].dtype) for c in sensors},
    }
    missing = df[sensors].isna().sum()
    infinite = np.isinf(df[sensors]).sum()
    summary["missing_total"] = int(missing.sum())
    summary["inf_total"] = int(infinite.sum())
    if missing.sum():
        _metro_report(f"Missing values in sensors: {missing[missing > 0].to_dict()}", cfg.strict)
    if infinite.sum():
        _metro_report(f"Infinite values in sensors: {infinite[infinite > 0].to_dict()}", cfg.strict)

    summary["duplicate_rows"] = int(df.duplicated().sum())
    if summary["duplicate_rows"]:
        _metro_report(f"{summary['duplicate_rows']} fully duplicated rows.", cfg.strict)

    if cfg.timestamp_col is None:
        summary["timestamp"] = "skipped"
    else:
        summary["timestamp"] = _metro_check_timestamps(df, cfg)

    summary["normal_rows"] = int((df[cfg.label_col] == 0).sum())
    summary["anomaly_rows"] = int((df[cfg.label_col] == 1).sum())
    return summary


def _metro_sensor_kind(n_unique: int, digital_max_unique: int) -> str:
    return "digital" if n_unique <= digital_max_unique else "analogue"


def _metro_build_quality_report(df: pd.DataFrame, sensors: list[str], digital_max_unique: int = 2) -> pd.DataFrame:
    rows = []
    for sensor in sensors:
        column = df[sensor]
        finite = column.replace([np.inf, -np.inf], np.nan).dropna()
        n_unique = int(finite.nunique())
        rows.append({
            "sensor": sensor,
            "dtype": str(column.dtype),
            "n_rows": len(df),
            "n_missing": int(column.isna().sum()),
            "missing_pct": round(100 * column.isna().mean(), 4),
            "n_inf": int(np.isinf(column).sum()),
            "n_unique": n_unique,
            "zero_fraction": float((finite == 0).mean()) if len(finite) else np.nan,
            "is_constant": n_unique <= 1,
            "sensor_type": _metro_sensor_kind(n_unique, digital_max_unique),
        })
    return pd.DataFrame(rows)


def _metro_sensor_statistics(values: pd.Series, name: str, cfg: MetroBaselineConfig, declared_type: str | None) -> dict:
    x = values.replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return {"sensor": name, "n": 0, "sensor_type": "unknown", "zscore_usable": False}

    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    median = x.median()
    mad = float((x - median).abs().median())
    std = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    n_unique = int(x.nunique())
    kind = declared_type or _metro_sensor_kind(n_unique, cfg.digital_max_unique)
    is_digital = kind == "digital"
    is_constant = n_unique <= 1 or std == 0.0

    return {
        "sensor": name,
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": std,
        "median": float(median),
        "Q1": float(q1),
        "Q3": float(q3),
        "IQR": float(q3 - q1),
        "MAD": mad,
        "MAD_scaled": METRO_MAD_SCALE * mad,
        "min": float(x.min()),
        "max": float(x.max()),
        "p01": float(x.quantile(0.01)),
        "p99": float(x.quantile(0.99)),
        "n_unique": n_unique,
        "sensor_type": kind,
        "on_fraction": float((x == x.max()).mean()) if is_digital and n_unique == 2 else np.nan,
        "zscore_usable": bool(not is_digital and not is_constant),
    }


def _metro_compute_baseline(df: pd.DataFrame, sensors: list[str], cfg: MetroBaselineConfig, sensor_types: dict[str, str] | None = None) -> pd.DataFrame:
    normal = df[df[cfg.label_col] == 0]
    n_total, n_normal = len(df), len(normal)
    if n_normal < cfg.min_normal_rows:
        raise MetroDataValidationError(f"Only {n_normal} normal rows (< min_normal_rows={cfg.min_normal_rows}); baseline unreliable.")

    declared = sensor_types or {}
    rows = [_metro_sensor_statistics(normal[s], s, cfg, declared.get(s)) for s in sensors]
    return pd.DataFrame(rows).set_index("sensor")


def _metro_assign_states(df: pd.DataFrame, cfg: MetroBaselineConfig) -> pd.Series:
    bins = [-np.inf, *cfg.state_edges, np.inf]
    states = pd.cut(df[cfg.state_source_col], bins=bins, right=False, labels=list(cfg.state_labels))
    return states.astype(str)


def _metro_summarize_states(df: pd.DataFrame, cfg: MetroBaselineConfig) -> pd.DataFrame:
    counts = pd.crosstab(df[cfg.state_col], df[cfg.label_col]).reindex(columns=[0, 1], fill_value=0)
    counts.columns = ["normal_rows", "fault_rows"]
    counts = counts.reindex([s for s in cfg.state_labels if s in counts.index])
    counts.insert(0, "rows", counts.sum(axis=1))
    counts["share_of_normal_pct"] = 100 * counts["normal_rows"] / counts["normal_rows"].sum()
    counts["share_of_fault_pct"] = 100 * counts["fault_rows"] / max(counts["fault_rows"].sum(), 1)
    return counts.round(3)


def _metro_split_train_eval(df: pd.DataFrame, cfg: MetroBaselineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cfg.train_fraction >= 1.0:
        return df, df
    ordered = df.sort_values(cfg.timestamp_col, kind="stable") if cfg.timestamp_col else df
    cut = int(len(ordered) * cfg.train_fraction)
    return ordered.iloc[:cut], ordered.iloc[cut:]


def _metro_compute_baseline_by_state(train: pd.DataFrame, sensors: list[str], cfg: MetroBaselineConfig, sensor_types: dict[str, str]) -> pd.DataFrame:
    frames = []
    for state in cfg.state_labels:
        subset = train[train[cfg.state_col] == state]
        try:
            part = _metro_compute_baseline(subset, sensors, cfg, sensor_types)
        except MetroDataValidationError:
            continue
        part.insert(0, "state", state)
        frames.append(part)
    if not frames:
        raise MetroDataValidationError("No operating state has enough normal rows for a baseline.")
    return pd.concat(frames)


def _metro_build_thresholds(baseline_by_state: pd.DataFrame, cfg: MetroBaselineConfig) -> pd.DataFrame:
    stats = baseline_by_state.reset_index()
    iqr_scale = stats["IQR"].where(stats["IQR"] > 0, METRO_IQR_TO_STD * stats["std"])
    mad_scale = stats["MAD_scaled"].where(stats["MAD_scaled"] > 0, stats["std"])

    thresholds = stats[["state", "sensor"]].copy()
    thresholds["scale_fallback"] = (stats["IQR"] == 0) | (stats["MAD"] == 0)
    for level, k_iqr, k_mad in zip(METRO_LEVELS, cfg.iqr_multipliers, cfg.mad_multipliers):
        thresholds[f"iqr_{level}_low"] = stats["Q1"] - k_iqr * iqr_scale
        thresholds[f"iqr_{level}_high"] = stats["Q3"] + k_iqr * iqr_scale
        thresholds[f"mad_{level}_low"] = stats["median"] - k_mad * mad_scale
        thresholds[f"mad_{level}_high"] = stats["median"] + k_mad * mad_scale
    return thresholds


def _metro_evaluate_outliers(df: pd.DataFrame, thresholds: pd.DataFrame, sensors: list[str], cfg: MetroBaselineConfig) -> pd.DataFrame:
    labels = list(cfg.state_labels)
    codes = pd.Categorical(df[cfg.state_col], categories=labels).codes.astype(np.int64)
    truth = df[cfg.label_col].to_numpy().astype(np.int64)
    group = codes * 2 + truth
    group_size = np.bincount(group, minlength=2 * len(labels))

    rows = []
    for sensor in sensors:
        per_state = thresholds[thresholds["sensor"] == sensor].set_index("state").reindex(labels)
        values = df[sensor].to_numpy()
        for method in METRO_METHODS:
            for level in METRO_LEVELS:
                low = per_state[f"{method}_{level}_low"].to_numpy()[codes]
                high = per_state[f"{method}_{level}_high"].to_numpy()[codes]
                outside = ((values < low) | (values > high)).astype(float)
                hits = np.bincount(group, weights=outside, minlength=2 * len(labels))
                for code, state in enumerate(labels):
                    n_normal, n_fault = group_size[2 * code], group_size[2 * code + 1]
                    if n_normal + n_fault == 0: continue
                    rows.append({
                        "state": state,
                        "sensor": sensor,
                        "method": method,
                        "level": level,
                        "normal_out_pct": 100 * hits[2 * code] / n_normal if n_normal else np.nan,
                        "fault_out_pct": 100 * hits[2 * code + 1] / n_fault if n_fault else np.nan,
                    })
    return pd.DataFrame(rows)


def _metro_pivot_outliers(outliers: pd.DataFrame) -> pd.DataFrame:
    return outliers.pivot_table(
        index=["state", "sensor"],
        columns=["method", "level"],
        values=["normal_out_pct", "fault_out_pct"],
    ).round(2)


def _metro_check_official_failures(df: pd.DataFrame, cfg: MetroBaselineConfig) -> tuple[pd.DataFrame, int]:
    columns = ["window_start", "window_end", "rows", "labelled_anomaly", "unlabelled", "status"]
    if not cfg.timestamp_col or not cfg.official_failures:
        return pd.DataFrame(columns=columns), 0

    timestamps = df[cfg.timestamp_col]
    is_anomaly = df[cfg.label_col] == 1
    covered = pd.Series(False, index=df.index)
    rows = []
    for start, end in cfg.official_failures:
        inside = (timestamps >= pd.Timestamp(start)) & (timestamps <= pd.Timestamp(end))
        covered |= inside
        n_rows = int(inside.sum())
        n_labelled = int(is_anomaly[inside].sum())
        rows.append({
            "window_start": start, "window_end": end, "rows": n_rows,
            "labelled_anomaly": n_labelled, "unlabelled": n_rows - n_labelled,
            "status": "OK" if n_rows > 0 and n_rows == n_labelled else "MISMATCH",
        })
    table = pd.DataFrame(rows, columns=columns)
    outside = int((is_anomaly & ~covered).sum())
    return table, outside


def _metro_flag_frozen_rows(frame: pd.DataFrame, cfg: MetroBaselineConfig) -> pd.Series:
    minute = frame[cfg.timestamp_col].dt.floor("min")
    keys = [frame["segment"], minute] if "segment" in frame.columns else [minute]
    grouped = frame.groupby(keys)
    spread = (grouped[METRO_ANALOG_SIGNALS].transform("max") - grouped[METRO_ANALOG_SIGNALS].transform("min")).max(axis=1)
    rows_in_minute = grouped[cfg.timestamp_col].transform("size")
    return (rows_in_minute >= METRO_MIN_ROWS_FOR_FROZEN) & (spread == 0)


def _metro_select_healthy_rows(frame: pd.DataFrame, cfg: MetroBaselineConfig) -> tuple[pd.Series, pd.DataFrame]:
    timestamps = frame[cfg.timestamp_col]
    in_window = timestamps.between(METRO_HEALTHY_START, METRO_HEALTHY_END)
    is_normal = frame[cfg.label_col].eq(0)
    in_episode = pd.Series(False, index=frame.index)
    for start, end in METRO_HEALTHY_EXCLUDED_EPISODES:
        in_episode |= timestamps.between(pd.Timestamp(start), pd.Timestamp(end))
    is_frozen = _metro_flag_frozen_rows(frame, cfg)

    mask = in_window & is_normal & ~in_episode & ~is_frozen
    counts = {
        "all rows": len(frame),
        "inside healthy window": int(in_window.sum()),
        "... and ground_truth == 0": int((in_window & is_normal).sum()),
        "... and not in excluded episodes": int((in_window & is_normal & ~in_episode).sum()),
        "... and not frozen (final)": int(mask.sum()),
    }
    steps = pd.DataFrame({"rows": counts})
    steps["removed_by_step"] = (-steps["rows"].diff()).astype("Int64")
    return mask, steps


@dataclass
class MetroPipelineResult:
    df: pd.DataFrame
    sensors: list[str]
    analogue_sensors: list[str]
    integrity: dict
    quality: pd.DataFrame
    baseline: pd.DataFrame
    state_summary: pd.DataFrame
    baseline_by_state: pd.DataFrame
    thresholds: pd.DataFrame
    outliers: pd.DataFrame
    outliers_pivot: pd.DataFrame
    failure_check: pd.DataFrame
    anomalies_outside_windows: int


def _metro_save_outputs(result: MetroPipelineResult, cfg: MetroBaselineConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    result.quality.to_csv(cfg.quality_path, index=False)
    result.baseline.to_csv(cfg.baseline_path)
    result.baseline_by_state.to_csv(cfg.state_baseline_path)
    result.thresholds.to_csv(cfg.thresholds_path, index=False)
    result.outliers.to_csv(cfg.outliers_path, index=False)
    result.failure_check.to_csv(cfg.failure_check_path, index=False)
    with open(cfg.summary_path, "w", encoding="utf-8") as handle:
        json.dump(result.integrity, handle, indent=2, default=str)


def _metro_run_pipeline(cfg: MetroBaselineConfig, save: bool = True) -> MetroPipelineResult:
    df = _metro_load_data(cfg)
    _metro_validate_schema(df, cfg)
    sensors = _metro_infer_sensors(df, cfg)

    integrity = _metro_check_integrity(df, sensors, cfg)
    quality = _metro_build_quality_report(df, sensors, cfg.digital_max_unique)
    sensor_types = dict(zip(quality["sensor"], quality["sensor_type"]))
    analogue = [s for s in sensors if sensor_types[s] == "analogue"]

    df[cfg.state_col] = _metro_assign_states(df, cfg)
    train, evaluation = _metro_split_train_eval(df, cfg)

    baseline = _metro_compute_baseline(train, sensors, cfg, sensor_types)
    state_summary = _metro_summarize_states(df, cfg)
    baseline_by_state = _metro_compute_baseline_by_state(train, analogue, cfg, sensor_types)
    thresholds = _metro_build_thresholds(baseline_by_state, cfg)
    outliers = _metro_evaluate_outliers(evaluation, thresholds, analogue, cfg)
    failure_check, outside = _metro_check_official_failures(df, cfg)

    result = MetroPipelineResult(
        df=df, sensors=sensors, analogue_sensors=analogue, integrity=integrity,
        quality=quality, baseline=baseline, state_summary=state_summary,
        baseline_by_state=baseline_by_state, thresholds=thresholds,
        outliers=outliers, outliers_pivot=_metro_pivot_outliers(outliers),
        failure_check=failure_check, anomalies_outside_windows=outside,
    )
    if save:
        _metro_save_outputs(result, cfg)
    return result


def run_metro_baseline(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg_json = json.load(f)

    work_dir = project_root / cfg_json.get("work_dir", "out/metro")
    input_path = work_dir / "5_validated" / "validated_windowed.csv"
    output_dir = work_dir / "6_baseline"

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[METRO] Running Baseline Analysis on {input_path}")

    config = MetroBaselineConfig(
        data_path=input_path,
        output_dir=output_dir,
        strict=False
    )

    result = _metro_run_pipeline(config)

    healthy_mask, healthy_selection = _metro_select_healthy_rows(result.df, config)
    healthy_df = result.df.loc[healthy_mask]
    logger.info("Healthy-period rows selected: %d", len(healthy_df))

    sensor_types = dict(zip(result.quality["sensor"], result.quality["sensor_type"]))
    healthy_baseline = _metro_compute_baseline(healthy_df, result.sensors, config, sensor_types)
    healthy_baseline_by_state = _metro_compute_baseline_by_state(healthy_df, result.analogue_sensors, config, sensor_types)
    healthy_thresholds = _metro_build_thresholds(healthy_baseline_by_state, config)

    healthy_baseline.to_csv(output_dir / "sensor_baseline_healthy.csv")
    healthy_baseline_by_state.to_csv(output_dir / "sensor_baseline_by_state_healthy.csv")
    healthy_thresholds.to_csv(output_dir / "sensor_thresholds_by_state_healthy.csv", index=False)
    healthy_selection.to_csv(output_dir / "healthy_selection_summary.csv")

    main_output = output_dir / "sensor_baseline_healthy.csv"
    logger.info(f"[METRO] Baseline completed. Output saved to {main_output}")
    return main_output


# ==============================================================================
# SECTION 3: PUMP BASELINE  
# ==============================================================================
def run_pump_baseline(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    work_dir = project_root / cfg.get("work_dir", "out/pump")
    input_path = work_dir / "5_validated" / "validated_windowed.csv"
    output_dir = work_dir / "6_baseline"
    fig_dir = output_dir / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    logger.info(f"[PUMP] Running Baseline Analysis on {input_path}")

    df = pd.read_csv(input_path)
    original_row_count = len(df)

    time_range = {
        "start": str(df["timestamp"].min()) if "timestamp" in df.columns else "N/A",
        "end": str(df["timestamp"].max()) if "timestamp" in df.columns else "N/A"
    }

    exclude_cols = {"timestamp", "segment", "window_id", "ground_truth"}
    sensor_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

    df[sensor_cols] = df[sensor_cols].interpolate(method="linear", limit=5, limit_direction="both")

    if "ground_truth" in df.columns:
        df_baseline = df[df["ground_truth"] == 0].copy()
    else:
        df_baseline = df.copy()

    for col in sensor_cols:
        if col in df_baseline.columns:
            median = df_baseline[col].median()
            mad = (df_baseline[col] - median).abs().median()
            if mad > 0:
                modified_z_score = 0.6745 * (df_baseline[col] - median) / mad
                df_baseline = df_baseline[modified_z_score.abs() < 3.5]

    baseline_output_file = output_dir / "sensor_baseline.csv"
    df_baseline[sensor_cols].to_csv(baseline_output_file, index=False)

    metadata = {
        "computation_timestamp": datetime.now().isoformat(),
        "source_file_name": input_path.name,
        "original_row_count": original_row_count,
        "baseline_row_count": len(df_baseline),
        "time_range": time_range,
        "filter_applied": "NORMAL status + MAD-based outlier removal (threshold 3.5)",
        "pipeline_version": "v2.1_production"
    }
    with open(output_dir / "sensor_baseline_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    df_anomaly = pd.read_csv(baseline_output_file)
    df_anomaly = df_anomaly.interpolate(method='linear', limit=5, limit_direction='both')
    df_anomaly = df_anomaly.bfill().ffill()

    data_matrix = df_anomaly.values
    mean_vector = np.mean(data_matrix, axis=0)
    cov_matrix = np.cov(data_matrix, rowvar=False)

    cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6
    inv_cov_matrix = np.linalg.inv(cov_matrix)

    def mahalanobis_dist(row, mean, inv_cov):
        diff = row - mean
        return np.sqrt(np.dot(np.dot(diff, inv_cov), diff.T))

    distances = [mahalanobis_dist(row, mean_vector, inv_cov_matrix) for row in data_matrix]
    df_anomaly['Mahalanobis_Distance'] = distances

    threshold = np.percentile(distances, 99)
    df_anomaly['Anomaly'] = df_anomaly['Mahalanobis_Distance'] > threshold

    final_output = output_dir / "anomaly_results.csv"
    df_anomaly.to_csv(final_output, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(df_anomaly['Mahalanobis_Distance'].values, label='Mahalanobis Distance', color='blue')
    plt.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold ({threshold:.2f})')
    plt.title('Sensor Anomaly Detection - Baseline Mode')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig_dir / "pump_anomaly_detection.png")
    plt.close()

    logger.info(f"[PUMP] Baseline completed. All artifacts saved in: {output_dir}/")
    return final_output


# ==============================================================================
# SECTION 4: BASELINE ROUTER  
# ==============================================================================
def run_baseline(config_path: str) -> Path:
    """
    Router that executes the correct baseline script based on the dataset name.
    """
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset = cfg.get("name", "").lower()
    logger.info(f"[{dataset.upper()}] Running Baseline Router...")

    if dataset == "iot":
        return run_iot_baseline(config_path)
    elif dataset == "metro":
        return run_metro_baseline(config_path)
    elif dataset == "pump":
        return run_pump_baseline(config_path)
    else:
        raise ValueError(f"No baseline script found for dataset: {dataset}")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(message)s'
    )

    project_root = Path(__file__).resolve().parent.parent.parent
    configs = ["iot.json", "metro.json", "pump.json"]

    for cfg_file in configs:
        cfg_path = project_root / "configs" / cfg_file
        if cfg_path.exists():
            try:
                output = run_baseline(str(cfg_path))
                print(f"Success! Baseline saved at: {output}")
            except Exception as e:
                logger.error(f"Failed to process {cfg_file}: {e}")
        else:
            logger.warning(f"Config not found: {cfg_path}")