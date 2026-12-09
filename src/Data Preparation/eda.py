import json
import logging
import math
from pathlib import Path
from typing import Callable, Iterator, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: saves figures without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Plot settings
# ----------------------------------------------------------------------------
MAX_PLOT_POINTS = 5000      # downsample long series so plotting stays fast
SENSORS_PER_TS_FIG = 6      # sensors stacked in one time-series figure
SENSORS_PER_HIST_FIG = 12   # sensors per distribution figure
HIST_COLS = 3
HEATMAP_ANNOT_MAX = 12      # write correlation numbers only up to this many sensors
FIG_DPI = 120


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _resolve(path_str: str, root: Path) -> Path:
    """Return an absolute path; relative paths are resolved from the project root."""
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def _chunks(seq: Sequence, n: int) -> Iterator[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def _try_plot(label: str, fn: Callable, *args) -> List[Path]:
    """Run a plotting function; a plotting failure must never break the report."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        plt.close("all")
        logger.warning(f"Skipped figure '{label}': {exc}")
        return []


# ----------------------------------------------------------------------------
# Sensor summary (text)
# ----------------------------------------------------------------------------
def _sensor_summary(numeric: pd.DataFrame, sensors: Sequence[str], n_rows: int) -> List[str]:
    lines = ["", "Sensor summary",
             "  sensor | valid | missing % | min | max | mean | std | median "
             "| q1 | q3 | skew | iqr outliers | note"]
    for c in sensors:
        valid = numeric[c].dropna()
        if valid.empty:
            lines.append(f"  {c} | 0 | 100.0% | no valid values")
            continue

        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        note = "constant" if valid.nunique() <= 1 else ""
        miss_pct = (n_rows - len(valid)) / n_rows if n_rows else 0.0

        lines.append(
            f"  {c} | {len(valid):,} | {miss_pct:.1%} | {valid.min():.4g} | {valid.max():.4g} | "
            f"{valid.mean():.4g} | {valid.std():.4g} | {valid.median():.4g} | "
            f"{q1:.4g} | {q3:.4g} | {valid.skew():.3g} | {n_out:,} | {note}"
        )
    return lines


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _plot_timeseries(plot_df: pd.DataFrame, sensors: Sequence[str], fig_dir: Path,
                     intervals: List[Tuple], name: str) -> List[Path]:
    paths = []
    for i, group in enumerate(_chunks(sensors, SENSORS_PER_TS_FIG), 1):
        fig, axes = plt.subplots(len(group), 1, figsize=(14, 2.3 * len(group) + 1),
                                 sharex=True, squeeze=False)
        for ax, c in zip(axes[:, 0], group):
            ax.plot(plot_df["_ts"], plot_df[c], lw=0.8)
            for s, e in intervals:
                ax.axvspan(s, e, color="red", alpha=0.2)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(alpha=0.3)
        if intervals:
            axes[0, 0].legend(handles=[Patch(color="red", alpha=0.2, label="failure interval")],
                              loc="upper right")
        axes[0, 0].set_title(f"[{name}] Sensors over time ({i})")
        axes[-1, 0].set_xlabel("time")
        paths.append(_save(fig, fig_dir / f"sensors_timeseries_{i:02d}.png"))
    return paths


def _plot_distributions(numeric: pd.DataFrame, sensors: Sequence[str], fig_dir: Path,
                        name: str) -> List[Path]:
    paths = []
    for i, group in enumerate(_chunks(sensors, SENSORS_PER_HIST_FIG), 1):
        ncols = min(HIST_COLS, len(group))
        nrows = math.ceil(len(group) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), squeeze=False)
        flat = axes.ravel()
        for ax, c in zip(flat, group):
            ax.hist(numeric[c].dropna(), bins=50)
            ax.set_title(c, fontsize=10)
            ax.grid(alpha=0.3)
        for ax in flat[len(group):]:
            ax.set_visible(False)
        fig.suptitle(f"[{name}] Sensor distributions ({i})")
        paths.append(_save(fig, fig_dir / f"sensors_distributions_{i:02d}.png"))
    return paths


def _plot_missing(missing: pd.Series, n_rows: int, fig_dir: Path, name: str) -> List[Path]:
    pct = (missing / n_rows * 100).sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(pct) + 1)))
    ax.barh(pct.index.astype(str), pct.values)
    ax.set_xlabel("missing %")
    ax.set_title(f"[{name}] Missing values per column")
    ax.grid(alpha=0.3, axis="x")
    return [_save(fig, fig_dir / "missing_values.png")]


def _plot_correlation(numeric: pd.DataFrame, sensors: Sequence[str], fig_dir: Path,
                      name: str) -> List[Path]:
    corr = numeric[list(sensors)].corr()
    n = len(sensors)
    size = max(6, 0.6 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(sensors, rotation=90, fontsize=8)
    ax.set_yticklabels(sensors, fontsize=8)
    if n <= HEATMAP_ANNOT_MAX:
        for r in range(n):
            for c in range(n):
                v = corr.values[r, c]
                if pd.notna(v):
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"[{name}] Sensor correlation")
    return [_save(fig, fig_dir / "sensors_correlation.png")]


def _plot_gaps(ts: pd.Series, diffs: pd.Series, median, mult: float, fig_dir: Path,
               name: str) -> List[Path]:
    x = ts.loc[diffs.index]
    y = diffs.dt.total_seconds()
    step = max(1, len(y) // MAX_PLOT_POINTS)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(x.iloc[::step], y.iloc[::step], lw=0.8)
    ax.axhline(median.total_seconds() * mult, color="red", ls="--",
               label=f"{mult} x median interval")
    ax.set_ylabel("interval (seconds)")
    ax.set_xlabel("time")
    ax.set_title(f"[{name}] Time intervals between samples")
    ax.legend()
    ax.grid(alpha=0.3)
    return [_save(fig, fig_dir / "time_intervals.png")]


def _plot_status(counts: pd.Series, label_col: str, fig_dir: Path, name: str) -> List[Path]:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_ylabel("rows")
    ax.set_title(f"[{name}] Ground truth: {label_col}")
    ax.grid(alpha=0.3, axis="y")
    return [_save(fig, fig_dir / "ground_truth_status.png")]


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def run_eda(config_path: str) -> Path:
    """
    Generates an Exploratory Data Analysis (EDA) report for a given dataset.
    The text report is saved in <work_dir>/EDA/eda_report.txt and the figures
    in <work_dir>/EDA/figures/.
    """
    # 1. Find the project root directory dynamically
    # (eda.py -> stage1 -> src -> project_root)
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(config_path, encoding="utf-8-sig") as f:
        cfg = json.load(f)

    name = cfg.get("name", "dataset")
    ts_col = cfg.get("timestamp_col", "timestamp")
    mult = cfg.get("gap_multiplier", 3.0)

    # 2. Resolve paths relative to the project root, not the terminal
    raw_data_path = _resolve(cfg["raw_input_path"], project_root)
    work_dir = _resolve(cfg.get("work_dir", "artifacts"), project_root)

    out_dir = work_dir / "EDA"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{name}] Loading raw data for EDA from {raw_data_path}")

    # 3. Use the resolved absolute path
    df = pd.read_csv(raw_data_path, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in cfg.get("drop_columns", []) if c in df.columns])

    ts = pd.to_datetime(df[ts_col], errors="coerce")
    diffs = ts.dropna().sort_values().diff().dropna()
    median = diffs.median()
    n_gaps = int((diffs > median * mult).sum())

    missing = df.isna().sum()
    missing = missing[missing > 0]
    numeric = df.select_dtypes("number")

    mode = cfg.get("gt_mode", "none")
    label_col = cfg.get("label_col_raw") if mode == "column" else None

    # Sensors = numeric columns that are not the timestamp or the status label
    sensors = [c for c in numeric.columns if c != ts_col and c != label_col]

    # Failure intervals are loaded once and reused for the report and the figures
    events = None
    intervals: List[Tuple] = []
    if mode == "intervals":
        events_path_str = (cfg.get("events_path") or "").strip()
        if events_path_str:
            events_path = _resolve(events_path_str, project_root)
            if events_path.exists() and events_path.is_file():
                events = pd.read_csv(events_path)
                s = cfg.get("events_start_col", "start_time")
                e = cfg.get("events_end_col", "end_time")
                starts = pd.to_datetime(events[s], errors="coerce")
                ends = pd.to_datetime(events[e], errors="coerce")
                intervals = [(a, b) for a, b in zip(starts, ends) if pd.notna(a) and pd.notna(b)]
            else:
                logger.warning(f"[{name}] events_path '{events_path_str}' not found; skipping failure intervals")
        else:
            logger.info(f"[{name}] gt_mode=intervals but no events_path; GT comes from data column")
    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    logger.info(f"[{name}] Generating figures for {len(sensors)} sensors")
    figures: List[Path] = []

    if sensors:
        plot_df = pd.concat([ts.rename("_ts"), numeric[sensors]], axis=1)
        plot_df = plot_df.dropna(subset=["_ts"]).sort_values("_ts")
        plot_df = plot_df.iloc[::max(1, len(plot_df) // MAX_PLOT_POINTS)]

        figures += _try_plot("timeseries", _plot_timeseries, plot_df, sensors, fig_dir, intervals, name)
        figures += _try_plot("distributions", _plot_distributions, numeric, sensors, fig_dir, name)
        if len(sensors) >= 2:
            figures += _try_plot("correlation", _plot_correlation, numeric, sensors, fig_dir, name)

    if not missing.empty:
        figures += _try_plot("missing", _plot_missing, missing, len(df), fig_dir, name)
    if not diffs.empty:
        figures += _try_plot("gaps", _plot_gaps, ts, diffs, median, mult, fig_dir, name)
    if mode == "column":
        counts = df[label_col].value_counts()
        figures += _try_plot("status", _plot_status, counts, label_col, fig_dir, name)

    # ------------------------------------------------------------------
    # Text report
    # ------------------------------------------------------------------
    lines = [f"EDA report: {name}", ""]
    lines += ["Size",
              f"  rows: {len(df):,}",
              f"  columns: {df.shape[1]}", ""]
    lines += ["Time",
              f"  range: {ts.min()} to {ts.max()}",
              f"  invalid timestamps: {int(ts.isna().sum())}",
              f"  sorted: {ts.dropna().is_monotonic_increasing}",
              f"  median interval: {median}",
              f"  longest gap: {diffs.max()}",
              f"  gaps over {mult} x median: {n_gaps}", ""]
    lines += ["Duplicates and missing",
              f"  duplicate rows: {int(df.duplicated().sum())}",
              f"  duplicate timestamps: {int(ts.duplicated().sum())}",
              f"  missing values: {int(missing.sum())}"]
    lines += [f"    {c}: {n:,} ({n / len(df):.1%})" for c, n in missing.items()]
    lines += ["", "Columns", "  name | type | min | max | mean"]

    for c in df.columns:
        if c in numeric.columns:
            lines.append(f"  {c} | numeric | {numeric[c].min():.4g} | "
                         f"{numeric[c].max():.4g} | {numeric[c].mean():.4g}")
        else:
            lines.append(f"  {c} | text")

    lines += _sensor_summary(numeric, sensors, len(df))

    lines += ["", "Ground truth"]

    if mode == "column":
        lines.append(f"  status column: {cfg['label_col_raw']}")
        lines += [f"    {k}: {v:,}"
                  for k, v in df[cfg["label_col_raw"]].value_counts().items()]
    elif mode == "intervals":
        if events is not None:
            lines.append(f"  failure intervals: {len(events)}")
            lines += [f"    {r[s]} to {r[e]}" for _, r in events.iterrows()]
        else:
            lines.append("  failure intervals: none (GT from data column)")
    lines += ["", "Figures", f"  folder: {fig_dir}"]
    lines += [f"    {p.name}" for p in figures]

    report = out_dir / "eda_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info(f"[{name}] {len(figures)} figures saved to {fig_dir}")
    logger.info(f"[{name}] EDA report successfully saved to {report}")
    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(message)s'
    )

    # Dynamic path to configs folder for testing
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    config_files = [
        config_dir / "iot.json",
        config_dir / "metro.json",
        config_dir / "pump.json"
    ]

    for config_file in config_files:
        print(f"\n{'='*50}")
        print(f"--- Testing EDA for: {config_file.name} ---")
        try:
            output_path = run_eda(str(config_file))
            print(f"--- Success! Report generated at: {output_path} ---")
        except Exception as e:
            print(f"--- Error in {config_file.name}: {e} ---")

    print(f"\n{'='*50}")
    print("All tests finished.")