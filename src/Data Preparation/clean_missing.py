from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULTS = {
    "work_dir": "artifacts",
    "timestamp_col": "timestamp",
    "segment_col": "segment",
    "dup_policy": "none",                 
    "missing_policy": "none",             
    "max_missing_col_fraction": 0.9,
    "protect_cols": [],
    "leftover_policy": "global_stat",     
    "frozen_min_duration_minutes": 5,
    "frozen_sensor_cols": [],             
    "frozen_action": "flag",              
}

FROZEN_FLAG_COL = "frozen_logger_flag"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    # Find project root dynamically (cleaner.py -> stage1 -> src -> project_root)
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(path, "r", encoding="utf-8-sig") as f:
        cfg = {**DEFAULTS, **json.load(f)}

    # Resolve work_dir relative to project root if it's not absolute
    work = Path(cfg["work_dir"])
    if not work.is_absolute():
        work = project_root / work
    cfg["work_dir"] = str(work)

    # Force the input and output paths for the cleaning stage.
    cfg["input_path"] = str(work / "1_timestamp" / "data_ts_fixed.csv")
    cfg["clean_output_path"] = str(work / "2_clean" / "data_clean.csv") 
    
    return cfg

# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def drop_duplicates(df: pd.DataFrame, ts: str, seg: str | None) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    after_exact = len(df)
    keys = [seg, ts] if seg else [ts]
    df = df.drop_duplicates(subset=keys, keep="first")
    
    logger.info(f"Duplicates removed: {before - after_exact} exact rows, {after_exact - len(df)} repeated timestamps")
    return df

# ---------------------------------------------------------------------------
# Frozen logger detection (Exact Old Logic)
# ---------------------------------------------------------------------------

def _select_frozen_sensor_cols(df: pd.DataFrame, cfg: dict, ts: str, seg: str | None) -> list[str]:
    configured = list(cfg.get("frozen_sensor_cols") or [])
    if configured:
        missing = [c for c in configured if c not in df.columns]
        if missing:
            raise KeyError(f"Frozen sensor columns not found: {missing}")
        return configured

    excluded = {ts, FROZEN_FLAG_COL}
    if seg:
        excluded.add(seg)
    excluded |= set(cfg.get("protect_cols") or [])

    sensor_cols: list[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if not (pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col])):
            continue
        if df[col].nunique(dropna=True) > 1:
            sensor_cols.append(col)
    return sensor_cols


def detect_frozen_logger(df: pd.DataFrame, cfg: dict, ts: str, seg: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_duration = pd.Timedelta(minutes=cfg["frozen_min_duration_minutes"])
    sensor_cols = _select_frozen_sensor_cols(df, cfg, ts, seg)

    logger.info("========== Frozen Logger Detection ==========")
    logger.info(f"Minimum duration : {min_duration}")
    logger.info(f"Sensor columns   : {sensor_cols if sensor_cols else '[none]'}")

    df = df.copy()
    df[FROZEN_FLAG_COL] = False

    if not sensor_cols:
        logger.info("[info] no usable sensor columns: skipping frozen detection")
        return df, pd.DataFrame(columns=["start_time", "end_time", "duration", "duration_seconds", "repeated_steps"])

    # EXACT OLD LOGIC
    same_as_previous = df[sensor_cols].eq(df[sensor_cols].shift(1)).all(axis=1)
    if len(same_as_previous):
        same_as_previous.iloc[0] = False

    run_id = same_as_previous.ne(same_as_previous.shift(fill_value=False)).cumsum()
    candidate_rows = []
    
    for _, run in df.loc[same_as_previous].groupby(run_id[same_as_previous]):
        if run.empty:
            continue
        first_idx = run.index[0]
        last_idx = run.index[-1]
        
        start_idx = max(df.index.min(), first_idx - 1)
        start_time = df.loc[start_idx, ts]
        end_time = df.loc[last_idx, ts]
        duration = end_time - start_time

        if duration >= min_duration:
            candidate_rows.append({
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'duration_seconds': duration.total_seconds(),
                'repeated_steps': int(len(run)),
            })

    frozen_periods = pd.DataFrame(candidate_rows, columns=[
        'start_time', 'end_time', 'duration', 'duration_seconds', 'repeated_steps'
    ])

    # EXACT OLD FLAGGING LOGIC
    for _, period in frozen_periods.iterrows():
        df.loc[df[ts].between(period['start_time'], period['end_time']), FROZEN_FLAG_COL] = True

    logger.info(f"Candidate frozen-logger periods: {len(frozen_periods)}")
    logger.info(f"Flagged rows: {int(df[FROZEN_FLAG_COL].sum())}")
    logger.info("=============================================\n")

    return df, frozen_periods

# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------

def drop_bad_columns(df: pd.DataFrame, cfg: dict, keep: set[str]) -> pd.DataFrame:
    frac = df.isna().mean()
    bad = [c for c in df.columns if c not in keep and frac[c] > cfg["max_missing_col_fraction"]]
    if bad:
        logger.info(f"Dropping columns missing > {cfg['max_missing_col_fraction']:.0%}: {bad}")
        df = df.drop(columns=bad)
    return df


def fill_missing(df: pd.DataFrame, cfg: dict, ts: str, seg: str | None, keep: set[str]) -> pd.DataFrame:
    policy = cfg["missing_policy"]
    cols = [c for c in df.columns if c not in keep]
    total_before = int(df[cols].isna().sum().sum())

    if policy == "drop_rows":
        df = df.dropna(subset=cols)
    elif policy in ("ffill", "interpolate"):
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]

        def _fill(g: pd.DataFrame) -> pd.DataFrame:
            g = g.copy()
            if policy == "interpolate" and num_cols:
                g[num_cols] = g[num_cols].interpolate(method="linear", limit_direction="both")
            g[cols] = g[cols].ffill().bfill()
            return g

        if seg:
            df = pd.concat([_fill(g) for _, g in df.groupby(seg, sort=False)]).sort_index()
        else:
            df = _fill(df)

        left = int(df[cols].isna().sum().sum())
        lp = cfg["leftover_policy"]

        if left and lp == "global_stat":
            for c in cols:
                if not df[c].isna().any():
                    continue
                if pd.api.types.is_numeric_dtype(df[c]):
                    df[c] = df[c].fillna(df[c].median())
                else:
                    mode = df[c].mode(dropna=True)
                    df[c] = df[c].fillna(mode.iloc[0] if len(mode) else "")
            logger.info(f"Leftover (whole segment empty): {left} filled with column median/mode")
        elif left and lp == "drop_rows":
            df = df.dropna(subset=cols)
            logger.info(f"Leftover (whole segment empty): {left} rows dropped")
        elif left and lp != "none":
            raise ValueError(f"Unknown leftover_policy: {lp}")
    elif policy != "none":
        raise ValueError(f"Unknown missing_policy: {policy}")

    total_after = int(df[cols].isna().sum().sum())
    logger.info(f"Missing values ({policy}): {total_before} -> {total_after}")
    return df

# ---------------------------------------------------------------------------
# ON/OFF -> 1/0
# ---------------------------------------------------------------------------

def replace_on_off(df: pd.DataFrame) -> pd.DataFrame:
    converted_cols: list[str] = []
    for col in df.columns:
        if not (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
            continue
        non_na = df[col].dropna().astype(str).str.strip().str.lower()
        unique_vals = set(non_na.unique())
        if unique_vals and unique_vals.issubset({"on", "off"}):
            df[col] = (df[col].astype("string").str.strip().str.lower().map({"on": 1, "off": 0}))
            converted_cols.append(col)

    if converted_cols:
        logger.info(f"Converted ON/OFF -> 1/0 in columns: {converted_cols}")
    else:
        logger.info("[info] no ON/OFF columns detected")
    return df

# ---------------------------------------------------------------------------
# Main Module Function
# ---------------------------------------------------------------------------

def run_cleaning(config_path: str) -> Path:
    """
    Wrapper function for the pipeline to clean the dataset.
    """
    logger.info(f"Loading cleaning config from {config_path}")
    cfg = load_config(config_path)
    path = Path(cfg["input_path"])

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Loaded {path}  shape={df.shape}")

    ts = cfg["timestamp_col"]
    if ts not in df.columns:
        raise KeyError(f"Timestamp column '{ts}' not found")

    df[ts] = pd.to_datetime(df[ts], errors="coerce")
    invalid_ts = int(df[ts].isna().sum())
    if invalid_ts:
        logger.warning(f"Invalid timestamps: {invalid_ts}")

    df = df.dropna(subset=[ts]).sort_values(ts, kind="stable").reset_index(drop=True)

    seg = cfg["segment_col"] if cfg["segment_col"] in df.columns else None
    if seg is None:
        logger.info("[info] no segment column: treating data as one segment")

    keep = set(cfg["protect_cols"]) | {ts, FROZEN_FLAG_COL} | ({seg} if seg else set())

    # Step 1: duplicates
    if cfg["dup_policy"] == "drop":
        df = drop_duplicates(df, ts, seg)
        df = df.sort_values(ts, kind="stable").reset_index(drop=True)
    elif cfg["dup_policy"] != "none":
        raise ValueError(f"Unknown dup_policy: {cfg['dup_policy']}")

    # Step 2: frozen-logger
    df, frozen_periods = detect_frozen_logger(df=df, cfg=cfg, ts=ts, seg=seg)

    out = Path(cfg["clean_output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    frozen_output = out.parent / "frozen_logger_periods.csv"
    frozen_periods.to_csv(frozen_output, index=False)

    # Step 3: frozen action
    frozen_action = cfg["frozen_action"]
    if frozen_action == "drop":
        before = len(df)
        df = df.loc[~df[FROZEN_FLAG_COL]].copy()
        logger.info(f"Frozen candidate rows removed: {before - len(df)}")
    elif frozen_action != "flag":
        raise ValueError(f"Unknown frozen_action: {frozen_action}. Use 'flag' or 'drop'.")

    # Drop the temporary flag column explicitly and surely
    if FROZEN_FLAG_COL in df.columns:
        df.drop(columns=[FROZEN_FLAG_COL], inplace=True)
        logger.info(f"Dropped temporary column: {FROZEN_FLAG_COL}")

    # Step 4: missing values
    if cfg["missing_policy"] != "none":
        df = drop_bad_columns(df, cfg, keep)
    df = fill_missing(df, cfg, ts, seg, keep)

    # Step 5: ON/OFF -> 1/0
    df = replace_on_off(df)

    # Step 6: save cleaned data
    df.to_csv(out, index=False)
    logger.info(f"Cleaning completed. Saved to {out}. Final shape: {df.shape}")
    
    return out

# ==========================================
# TEST BLOCK (Runs only when clicking Play)
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, 
        format='%(asctime)s | %(levelname)-8s | %(message)s'
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"
    
    config_files = [
         config_dir / "iot.json",
         config_dir / "metro.json",
         config_dir / "pump.json"
    ]
    
    for config_file in config_files:
        print(f"\n{'='*50}")
        print(f"--- Testing Cleaning for: {config_file.name} ---")
        try:
            output_path = run_cleaning(str(config_file))
            print(f"--- Success! Cleaned data saved at: {output_path} ---")
        except Exception as e:
            print(f"--- Error in {config_file.name}: {e} ---")
            
    print(f"\n{'='*50}")
    print("All tests finished.")