import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULTS = {
    "work_dir": "artifacts",
    "timestamp_col": "timestamp",
    "gt_mode": "intervals",
    "gt_col": "ground_truth",
    "events_path": None,
    "events_start_col": "start_time",
    "events_end_col": "end_time",
    "label_col_raw": None,
    "label_map": {},
}

def load_config(path: str) -> dict:
    # Find project root dynamically (data_labeling.py -> stage1 -> src -> project_root)
    project_root = Path(__file__).resolve().parent.parent.parent

    with open(path, "r", encoding="utf-8-sig") as f:
        cfg = {**DEFAULTS, **json.load(f)}
    
    work = Path(cfg["work_dir"])
    if not work.is_absolute():
        work = project_root / work
    cfg["work_dir"] = str(work)

    # Force the input and output paths for the labeling stage
    cfg["labeling_input_path"] = str(work / "2_clean" / "data_clean.csv")
    cfg["labeling_output_path"] = str(work / "3_labeled" / "data_labeled.csv")

    # Resolve events_path relative to project root if it exists
    if cfg.get("events_path"):
        ev_path = Path(cfg["events_path"])
        if not ev_path.is_absolute():
            cfg["events_path"] = str(project_root / ev_path)

    return cfg


def label_failures(sensors_df: pd.DataFrame, failures_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply inclusive failure-event intervals to timestamped rows."""
    ts, gt = cfg["timestamp_col"], cfg["gt_col"]
    s_col, e_col = cfg["events_start_col"], cfg["events_end_col"]
    
    if ts not in sensors_df.columns:
        raise ValueError(f"Sensor data missing column: {ts}")
    missing = {s_col, e_col} - set(failures_df.columns)
    if missing:
        raise ValueError(f"Failure events missing columns: {sorted(missing)}")
        
    data = sensors_df.copy()
    events = failures_df.copy()
    data[ts] = pd.to_datetime(data[ts], errors="raise")
    events[s_col] = pd.to_datetime(events[s_col], errors="raise")
    events[e_col] = pd.to_datetime(events[e_col], errors="raise")
    
    if (events[e_col] < events[s_col]).any():
        raise ValueError("Every failure event must end at or after its start")
        
    data = data.sort_values(ts).reset_index(drop=True)
    data[gt] = 0
    
    for _, event in events.iterrows():
        mask = data[ts].between(event[s_col], event[e_col], inclusive="both")
        data.loc[mask, gt] = 1
        
    if not data.empty and int(data[gt].sum()) == 0:
        raise ValueError("No rows were labeled; check timestamps and failure-event intervals")
    return data


def label_by_column(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Map a raw status column (text) to 0/1 using label_map."""
    raw, gt, mapping = cfg["label_col_raw"], cfg["gt_col"], cfg["label_map"]
    
    if not raw or raw not in df.columns:
        raise ValueError(f"label_col_raw {raw!r} not found in the data")
    if not mapping:
        raise ValueError("label_map is empty in the config")
        
    unknown = set(df[raw].dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Values in '{raw}' missing from label_map: {sorted(unknown)}")
        
    out = df.copy()
    out[gt] = out[raw].map(mapping).astype(int)
    return out


def run_labeling(config_path: str) -> Path:
    """
    Wrapper function for the pipeline to add the ground_truth column.
    """
    logger.info(f"Loading labeling config from {config_path}")
    cfg = load_config(config_path)
    
    inp, outp = Path(cfg["labeling_input_path"]), Path(cfg["labeling_output_path"])
    if not inp.is_file():
        raise FileNotFoundError(f"Input not found: {inp.resolve()}")
        
    logger.info(f"Loading cleaned data from {inp}")
    df = pd.read_csv(inp)
    mode = cfg["gt_mode"]
    original_len = len(df)

    if mode == "intervals":
        if not cfg["events_path"]:
            raise ValueError("gt_mode 'intervals' needs events_path in the config")
        ev = Path(cfg["events_path"])
        if not ev.is_file():
            raise FileNotFoundError(f"Failure-events file not found: {ev.resolve()}")
            
        logger.info(f"Applying interval-based labeling using events from {ev}")
        df = label_failures(df, pd.read_csv(ev), cfg)
        
    elif mode == "column":
        logger.info(f"Applying column-based labeling using '{cfg['label_col_raw']}'")
        df = label_by_column(df, cfg)
        
    elif mode == "none":
        logger.info("gt_mode 'none': no labels available, data passed through unchanged")
    else:
        raise ValueError(f"Unknown gt_mode: {mode}")

    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    
    if mode != "none":
        gt = cfg["gt_col"]
        logger.info(f"Labeling completed. Rows: {original_len} | Abnormal rows: {int(df[gt].sum())}")
    else:
        logger.info(f"Labeling completed. Rows: {original_len} | No labels added.")
        
    logger.info(f"Saved labeled data to {outp}")
    return outp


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
        #  config_dir / "iot.json",
         config_dir / "metro.json",
        #  config_dir / "pump.json"
    ]
    
    for config_file in config_files:
        print(f"\n{'='*50}")
        print(f"--- Testing Labeling for: {config_file.name} ---")
        try:
            output_path = run_labeling(str(config_file))
            print(f"--- Success! Labeled data saved at: {output_path} ---")
        except Exception as e:
            print(f"--- Error in {config_file.name}: {e} ---")
            
    print(f"\n{'='*50}")
    print("All tests finished.")