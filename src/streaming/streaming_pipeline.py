import json
import logging
import sys
from pathlib import Path

import pandas as pd
import gc
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

 
from Diagnosis_root_cause_analysis import scenario_rules as sr
 

from streaming_detector import StreamingDetector

logger = logging.getLogger(__name__)


def run_streaming_simulation(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    
    split_dir = work_dir / "7_split" / dataset_name
    scenario_dir = work_dir / "10_scenarios"
    diagnosis_dir = work_dir / "11_diagnosis"
    out_dir = work_dir / "12_streaming"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{dataset_name.upper()}] Starting Streaming Simulation...")

    # 1. Load scenario parameters
    model_path = scenario_dir / f"{dataset_name}_scenario_params.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run Stage 3 first.")
    model = sr.load_model(str(model_path))

    # 2. Load diagnosis results to determine the simulation time window
    diag_path = diagnosis_dir / f"{dataset_name}_diagnosis.csv"
    if not diag_path.exists():
        raise FileNotFoundError(f"Diagnosis file not found: {diag_path}. Run Stage 3 Diagnosis first.")
    
    df_diag = pd.read_csv(diag_path).head(100)
    start_time = pd.to_datetime(df_diag["timestamp_start"].min())
    end_time = pd.to_datetime(df_diag["timestamp_end"].max())
    first_window_id = int(df_diag["window_id_start"].min())
    
    logger.info(f"[{dataset_name.upper()}] Simulation window from {start_time} to {end_time}")
    logger.info(f"[{dataset_name.upper()}] Starting Window ID: {first_window_id}")

    # 3. Load and filter test data
    csv_path = split_dir / f"{dataset_name}_test.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Test data not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    df_filtered = df[(df["timestamp"] >= start_time) & (df["timestamp"] <= end_time)].copy()
    
    if df_filtered.empty:
        raise ValueError(f"No data found in the simulation window for {dataset_name}")

    logger.info(f"[{dataset_name.upper()}] Feeding {len(df_filtered)} real readings into the stream...")

    window_sec = cfg.get("window_seconds", 180)
    detector = StreamingDetector(model, window_seconds=window_sec, first_id=first_window_id)

    results = []
    analog_sensors = list(model["sensors"].keys())
    
    # 4. Run streaming simulation
    for row in df_filtered.itertuples(index=False):
        row_dict = row._asdict() 
        
        reading = {s: row_dict.get(s) for s in analog_sensors}
        segment_val = row_dict.get("segment", 0)
        ts_val = row_dict.get("timestamp")
        
        windows = detector.push(reading=reading, segment=segment_val, timestamp=ts_val)
        
        for w in windows:
            results.append(w)

    # Flush remaining buffer
    for w in detector.flush():
        results.append(w)

    # 5. Save results
    out_df = pd.DataFrame(results)
    out_path = out_dir / f"{dataset_name}_streaming_results.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    
    logger.info(f"[{dataset_name.upper()}] Streaming simulation finished. Saved to {out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    target_datasets = ["metro.json", "pump.json", "iot.json"]

    for config_name in target_datasets:
        try:
            run_streaming_simulation(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Streaming failed: {exc}")