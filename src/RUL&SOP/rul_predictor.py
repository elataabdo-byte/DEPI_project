import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def find_clusters(preds):
    """Finds start and end indices of consecutive 1s in predictions."""
    clusters = []
    in_cluster = False
    start_idx = 0
    
    for i, p in enumerate(preds):
        if p == 1 and not in_cluster:
            in_cluster = True
            start_idx = i
        elif p == 0 and in_cluster:
            in_cluster = False
            clusters.append((start_idx, i - 1))
            
    if in_cluster:
        clusters.append((start_idx, len(preds) - 1))
        
    return clusters


def run_rul_prediction(config_path: str) -> Path:
    """
    Calculates Remaining Useful Life (RUL) using Linear Regression on reconstruction errors.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")

    seq_dir = work_dir / "8_sequences" / dataset_name
    train_dir = work_dir / "9_train"
    split_dir = work_dir / "7_split" / dataset_name
    out_dir = work_dir / "13_rul"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{dataset_name.upper()}] Starting RUL Prediction (Linear Regression)...")

    # 1. Load Data
    errors = np.load(train_dir / f"{dataset_name}_test_errors.npy")
    preds = np.load(train_dir / f"{dataset_name}_test_preds.npy")
    wids = np.load(seq_dir / f"{dataset_name}_seq_test_wid.npy")
    
    with open(train_dir / f"{dataset_name}_threshold.json", "r", encoding="utf-8") as f:
        base_threshold = float(json.load(f)["value"])

    gt_path = seq_dir / f"{dataset_name}_seq_test_gt.npy"
    gt = np.load(gt_path) if gt_path.exists() else None

    meta = pd.read_csv(split_dir / f"{dataset_name}_meta_test.csv", parse_dates=["timestamp"])
    
    # Map window_id to timestamp
    wid_to_idx = {int(wid): idx for idx, wid in enumerate(meta["window_id"].values)}
    timestamps = np.array([meta.iloc[wid_to_idx.get(int(w), 0)]["timestamp"] for w in wids])
    
    # Calculate average time per sequence in hours
    if len(timestamps) > 1:
        time_per_seq_hours = (timestamps[-1] - timestamps[0]).total_seconds() / 3600.0 / (len(timestamps) - 1)
    else:
        time_per_seq_hours = 0.0

    # 2. Setup Parameters
    N_LOOKBACK = 20
    CRITICAL_MULTIPLIER = 3.0
    critical_threshold = base_threshold * CRITICAL_MULTIPLIER

    # 3. Find Prediction Clusters
    clusters = find_clusters(preds)
    results = []

    logger.info(f"[{dataset_name.upper()}] Found {len(clusters)} detection clusters.")

    for cluster_idx, (start_idx, end_idx) in enumerate(clusters):
        if start_idx < N_LOOKBACK:
            logger.warning(f"  Cluster {cluster_idx+1}: Not enough history for regression (starts at {start_idx}). Skipping.")
            continue

        # 4. Linear Regression on last N errors
        y = errors[start_idx - N_LOOKBACK : start_idx]
        x = np.arange(N_LOOKBACK)
        
        # Fit line: y = slope * x + intercept
        slope, intercept = np.polyfit(x, y, 1)

        current_error = errors[start_idx]
        detection_time = timestamps[start_idx]
        
        predicted_ttf_hours = None
        status = "Not Degrading"
        MAX_TTF_HOURS = 168 

        if slope > 0:
            ttf_sequences = (critical_threshold - current_error) / slope
            if ttf_sequences < 0:
                ttf_sequences = 0  # Error already above critical threshold
            predicted_ttf_hours = round(ttf_sequences * time_per_seq_hours, 2)
            status = "Degrading"
            if predicted_ttf_hours > MAX_TTF_HOURS:
                predicted_ttf_hours = MAX_TTF_HOURS 
            
            status = "Degrading"
        # 5. Match with Ground Truth (if available)
        actual_ttf_hours = None
        error_hours = None
        
        if gt is not None and gt.sum() > 0:
            # Find the next GT failure start after our detection
            future_gt = np.where(gt[start_idx:] == 1)[0]
            if len(future_gt) > 0:
                gt_start_idx = start_idx + future_gt[0]
                actual_ttf_hours = round((timestamps[gt_start_idx] - timestamps[start_idx]).total_seconds() / 3600.0, 2)
            if actual_ttf_hours is not None and actual_ttf_hours > MAX_TTF_HOURS:
                    actual_ttf_hours = None 
                    predicted_ttf_hours = None    
                
            if predicted_ttf_hours is not None and actual_ttf_hours is not None:
                    error_hours = round(abs(predicted_ttf_hours - actual_ttf_hours), 2)

        results.append({
            "cluster_id": cluster_idx + 1,
            "detection_time": str(detection_time),
            "current_error": round(float(current_error), 6),
            "slope": round(float(slope), 6),
            "status": status,
            "predicted_ttf_hours": predicted_ttf_hours,
            "actual_ttf_hours": actual_ttf_hours,
            "error_hours": error_hours
        })

    # 6. Save Outputs
    df = pd.DataFrame(results)
    out_csv = out_dir / f"{dataset_name}_rul_predictions.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Summary
    valid_predictions = df.dropna(subset=["predicted_ttf_hours", "actual_ttf_hours"])
    summary = {
        "dataset": dataset_name,
        "total_clusters": len(df),
        "matched_to_failure": len(valid_predictions),
        "mean_absolute_error_hours": round(valid_predictions["error_hours"].mean(), 2) if not valid_predictions.empty else None,
        "predictions": results
    }

    out_json = out_dir / f"{dataset_name}_rul_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"[{dataset_name.upper()}] RUL Prediction completed.")
    logger.info(f"  Total Clusters: {summary['total_clusters']}")
    logger.info(f"  Matched to GT: {summary['matched_to_failure']}")
    if summary["mean_absolute_error_hours"] is not None:
        logger.info(f"  Mean Error (hours): {summary['mean_absolute_error_hours']}")
    
    logger.info(f"  Saved to {out_csv}")
    return out_csv


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_rul_prediction(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] RUL failed: {exc}")