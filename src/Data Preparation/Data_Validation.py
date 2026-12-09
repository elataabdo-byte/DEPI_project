import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _resolve(path_str: str, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def load_config(path: str) -> dict:
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    work = _resolve(cfg.get("work_dir", "out"), project_root)
    cfg["work_dir"] = str(work)

    cfg["validation_input_path"] = str(work / "4_windows" / "data_windowed.csv")
    cfg["validation_output_path"] = str(work / "5_validated" / "validated_windowed.csv")
    return cfg


def _perform_deep_validation(df: pd.DataFrame, cfg: dict) -> None:
    """
    Performs deep sanity checks on the windowed dataframe.
    Raises ValueError if critical checks fail.
    """
    name = cfg.get("name", "dataset")
    logger.info(f"[{name}] Running deep validation checks...")

    # 1. Missing Values Check (Based on missing_policy)
    missing_policy = cfg.get("missing_policy", "none")
    total_missing = int(df.isna().sum().sum())
    if total_missing > 0:
        if missing_policy in ["ffill", "interpolate", "drop_rows"]:
            raise ValueError(
                f"[{name}] Validation Failed: Found {total_missing} missing values "
                f"even though missing_policy='{missing_policy}' was applied."
            )
        else:
            logger.warning(f"[{name}] Found {total_missing} missing values (policy={missing_policy}).")

    # 2. Infinite Values Check
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = np.isinf(df[numeric_cols]).sum().sum()
    if inf_counts > 0:
        raise ValueError(f"[{name}] Validation Failed: Found {inf_counts} infinite values.")

    # 3. Labels Check (If ground truth is enabled)
    if cfg.get("gt_mode") != "none" and "ground_truth" in df.columns:
        unique_labels = set(df["ground_truth"].dropna().unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(f"[{name}] Validation Failed: ground_truth contains invalid labels {unique_labels}.")

    # 4. Window Integrity Check
    # Ensure every window has a reasonable number of rows (e.g., no empty windows)
    if "window_id" in df.columns:
        rows_per_window = df.groupby("window_id").size()
        if (rows_per_window < 2).any():
            logger.warning(f"[{name}] Found windows with less than 2 rows.")
            
    # 5. Frozen Sensor Check (Constant values within a window)
    # (Optional but good for anomaly detection pipelines)
    analog_cols = [c for c in numeric_cols if c not in ["segment", "window_id", "ground_truth"]]
    if analog_cols:
        # Check if any sensor has zero variance across the whole dataset
        variances = df[analog_cols].var()
        constant_sensors = variances[variances == 0].index.tolist()
        if constant_sensors:
            logger.warning(f"[{name}] Constant sensors detected (zero variance): {constant_sensors}")

    logger.info(f"[{name}] All deep validation checks passed successfully.")


def run_validation(config_path: str) -> Path:
    """
    Final validation stage: acts as a Quality Gate before Stage 2.
    Checks data integrity (NaNs, Infinities, Labels, Windows) and routes it.
    """
    logger.info(f"Loading validation config from {config_path}")
    cfg = load_config(config_path)
    name = cfg.get("name", Path(config_path).stem)

    source = Path(cfg["validation_input_path"])
    target = Path(cfg["validation_output_path"])

    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {source}")

    logger.info(f"[{name}] Loading windowed data for validation: {source}")
    df = pd.read_csv(source)

    # Run the strict checks
    _perform_deep_validation(df, cfg)

    # Generate Summary Report
    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "windows": int(df["window_id"].nunique()) if "window_id" in df.columns else "N/A",
        "segments": int(df["segment"].nunique()) if "segment" in df.columns else "N/A",
        "anomalies": int(df["ground_truth"].sum()) if "ground_truth" in df.columns else "N/A",
    }
    logger.info(f"[{name}] Validation Report: {report}")

    # Route the file
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)
    logger.info(f"[{name}] Validation completed. Routed to: {target}")
    return target


# ==========================================
# TEST BLOCK
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        print(f"\n{'='*50}")
        print(f"--- Validating Stage 1 Output for: {config_name} ---")
        try:
            output_path = run_validation(str(config_dir / config_name))
            print(f"--- Validation Passed! File saved at: {output_path} ---")
        except Exception as exc:
            print(f"--- Validation FAILED for {config_name}: {exc} ---")

    print(f"\n{'='*50}")
    print("All validation operations completed.")