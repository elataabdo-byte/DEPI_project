import json
import logging
from pathlib import Path

from eda import run_eda
from time_stamp import run_timestamp_processing
from clean_missing import run_cleaning
from data_labeling import run_labeling
from windowing import run_windowing
from Data_Validation import run_validation
from baseline import run_baseline

logger = logging.getLogger(__name__)

STAGES = ["eda", "timestamp", "clean", "label", "window", "validation", "baseline"]

STAGE_RUNNERS = {
    "eda":        run_eda,
    "timestamp":  run_timestamp_processing,
    "clean":      run_cleaning,
    "label":      run_labeling,
    "window":     run_windowing,
    "validation": run_validation,
    "baseline":   run_baseline,
}


def run_stage1(config_path: str) -> dict:
     
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = config_file.stem.lower()
    reuse_windows = cfg.get("reuse_existing_windows", False)
    work_dir = Path(__file__).resolve().parent.parent.parent / cfg.get("work_dir", f"out/{dataset_name}")

    logger.info(f"[{dataset_name.upper()}] Starting Stage 1 Pipeline")

    results = {"dataset": dataset_name, "reused_windows": reuse_windows}
    
    for stage in STAGES:
        
        if stage == "window" and reuse_windows:
            logger.info(f"[{dataset_name.upper()}] Using pre-computed windowed data (Cache Hit).")
            results[stage] = str(work_dir / "4_windows" / "data_windowed.csv")
            continue
            
        logger.info(f"[{dataset_name.upper()}] Executing: {stage}")
        results[stage] = STAGE_RUNNERS[stage](str(config_file))

    logger.info(f"[{dataset_name.upper()}] Stage 1 Pipeline completed.")
    return results

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    # Execute pipeline sequentially for all datasets
    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_stage1(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Pipeline failed: {exc}")