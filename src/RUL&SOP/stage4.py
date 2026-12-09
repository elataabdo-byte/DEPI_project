import json
import logging
from pathlib import Path

from rul_predictor import run_rul_prediction
from sop_integration import run_sop_integration

logger = logging.getLogger(__name__)

# Defines the execution order of the pipeline stages
STAGES = ["rul", "sop"]

# Maps stage names to their respective runner functions
STAGE_RUNNERS = {
    "rul": run_rul_prediction,
    "sop": run_sop_integration,
}


def run_stage4(config_path: str) -> dict:
    """
    Orchestrates the sequential Stage 4 pipeline for a single dataset.
    
    Args:
        config_path (str): Path to the dataset JSON configuration file.
        
    Returns:
        dict: A dictionary mapping executed stages to their output paths.
    """
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    dataset_name = config_file.stem.lower()
    logger.info(f"[{dataset_name.upper()}] Starting Stage 4 Pipeline")

    results = {"dataset": dataset_name}
    
    for stage in STAGES:
        logger.info(f"[{dataset_name.upper()}] Executing: {stage}")
        results[stage] = STAGE_RUNNERS[stage](str(config_file))

    logger.info(f"[{dataset_name.upper()}] Stage 4 Pipeline finished.")
    return results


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
        try:
            run_stage4(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Stage 4 failed: {exc}")