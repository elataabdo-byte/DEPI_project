import json
import logging
from pathlib import Path

from scenario_pipeline import run_scenario_pipeline
from scenario_per_window import run_scenario_per_window
from diagnosis import run_diagnosis

logger = logging.getLogger(__name__)

# Defines the execution order of the pipeline stages
STAGES = ["scenario_params", "scenario_windows", "diagnosis"]

# Maps stage names to their respective runner functions
STAGE_RUNNERS = {
    "scenario_params":  run_scenario_pipeline,
    "scenario_windows": run_scenario_per_window,
    "diagnosis":        run_diagnosis,
}


def run_stage3(config_path: str) -> dict:
    """
    Orchestrates the sequential Stage 3 pipeline for a single dataset.
    """
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    dataset_name = config_file.stem.lower()
    logger.info(f"[{dataset_name.upper()}] Starting Stage 3 Pipeline")

    results = {"dataset": dataset_name}
    
    for stage in STAGES:
        logger.info(f"[{dataset_name.upper()}] Executing: {stage}")
        results[stage] = STAGE_RUNNERS[stage](str(config_file))

    logger.info(f"[{dataset_name.upper()}] Stage 3 Pipeline finished.")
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
            run_stage3(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Stage 3 failed: {exc}")