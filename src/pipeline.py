"""
End-to-End Pipeline Orchestrator.
Runs all stages sequentially for a given dataset configuration.
"""
import logging
import sys
from pathlib import Path
from typing import Dict, Any

# Setup paths for module resolution
SRC_DIR = Path(__file__).resolve().parent
sys.path.append(str(SRC_DIR / "stage1"))
sys.path.append(str(SRC_DIR / "stage2"))
sys.path.append(str(SRC_DIR / "stage3"))
sys.path.append(str(SRC_DIR / "stage4"))
# sys.path.append(str(SRC_DIR / "streaming"))

from stage1.stage1 import run_stage1
from stage2.stage2 import run_stage2
from stage3.stage3 import run_stage3
from stage4 .stage4 import run_stage4
# from streaming.streaming_pipeline import run_streaming_simulation

logger = logging.getLogger(__name__)


def run_pipeline(config_path: str) -> Dict[str, Any]:
    
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    dataset_name = config_file.stem.lower()
    logger.info(f"[{dataset_name.upper()}] Starting End-to-End Pipeline...")

    
    stage1_results = run_stage1(str(config_file))
    stage2_results = run_stage2(str(config_file))
    stage3_results = run_stage3(str(config_file))
    stage4_results = run_stage4(str(config_file))

     
    logger.info(f"[{dataset_name.upper()}] End-to-End Pipeline finished successfully.")

    return {
        "dataset": dataset_name,
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3": stage3_results,
        "stage4": stage4_results,   
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent
    config_dir = project_root / "configs"

    # Define datasets to run (currently set to pump only)
    target_datasets = ["iot.json", "metro.json", "pump.json"]

    for config_name in target_datasets:
        try:
            run_pipeline(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Pipeline failed: {exc}")