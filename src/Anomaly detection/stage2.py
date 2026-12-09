import json
import logging
from pathlib import Path

from split import run_split
from sequence import run_sequences
from trainLSTM import run_training


STAGES = ["split", "sequence", "train", "metrics"]

STAGE_RUNNERS = {
    "split":    run_split,
    "sequence": run_sequences,
    "train":    run_training
    
}

logger = logging.getLogger(__name__)


def run_stage2(config_path: str, stop_after: str = None) -> dict:
    """
    Orchestrates the sequential Stage 2 pipeline for a single dataset.
    Optionally halts after a specific stage for debugging or validation.
    """
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    dataset_name = config_file.stem.lower()
    logger.info(f"[{dataset_name.upper()}] Starting Stage 2 Pipeline")

    results = {"dataset": dataset_name}
    
    for stage in STAGES:
        logger.info(f"[{dataset_name.upper()}] Executing: {stage}")
        results[stage] = STAGE_RUNNERS[stage](str(config_file))
        
        if stop_after and stage == stop_after:
            logger.info(f"[{dataset_name.upper()}] Stopping early after '{stage}' as requested.")
            break

    logger.info(f"[{dataset_name.upper()}] Stage 2 Pipeline finished.")
    return results


# ==========================================
# TEST BLOCK (Runs only when clicking Play)
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    # For initial testing, the pipeline halts after the sequence generation
    for config_name in [ "metro.json", "pump.json"]:
        try:
            run_stage2(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Stage 2 failed: {exc}")