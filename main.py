"""
main.py - Run the Sentinel Vision pipeline and dashboard.

Location
--------
This file lives at the project root:

    DEPI_project/
    ├── main.py           <- this file
    ├── src/              <- pipeline stages
    │   └── pipeline.py
    ├── APP/              <- streamlit application
    │   └── application.py
    ├── configs/
    └── out/

What it does
------------
1. Runs the ML pipeline (`src/pipeline.py`) on all datasets.
2. Launches the Streamlit dashboard (`APP/application.py`).

Usage
-----
    python main.py                  Run pipeline, then dashboard
    python main.py --skip-pipeline  Run dashboard only
    python main.py --pipeline-only  Run pipeline only
"""

import argparse
import subprocess
import sys
from pathlib import Path


# ------------------------------------------------------------------
# Paths (resolved from this file, so it works from any CWD)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR      = PROJECT_ROOT / "src"
APP_DIR      = PROJECT_ROOT / "APP"
OUT_DIR      = PROJECT_ROOT / "out"
CONFIG_DIR   = PROJECT_ROOT / "configs"

PIPELINE_ENTRY = SRC_DIR / "pipeline.py"
APP_ENTRY      = APP_DIR / "application.py"

DATASETS = ["iot", "metro", "pump"]


# ------------------------------------------------------------------
# 1) Pipeline
# ------------------------------------------------------------------
def run_pipeline() -> None:
    """Run src/pipeline.py as a subprocess so imports resolve naturally."""
    if not PIPELINE_ENTRY.exists():
        raise FileNotFoundError(f"Pipeline not found: {PIPELINE_ENTRY}")

    print("=" * 64)
    print("  STEP 1/2 - Running ML pipeline")
    print("=" * 64)

    cmd = [sys.executable, str(PIPELINE_ENTRY)]
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"Pipeline failed with exit code {result.returncode}")


# ------------------------------------------------------------------
# 2) Dashboard
# ------------------------------------------------------------------
def run_dashboard() -> None:
    """Launch APP/application.py via streamlit."""
    if not APP_ENTRY.exists():
        raise FileNotFoundError(f"Dashboard not found: {APP_ENTRY}")

    print("=" * 64)
    print("  STEP 2/2 - Launching Streamlit dashboard")
    print("=" * 64)

    env = {
        **__import__("os").environ,
        "SENTINEL_OUTPUT_BASE": str(OUT_DIR),
    }

    cmd = [sys.executable, "-m", "streamlit", "run", str(APP_ENTRY)]
    try:
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Sentinel Vision pipeline and dashboard."
    )
    parser.add_argument(
        "--skip-pipeline", action="store_true",
        help="Skip the pipeline and launch the dashboard only.",
    )
    parser.add_argument(
        "--pipeline-only", action="store_true",
        help="Run the pipeline only, do not launch the dashboard.",
    )
    args = parser.parse_args()

    if not args.skip_pipeline:
        run_pipeline()

    if not args.pipeline_only:
        run_dashboard()


if __name__ == "__main__":
    main()
