from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_baseline_runs_and_produces_output(project_root, name):
    """For each dataset: the router dispatches correctly and produces the expected output file."""
    from baseline import run_baseline

    cfg_path = project_root / "configs" / f"{name}.json"
    if not cfg_path.exists():
        pytest.skip(f"[{name}] config not found")

    # Check if the previous stage (Data_Validation) output exists
    validated_data = project_root / "out" / name / "5_validated" / "validated_windowed.csv"
    if not validated_data.exists():
        pytest.skip(f"[{name}] validated input missing (run Data_Validation first)")

    # Expected output filename based on the dataset
    expected_files = {
        "iot": "reference_with_flags.csv",
        "metro": "sensor_baseline_healthy.csv",
        "pump": "anomaly_results.csv"
    }

    try:
        out = run_baseline(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] baseline stage failed with error: {e}")

    out_path = Path(out)
    
    # 1. Check if output exists and has the correct name
    assert out_path.exists(), f"[{name}] baseline output file missing"
    assert out_path.name == expected_files[name], (
        f"[{name}] wrong output file. Expected {expected_files[name]}, got {out_path.name}"
    )

    # 2. Check if output is not empty
    df = pd.read_csv(out_path, nrows=10)  # Read only first 10 rows to save memory
    assert not df.empty, f"[{name}] baseline output is empty"