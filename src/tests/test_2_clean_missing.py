import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_cleaning_respects_config(project_root, name):
    """For each dataset: cleaning honors missing_policy, dup_policy, and drops temporary flags."""
    from clean_missing import run_cleaning

    cfg_path = project_root / "configs" / f"{name}.json"
    if not cfg_path.exists():
        pytest.skip(f"[{name}] config not found")

    # Check if the previous stage (time_stamp) output exists
    timestamped_data = project_root / "out" / name / "1_timestamp" / "data_ts_fixed.csv"
    if not timestamped_data.exists():
        pytest.skip(f"[{name}] timestamped input missing (run time_stamp first)")

    try:
        out = run_cleaning(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] cleaning stage failed with error: {e}")

    out_path = Path(out)
    assert out_path.exists(), f"[{name}] output file missing"

    df = pd.read_csv(out_path)
    assert not df.empty, f"[{name}] cleaned output is empty"

    with open(cfg_path, encoding="utf-8-sig") as f:
        conf = json.load(f)

    # 1. Check Missing Values Policy
    policy = conf.get("missing_policy", "none")
    # We exclude timestamp, segment, and protected columns from this check
    protect = set(conf.get("protect_cols", [])) | {"timestamp", "segment"}
    sensor_cols = [c for c in df.columns if c not in protect]

    if policy in ("ffill", "interpolate"):
        remaining_nans = int(df[sensor_cols].isna().sum().sum())
        assert remaining_nans == 0, (
            f"[{name}] {remaining_nans} NaNs remain despite missing_policy='{policy}'"
        )

    # 2. Check Duplicates Policy
    if conf.get("dup_policy") == "drop":
        dups = int(df.duplicated().sum())
        assert dups == 0, f"[{name}] {dups} duplicate rows remain despite dup_policy='drop'"

    # 3. Check that the temporary frozen logger flag was dropped
    assert "frozen_logger_flag" not in df.columns, (
        f"[{name}] temporary 'frozen_logger_flag' was not dropped after cleaning"
    )