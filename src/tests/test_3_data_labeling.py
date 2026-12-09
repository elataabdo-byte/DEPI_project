import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_labeling_produces_valid_ground_truth(project_root, name):
    """For each dataset: ground_truth is present (if enabled) and contains only 0s and 1s."""
    from data_labeling import run_labeling

    cfg_path = project_root / "configs" / f"{name}.json"
    if not cfg_path.exists():
        pytest.skip(f"[{name}] config not found")

    # Check if the previous stage (clean_missing) output exists
    cleaned_data = project_root / "out" / name / "2_clean" / "data_clean.csv"
    if not cleaned_data.exists():
        pytest.skip(f"[{name}] cleaned input missing (run clean_missing first)")

    try:
        out = run_labeling(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] labeling stage failed with error: {e}")

    out_path = Path(out)
    assert out_path.exists(), f"[{name}] output file missing"

    df = pd.read_csv(out_path)
    assert not df.empty, f"[{name}] labeled output is empty"

    with open(cfg_path, encoding="utf-8-sig") as f:
        conf = json.load(f)

    gt_mode = conf.get("gt_mode", "none")
    
    # 1. If gt_mode is 'none', no ground_truth column should be added
    if gt_mode == "none":
        assert "ground_truth" not in df.columns, (
            f"[{name}] ground_truth column should not exist when gt_mode='none'"
        )
        return

    # 2. If gt_mode is not 'none', ground_truth must exist and be binary
    assert "ground_truth" in df.columns, f"[{name}] missing ground_truth column"
    unique_labels = set(df["ground_truth"].dropna().unique())
    assert unique_labels.issubset({0, 1}), (
        f"[{name}] ground_truth contains invalid values: {unique_labels}. Must be 0 or 1."
    )

    # 3. For 'column' mode, verify the mapping was applied correctly (e.g., Pump)
    if gt_mode == "column":
        raw_col = conf.get("label_col_raw")
        mapping = conf.get("label_map", {})
        
        if raw_col and raw_col in df.columns and mapping:
            for raw_val, expected_label in mapping.items():
                mask = df[raw_col] == raw_val
                if mask.any():
                    actual_labels = set(df.loc[mask, "ground_truth"].unique())
                    assert actual_labels == {expected_label}, (
                        f"[{name}] Label mapping error: '{raw_val}' should map to {expected_label}, "
                        f"but found {actual_labels}"
                    )