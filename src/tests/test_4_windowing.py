from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_windowing_assigns_all_rows(project_root, name):
    """For each dataset: every row gets a valid window_id, and index matches row counts."""
    from windowing import run_windowing

    cfg_path = project_root / "configs" / f"{name}.json"
    if not cfg_path.exists():
        pytest.skip(f"[{name}] config not found")

    # Check if the previous stage (data_labeling) output exists
    labeled_data = project_root / "out" / name / "3_labeled" / "data_labeled.csv"
    if not labeled_data.exists():
        pytest.skip(f"[{name}] labeled input missing (run data_labeling first)")

    try:
        out = run_windowing(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] windowing stage failed with error: {e}")

    out_path = Path(out)
    assert out_path.exists(), f"[{name}] windowed output missing"

    # 1. Check the main windowed data
    df = pd.read_csv(out_path)
    assert not df.empty, f"[{name}] windowed output is empty"
    assert "window_id" in df.columns, f"[{name}] missing window_id column"
    assert df["window_id"].notna().all(), f"[{name}] window_id contains NaNs"
    assert df["window_id"].min() >= 1, f"[{name}] window_id should start from 1"

    # 2. Check the windows index file
    idx_path = out_path.parent / "windows_index.csv"
    assert idx_path.exists(), f"[{name}] windows_index.csv missing"

    idx = pd.read_csv(idx_path)
    assert not idx.empty, f"[{name}] windows_index is empty"

    # 3. Data Integrity: The sum of rows in the index must equal total rows in the data
    total_from_index = int(idx["n_rows"].sum())
    assert total_from_index == len(df), (
        f"[{name}] rows mismatch: windows_index says {total_from_index}, "
        f"but data has {len(df)} rows. Some rows were lost or duplicated!"
    )

    # 4. Check that window IDs in the index match the data exactly
    ids_in_data = set(df["window_id"].unique())
    ids_in_index = set(idx["window_id"].unique())
    assert ids_in_data == ids_in_index, (
        f"[{name}] Mismatch in window_id between data and index. "
        f"Data has {len(ids_in_data)}, Index has {len(ids_in_index)}"
    )