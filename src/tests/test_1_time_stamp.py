from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_timestamp_processing(project_root, name):
    """For each dataset: timestamps parsed, sorted, and segments exist."""
    from time_stamp import run_timestamp_processing

    cfg = project_root / "configs" / f"{name}.json"
    if not cfg.exists():
        pytest.skip(f"[{name}] config not found")

    try:
        out = run_timestamp_processing(str(cfg))
    except FileNotFoundError as e:
        pytest.skip(f"[{name}] raw data missing: {e}")

    out_path = Path(out)
    assert out_path.exists(), f"[{name}] output file missing"

    df = pd.read_csv(out_path)
    assert not df.empty, f"[{name}] output is empty"
    assert "timestamp" in df.columns, f"[{name}] missing timestamp column"
    assert "segment" in df.columns, f"[{name}] missing segment column"

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    assert ts.notna().all(), f"[{name}] unparseable timestamps remain"
    assert ts.is_monotonic_increasing, f"[{name}] timestamps not sorted"
    assert df["segment"].notna().all(), f"[{name}] segment has NaNs"