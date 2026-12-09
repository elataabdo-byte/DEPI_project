from pathlib import Path
import pandas as pd
import pytest

@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_temporal_leakage(project_root, name):
    
    split_dir = project_root / "out" / name / "7_split" / name
    
    train_path = split_dir / f"{name}_train.csv"
    val_path = split_dir / f"{name}_val.csv"
    test_path = split_dir / f"{name}_test.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        pytest.skip(f"[{name}] Split files missing. Run split.py first.")

    df_train = pd.read_csv(train_path, usecols=["timestamp"], parse_dates=["timestamp"])
    df_val = pd.read_csv(val_path, usecols=["timestamp"], parse_dates=["timestamp"])
    df_test = pd.read_csv(test_path, usecols=["timestamp"], parse_dates=["timestamp"])

    assert df_train["timestamp"].max() <= df_val["timestamp"].min(), (
        f"[{name}] Temporal Leakage: Train contains data after Val starts!"
    )
    assert df_val["timestamp"].max() <= df_test["timestamp"].min(), (
        f"[{name}] Temporal Leakage: Val contains data after Test starts!"
    )