from pathlib import Path
import pandas as pd
import pytest

@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_model_metrics_validity(project_root, name):
    """Verify that the saved metrics are mathematically valid (between 0 and 1)."""
    train_dir = project_root / "out" / name / "9_train"
    metrics_path = train_dir / f"{name}_metrics.csv"
    model_path = train_dir / f"{name}_model.pt"

    if not model_path.exists():
        pytest.skip(f"[{name}] Model missing. Run trainLSTM.py first.")
    
    # If the dataset has no ground truth (e.g., IoT sometimes), metrics.csv might be skipped
    if not metrics_path.exists():
        pytest.skip(f"[{name}] Metrics CSV missing (Dataset might not have ground truth).")

    df_metrics = pd.read_csv(metrics_path)
    
    assert not df_metrics.empty, f"[{name}] Metrics file is empty"
    
    # Check that metrics are valid probabilities
    for col in ["precision", "recall", "f1", "accuracy"]:
        if col in df_metrics.columns:
            val = df_metrics[col].iloc[0]
            assert 0.0 <= val <= 1.0, f"[{name}] Invalid {col} value: {val}"
            assert not pd.isna(val), f"[{name}] {col} is NaN"