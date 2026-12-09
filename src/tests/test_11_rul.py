from pathlib import Path
import pandas as pd
import pytest

@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_rul_predictor_integration(project_root, name):
    """
    Integration test for RUL Predictor.
    Ensures the pipeline generates valid remaining useful life predictions.
    """
    from rul_predictor import run_rul_prediction

    cfg_path = project_root / "configs" / f"{name}.json"
    
    # Check prerequisites (Stage 2 and Stage 3 outputs)
    train_dir = project_root / "out" / name / "9_train"
    if not (train_dir / f"{name}_test_errors.npy").exists():
        pytest.skip(f"[{name}] Missing Stage 2 training outputs")

    try:
        out_csv = run_rul_prediction(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] RUL prediction failed: {e}")

    out_path = Path(out_csv)
    assert out_path.exists(), f"[{name}] RUL output CSV missing"
    
    df = pd.read_csv(out_path)
    if df.empty:
        pytest.skip(f"[{name}] No anomaly clusters found to predict RUL")

    # 1. Check output columns
    expected_cols = ["cluster_id", "detection_time", "predicted_ttf_hours", "status"]
    for col in expected_cols:
        assert col in df.columns, f"[{name}] Missing column: {col}"

    # 2. Check logical validity
    assert (df["cluster_id"] > 0).all(), f"[{name}] Cluster IDs must be positive"
    
    # 3. Ensure predicted hours are positive if status is 'Degrading'
    degrading = df[df["status"] == "Degrading"]
    if not degrading.empty:
        assert (degrading["predicted_ttf_hours"] >= 0).all(), f"[{name}] Degrading status has negative TTF!"