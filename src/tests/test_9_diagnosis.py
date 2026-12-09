from pathlib import Path
import pandas as pd
import pytest

@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_diagnosis_output_integrity(project_root, name):
    """
    Integration test for the diagnosis stage.
    Verifies that the output CSV contains valid predictions and culprit attributions.
    """
    from diagnosis import run_diagnosis

    cfg_path = project_root / "configs" / f"{name}.json"
    if not cfg_path.exists():
        pytest.skip(f"[{name}] config not found")

    # Requires the trained model and test sequences to exist
    train_dir = project_root / "out" / name / "9_train"
    if not (train_dir / f"{name}_model.pt").exists():
        pytest.skip(f"[{name}] trained model missing. Run Stage 2 first.")

    try:
        out_path = run_diagnosis(str(cfg_path))
    except Exception as e:
        pytest.fail(f"[{name}] Diagnosis execution failed: {e}")

    out_path = Path(out_path)
    assert out_path.exists(), f"[{name}] diagnosis output file missing"
    
    df = pd.read_csv(out_path)
    assert not df.empty, f"[{name}] diagnosis output is empty"

    # 1. Verify mandatory columns exist
    expected_cols = ["seq_id", "window_id_start", "prediction", "confidence_level", "culprit_1_sensor"]
    for col in expected_cols:
        assert col in df.columns, f"[{name}] missing required column: {col}"

    # 2. Verify predictions are strictly binary
    assert set(df["prediction"].unique()).issubset({0, 1}), f"[{name}] predictions must be binary (0 or 1)"

    # 3. Verify confidence levels match expected categories
    valid_confidences = {"High", "Medium", "Low"}
    actual_confidences = set(df["confidence_level"].dropna().unique())
    assert actual_confidences.issubset(valid_confidences), (
        f"[{name}] invalid confidence levels found: {actual_confidences}"
    )

    # 4. Verify that if a sequence is predicted as anomalous (1), it has a culprit sensor
    anomalous_rows = df[df["prediction"] == 1]
    if not anomalous_rows.empty:
        assert anomalous_rows["culprit_1_sensor"].notna().all(), (
            f"[{name}] Some anomalous predictions are missing culprit sensor attributions"
        )