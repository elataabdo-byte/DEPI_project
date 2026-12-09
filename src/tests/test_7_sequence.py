from pathlib import Path
import numpy as np
import pytest

@pytest.mark.parametrize("name", ["iot", "metro", "pump"])
def test_sequence_dimensions(project_root, name):
    """Verify that the generated sequences match the expected 3D shape and lengths."""
    seq_dir = project_root / "out" / name / "8_sequences" / name
    
    x_train_path = seq_dir / f"{name}_seq_train.npy"
    y_train_path = seq_dir / f"{name}_seq_train_gt.npy"

    if not (x_train_path.exists() and y_train_path.exists()):
        pytest.skip(f"[{name}] Sequence files missing. Run sequence.py first.")

    X_train = np.load(x_train_path)
    y_train = np.load(y_train_path)

    # Check 3D shape: (samples, sequence_length, features)
    assert X_train.ndim == 3, f"[{name}] X_train must be 3D (samples, seq_len, features)"
    
    # Check that X and y have the same number of samples
    assert X_train.shape[0] == y_train.shape[0], (
        f"[{name}] Mismatch in samples: X has {X_train.shape[0]}, y has {y_train.shape[0]}"
    )
    
    # Ensure no NaNs in the generated sequences
    assert not np.isnan(X_train).any(), f"[{name}] X_train contains NaN values!" 