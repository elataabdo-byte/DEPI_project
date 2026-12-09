import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = SRC_DIR.parent
STAGE1_DIR = SRC_DIR / "stage1"

# Allow tests to import stage1 modules directly
sys.path.insert(0, str(STAGE1_DIR))


@pytest.fixture(scope="session")
def project_root():
    """Path to the DEPI_project root (contains configs/ and DataSets/)."""
    return PROJECT_ROOT