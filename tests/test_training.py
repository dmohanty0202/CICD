"""
It checks that training actually produces:

the model file,
the metadata file,
a valid version,
and acceptable accuracy.
"""
from pathlib import Path

from src.train import train_and_save_model


def test_training_creates_artifacts():
    metadata = train_and_save_model()

    project_root = Path(__file__).resolve().parent.parent
    artifacts_dir = project_root / "artifacts"

    assert (artifacts_dir / "iris_model.joblib").exists()
    assert (artifacts_dir / "model_metadata.json").exists()
    assert metadata["model_version"] == "1.0.0"
    assert metadata["accuracy"] > 0.8