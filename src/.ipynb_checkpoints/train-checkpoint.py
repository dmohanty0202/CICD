"""
This file trains the model and saves two things:

iris_model.joblib → the actual trained model
model_metadata.json → the version and model details

That JSON file is the beginning of model versioning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "iris_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


def train_and_save_model() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "iris_random_forest",
        "model_version": "1.0.0",
        "algorithm": "RandomForestClassifier",
        "dataset": "sklearn_iris",
        "accuracy": round(float(accuracy), 4),
        "feature_names": list(X.columns),
        "target_names": iris.target_names.tolist(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(MODEL_PATH.name),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = train_and_save_model()
    print("Training complete.")
    print(json.dumps(result, indent=2))