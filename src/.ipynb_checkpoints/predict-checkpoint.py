""" This file loads:

the saved model,
the metadata file,
and returns a prediction plus the current model version.

That is useful because your API response can now tell you exactly which version made the prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "iris_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Run: python src/train.py"
        )
    return joblib.load(MODEL_PATH)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model metadata not found. Run: python src/train.py"
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def predict_single(features: dict) -> dict:
    model = load_model()
    metadata = load_metadata()

    row = pd.DataFrame([features], columns=metadata["feature_names"])
    prediction_index = int(model.predict(row)[0])
    prediction_label = metadata["target_names"][prediction_index]

    return {
        "prediction_index": prediction_index,
        "prediction_label": prediction_label,
        "model_version": metadata["model_version"],
    }