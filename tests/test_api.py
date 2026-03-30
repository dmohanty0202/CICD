"""
It checks that:

the app starts,
metadata can be read,
predictions work,
and the API exposes the model version.
"""

from fastapi.testclient import TestClient

from app.main import app
from src.train import train_and_save_model

client = TestClient(app)


def setup_module(module):
    train_and_save_model()


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Iris Model API is running."


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "iris_random_forest"


def test_predict():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "prediction_label" in body
    assert body["model_version"] == "1.0.0"