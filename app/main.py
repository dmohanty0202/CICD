"""
This is the serving layer.

Endpoints:

GET / → health check
GET /model-info → metadata about the saved model
POST /predict → make a prediction

This connects model versioning to API serving.
"""


from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_metadata, predict_single

app = FastAPI(
    title="Iris Model API",
    version="1.0.0",
    description="Simple ML API for CI/CD and model versioning practice.",
)


class IrisRequest(BaseModel):
    sepal_length: float = Field(..., gt=0)
    sepal_width: float = Field(..., gt=0)
    petal_length: float = Field(..., gt=0)
    petal_width: float = Field(..., gt=0)


@app.get("/")
def home():
    return {"message": "Iris Model API is running."}


@app.get("/model-info")
def model_info():
    try:
        return load_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict")
def predict(request: IrisRequest):
    try:
        result = predict_single(
            {
                "sepal length (cm)": request.sepal_length,
                "sepal width (cm)": request.sepal_width,
                "petal length (cm)": request.petal_length,
                "petal width (cm)": request.petal_width,
            }
        )
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc