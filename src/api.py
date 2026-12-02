"""
FastAPI-сервис для инференса (ДЗ1 п.5).

Загружает model.pkl из volume и отдаёт предсказание по /predict.
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))

app = FastAPI(title="Airbnb Price Predictor", version="1.0")

model = None


class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    print(f"Модель загружена: {MODEL_PATH}")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: ListingFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    df = pd.DataFrame([features.model_dump()])
    prediction = model.predict(df)[0]
    return {"predicted_price": round(float(prediction), 2)}
