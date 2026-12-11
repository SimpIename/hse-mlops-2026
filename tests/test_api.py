"""
Тест FastAPI /predict через TestClient (ДЗ2 п.2).
Не требует реального model.pkl и запущенного сервера.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.api import app  # noqa: E402


def make_dummy_pipeline():
    """Минимальный Pipeline для мока (с кодированием категорий)."""
    numeric = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights",
    ]
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=2, max_depth=2, random_state=42)),
    ])

    X = pd.DataFrame({
        "latitude": [51.5, 51.4, 51.6],
        "longitude": [-0.1, -0.2, -0.05],
        "accommodates": [2, 4, 1],
        "bathrooms": [1.0, 2.0, 1.0],
        "bedrooms": [1.0, 2.0, 1.0],
        "beds": [1.0, 3.0, 1.0],
        "minimum_nights": [1, 2, 1],
        "neighbourhood_cleansed": ["Westminster", "Camden", "Hackney"],
        "property_type": ["Apartment", "House", "Condo"],
        "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
    })
    y = np.array([100.0, 200.0, 80.0])
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient с моделью во временном файле, без /models/model.pkl."""
    model_path = tmp_path / "model.pkl"
    joblib.dump(make_dummy_pipeline(), model_path)
    monkeypatch.setattr("src.api.MODEL_PATH", model_path)
    monkeypatch.setattr("src.api.model", None)
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["model_loaded"] is True


def test_predict(client):
    payload = {
        "latitude": 51.5,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], (int, float))
    assert data["predicted_price"] > 0
