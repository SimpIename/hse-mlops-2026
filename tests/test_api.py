"""
Тест FastAPI /predict через TestClient (ДЗ2 п.2).
Не требует реального model.pkl и запущенного сервера.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.api import app, ListingFeatures  # noqa: E402


def make_dummy_pipeline():
    """Минимальный Pipeline для мока."""
    numeric = ["latitude", "longitude", "accommodates",
               "bathrooms", "bedrooms", "beds", "minimum_nights"]
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", "passthrough", categorical),
        ]
    )
    # Простой регрессор на фиксированных данных
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=2, max_depth=2, random_state=42)),
    ])
    # Обучаем на крошечных данных
    X = pd.DataFrame({
        "latitude": [51.5, 51.4],
        "longitude": [-0.1, -0.2],
        "accommodates": [2, 4],
        "bathrooms": [1, 2],
        "bedrooms": [1, 2],
        "beds": [1, 3],
        "minimum_nights": [1, 2],
        "neighbourhood_cleansed": ["Westminster", "Camden"],
        "property_type": ["Apartment", "House"],
        "room_type": ["Entire home/apt", "Private room"],
    })
    y = np.array([100.0, 200.0])
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def client():
    """TestClient с подменённой моделью."""
    dummy = make_dummy_pipeline()
    with patch("src.api.model", dummy):
        with TestClient(app) as c:
            yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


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
