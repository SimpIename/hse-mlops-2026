"""
Тесты Pipeline и подготовки данных (ДЗ2 п.2).
Запускаются без S3, полного обучения и Docker.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Добавляем корень репозитория
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.train import build_pipeline  # noqa: E402


def make_small_df(n: int = 20) -> pd.DataFrame:
    """Небольшой синтетический датасет для тестов."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 6, n),
        "bathrooms": rng.integers(1, 3, n),
        "bedrooms": rng.integers(1, 4, n),
        "beds": rng.integers(1, 5, n),
        "minimum_nights": rng.integers(1, 7, n),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Camden", "Hackney"], n),
        "property_type": rng.choice(["Apartment", "House", "Condo"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 300, n),
    })


def prepare_data(df: pd.DataFrame):
    """Простая подготовка (аналог train.py)."""
    target = "price"
    df = df.dropna(subset=[target])
    df = df[df[target] > 0]

    numeric = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights",
    ]
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]

    df[numeric] = df[numeric].fillna(df[numeric].median())
    df[categorical] = df[categorical].fillna("Unknown")

    X = df[numeric + categorical]
    y = df[target]
    return X, y


def test_data_preparation():
    """Тест чтения/подготовки данных на небольшом наборе."""
    df = make_small_df(30)
    X, y = prepare_data(df)

    assert len(X) == 30
    assert len(y) == 30
    assert X.shape[1] == 10
    assert not X.isnull().any().any()
    assert (y > 0).all()


def test_pipeline_predictions_count():
    """Тест преобразований и количества предсказаний Pipeline."""
    df = make_small_df(40)
    X, y = prepare_data(df)

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()


def test_pipeline_save_load(tmp_path):
    """Тест сохранения/загрузки Pipeline с совпадением предсказаний."""
    df = make_small_df(25)
    X, y = prepare_data(df)

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    model_path = tmp_path / "model.pkl"
    joblib.dump(pipeline, model_path)

    loaded = joblib.load(model_path)
    assert type(loaded).__name__ == "Pipeline"

    preds_orig = pipeline.predict(X)
    preds_loaded = loaded.predict(X)
    np.testing.assert_allclose(preds_orig, preds_loaded)
