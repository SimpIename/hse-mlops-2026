"""
Скрипт обучения модели для Docker Batch (ДЗ1 п.4).

Читает данные из S3, обучает sklearn Pipeline, сохраняет model.pkl в volume.
Ключи и путь к модели берутся из переменных окружения.
"""

import os
from pathlib import Path

import boto3
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from botocore.client import Config

# Настройки из окружения
ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("ACCESS_KEY")
KEY_ID = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("KEY_ID")
S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/train.csv")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=KEY_ID,
        aws_secret_access_key=ACCESS_KEY,
        region_name="ru-central1",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "virtual"},
        ),
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])

def build_pipeline() -> Pipeline:
    numeric_features = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights",
    ]
    categorical_features = [
        "neighbourhood_cleansed", "property_type", "room_type",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])


def main():
    print("Чтение данных из S3...")
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    print(f"Загружено: {df.shape}")

    target = "price"
    df = df.dropna(subset=[target])
    df = df[df[target] > 0]

    numeric_features = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights",
    ]
    categorical_features = [
        "neighbourhood_cleansed", "property_type", "room_type",
    ]

    df[numeric_features] = df[numeric_features].fillna(df[numeric_features].median())
    df[categorical_features] = df[categorical_features].fillna("Unknown")

    X = df[numeric_features + categorical_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    print("Обучение Pipeline...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Простая проверка на тесте
    score = pipeline.score(X_test, y_test)
    print(f"R² на тесте: {score:.3f}")

    # Сохранение в volume
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")
    print(f"Размер: {MODEL_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
