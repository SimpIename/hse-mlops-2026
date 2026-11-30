# HSE MLOps 2026 · Inside Airbnb

Курсовой проект по ML/DLOps (магистратура «Аналитика больших данных», НИУ ВШЭ, 2026).

## Задача

Разработать воспроизводимый ML-пайплайн для данных Inside Airbnb (Лондон):

- Чтение данных напрямую из S3 (Yandex Cloud)
- Обучение модели классификации/регрессии с помощью `sklearn.pipeline.Pipeline`
- Сериализация модели
- Docker-контейнеры для обучения (batch) и инференса (FastAPI)
- Docker Compose с общим volume
- В дальнейшем: MLflow, тесты (pytest), GitHub Actions CI, Streamlit-приложение

## Данные

- **Источник**: Inside Airbnb (London listings)
- **S3**: `s3://mlops26-course-bucket/prepared/train.csv`
- **Endpoint**: `https://storage.yandexcloud.net`
- **Локальная копия** (опционально, для fallback): `data/train.csv` (не коммитится)

Данные читаются напрямую из S3 через `boto3`. Ключи доступа передаются через переменные окружения или локальный файл `secretkeys.py` (в `.gitignore`).

## Структура проекта

```
.
├── README.md
├── .gitignore
├── notebooks/                 # Все Jupyter-ноутбуки
│   ├── 01_training.ipynb      # Обучение модели (ДЗ1 п.2)
│   ├── 02_pipeline.ipynb      # Pipeline + сохранение model.pkl (ДЗ1 п.3)
│   └── 03_mlflow.ipynb        # MLflow (ДЗ2)
├── src/                      # Python-скрипты обучения и API
├── tests/                    # pytest-тесты
├── docker/                   # Dockerfile'y и compose.yaml
├── .github/workflows/         # GitHub Actions CI
├── app.py                    # Streamlit (ДЗ2)
└── data/                     # локальные данные (опционально, в .gitignore)
```

Все ноутбуки дальнейших шагов также кладутся в `notebooks/`.

## Настройка S3

Необходимые переменные окружения (не коммитить ключи!):

- `AWS_ACCESS_KEY_ID` / `KEY_ID`
- `AWS_SECRET_ACCESS_KEY` / `ACCESS_KEY`
- `S3_ENDPOINT_URL=https://storage.yandexcloud.net`
- `S3_BUCKET=mlops26-course-bucket`
- `S3_KEY=prepared/train.csv`

Локально: создайте `secretkeys.py` в корне репозитория (уже в `.gitignore`):

```python
ACCESS_KEY = "..."
KEY_ID = "..."
```

## Запуск

```bash
# Зависимости
pip install boto3 pandas scikit-learn joblib jupyter

# Ноутбук обучения
jupyter lab notebooks/01_training.ipynb

# Pipeline + сохранение model.pkl
jupyter lab notebooks/02_pipeline.ipynb
```

Для полного пайплайна (после реализации следующих пунктов):

```bash
docker compose up --build
```

## Порядок работы с репозиторием

Каждая часть ДЗ разрабатывается в отдельной ветке от актуального `main`, затем создаётся Pull Request и выполняется merge.

Не коммитьте ключи S3, данные и артефакты модели.
