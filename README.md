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
├── requirements.txt
├── docker-compose.yaml
├── notebooks/                 # Все Jupyter-ноутбуки
│   ├── 01_training.ipynb      # Обучение модели (ДЗ1 п.2)
│   ├── 02_pipeline.ipynb      # Pipeline + сохранение model.pkl (ДЗ1 п.3)
│   └── 03_mlflow.ipynb        # MLflow (ДЗ2)
├── src/                      # Python-скрипты
│   ├── train.py              # Обучение в контейнере (ДЗ1 п.4)
│   └── api.py                # FastAPI-сервис (ДЗ1 п.5)
├── docker/
│   ├── Dockerfile             # Образ для batch-обучения
│   └── Dockerfile.api         # Образ для API
├── models/                   # сюда монтируется volume (model.pkl)
├── tests/                    # pytest-тесты
├── .github/workflows/
│   └── tests.yml              # CI: pytest на push и pull_request
├── app.py                    # Streamlit (ДЗ2 п.4)
└── data/                     # локальные данные (опционально, в .gitignore)
```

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

Или файл `.env` (тоже в `.gitignore`):

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/train.csv
```

## Запуск ноутбуков

```bash
pip install -r requirements.txt jupyter

jupyter lab notebooks/01_training.ipynb
jupyter lab notebooks/02_pipeline.ipynb
```

## Docker Batch (пункт 4)

Контейнер обучает модель и сохраняет `model.pkl` в volume `./models`.

```bash
docker build -f docker/Dockerfile -t mlops-train .

docker run --rm \
  -v $(pwd)/models:/models \
  --env-file .env \
  mlops-train
```

После запуска в папке `models/` появится `model.pkl`.

## Docker API (пункт 5)

Сервис загружает `model.pkl` из volume и отдаёт предсказания.

```bash
# Поднять сервис (нужен уже обученный model.pkl в ./models)
docker compose up --build
```

### Пример запроса (curl)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5,
    "longitude": -0.12,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

### Пример на Python

```python
import requests

resp = requests.post(
    "http://localhost:8000/predict",
    json={
        "latitude": 51.5,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    },
)
print(resp.json())
```

Документация API: http://localhost:8000/docs

## Тесты и CI (ДЗ2 п.2–3)

Локально, без S3, Docker и полного обучения:

```bash
pip install -r requirements.txt
pytest
```

GitHub Actions (`.github/workflows/tests.yml`) запускает тот же `pytest` на каждый `push` и `pull_request`. Секреты S3 не нужны. Статус смотри во вкладке Actions.

## Streamlit (ДЗ2 п.4)

Локальный интерфейс сравнения предсказаний. Docker и обращение к API не нужны.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Загрузите два CSV с колонкой предсказаний (`predicted_price` или любая числовая) либо оставьте демо-выборки. Приложение показывает число объектов, статистики, плотность распределения и boxplot.

## Порядок работы с репозиторием

Каждая часть ДЗ разрабатывается в отдельной ветке от актуального `main`, затем создаётся Pull Request и выполняется merge.

Не коммитьте ключи S3, данные и артефакты модели.
