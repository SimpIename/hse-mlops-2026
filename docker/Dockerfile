FROM python:3.11-slim

WORKDIR /app

# Зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код
COPY src/ ./src/

# Папка для модели (будет примонтирована как volume)
RUN mkdir -p /models

ENV MODEL_PATH=/models/model.pkl

CMD ["python", "src/train.py"]
