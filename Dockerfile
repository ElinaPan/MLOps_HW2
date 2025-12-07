FROM python:3.11-slim

# Переменные окружения для сервиса
ENV PORT=50051 \
    MODEL_PATH=/app/ml_grpc_service/models/model.pkl \
    MODEL_VERSION=v1.0.0 \
    PYTHONUNBUFFERED=1

# Рабочая директория внутри контейнера
WORKDIR /app

# Сначала копируем только requirements.txt, чтобы лучше работал кеш
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Затем копируем весь проект
COPY . .

# Открываем порт для gRPC-сервера
EXPOSE 50051

# Запускаем gRPC-сервер
CMD ["python", "-m", "ml_grpc_service.server.server"]
