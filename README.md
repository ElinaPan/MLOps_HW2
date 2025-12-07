# MLOps HW2 — gRPC ML-сервис

Проект по MLOps, в рамках которого реализован минимальный ML‑сервис на gRPC с двумя эндпоинтами `/health` и `/predict` для модели классификации ирисов Фишера.

## Структура проекта

- `ml_grpc_service/`  
  - `protos/model.proto` — описание gRPC API (service `PredictionService`, методы `Health` и `Predict`, сообщения запросов/ответов).  
  - `model_pb2.py`, `model_pb2_grpc.py` — сгенерированный Python‑код для сообщений и сервиса на основе `model.proto`.  
  - `server/` — серверная логика gRPC‑сервиса (загрузка модели, реализация эндпоинтов, инференс).  
  - `server/inference.py` — обёртка над моделью: проверка входных фич и выполнение предсказания с расчётом confidence.  
  - `client/` — пример клиента для вызова `Health` и `Predict`.  
  - `models/model.pkl` — предварительно обученная модель из первой домашней работы.

## Функциональность

- Эндпоинт `Health`:
  - Проверяет доступность сервиса и модели.
  - Возвращает статус и версию модели.

- Эндпоинт `Predict`:
  - Принимает список признаков `features` (имя + значение) для четырёх фич: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`.
  - Выполняет инференс предобученной модели ирисов и возвращает предсказанный класс, уверенность и версию модели.

## Установка и запуск

1. Клонировать репозиторий и перейти в директорию проекта:

```
git clone <url-репозитория>
cd <папка-с-проектом>
```

2. Создать и активировать виртуальное окружение, установить зависимости:

```
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Сгенерировать gRPC‑классы из `model.proto` (если они ещё не сгенерированы):

```
python -m grpc_tools.protoc \
  -I=ml_grpc_service/protos \
  --python_out=ml_grpc_service \
  --grpc_python_out=ml_grpc_service \
  ml_grpc_service/protos/model.proto
```

4. Убедиться, что в `model_pb2_grpc.py` используется относительный импорт `from . import model_pb2 as model__pb2`.

5. Запустить gRPC‑сервер (например, из `ml_grpc_service/server`):

```
python server.py
```

6. В отдельном терминале запустить клиент:

```
python client.py
```