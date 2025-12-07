import grpc
from ml_grpc_service import model_pb2, model_pb2_grpc


def make_stub(addr: str = "localhost:50051"):
    """
    Создаёт gRPC-stub для обращения к PredictionService по указанному адресу.
    По умолчанию подключаемся к локальному серверу на порту 50051.
    """
    # Открываем небезопасный (без TLS) канал к серверу
    channel = grpc.insecure_channel(addr)
    # Оборачиваем канал в stub, через который вызываем методы сервиса (Health, Predict)
    return model_pb2_grpc.PredictionServiceStub(channel)


def health(stub):
    """
    Вызывает метод Health у сервера и печатает статус и версию модели.
    """
    # Формируем пустой запрос HealthRequest (у него нет полей)
    request = model_pb2.HealthRequest()

    # Вызываем удалённый метод Health с таймаутом 2 секунды
    response = stub.Health(request, timeout=2.0)

    # Выводим результат: статус сервиса и версию модели
    print("Health:", response.status, "version:", response.model_version)


def predict(stub):
    """
    Вызывает метод Predict у сервера для одного примера ирисов Фишера
    и печатает предсказание, confidence и версию модели.
    """
    # Собираем список признаков как repeated Feature
   
    features = [
        model_pb2.Feature(name="sepal length (cm)", value=4.1),
        model_pb2.Feature(name="sepal width (cm)",  value=3.8),
        model_pb2.Feature(name="petal length (cm)", value=3.1),
        model_pb2.Feature(name="petal width (cm)",  value=1.2),
    ]

    # Формируем PredictRequest с перечисленными признаками
    request = model_pb2.PredictRequest(features=features)

    # Вызываем удалённый метод Predict с таймаутом 3 секунды
    response = stub.Predict(request, timeout=3.0)

    # Печатаем ответ: предсказанный класс, confidence и версию модели
    print(
        "Prediction:",
        response.prediction,
        "confidence:",
        round(response.confidence, 4),
        "version:",
        response.model_version,
    )


if __name__ == "__main__":
    # Создаём stub для подключения к gRPC-серверу
    stub = make_stub()

    # Проверяем, что сервис живой и модель загружена
    health(stub)

    # Отправляем тестовый запрос на предсказание для одного объекта
    predict(stub)