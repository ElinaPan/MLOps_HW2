import os
from concurrent import futures

import grpc

from ml_grpc_service import model_pb2, model_pb2_grpc
from ml_grpc_service.server.inference import ModelRunner
from ml_grpc_service.server.validation import features_to_dict, ValidationError

# Переменные окружения
MODEL_PATH = os.getenv("MODEL_PATH", "ml_grpc_service/models/model.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
PORT = int(os.getenv("PORT", "50051"))


class PredictionService(model_pb2_grpc.PredictionServiceServicer):
    def __init__(self) -> None:
        # Загружаем модель один раз при старте сервера
        self.runner = ModelRunner(MODEL_PATH, version=MODEL_VERSION)

    def Health(self, request, context):
        """
        Простой health-check: возвращает статус и версию модели.
        """
        return model_pb2.HealthResponse(
            status="ok",
            model_version=self.runner.version,
        )

    def Predict(self, request, context):
        """
        Обработка запроса на предсказание:
        - валидируем признаки;
        - вызываем модель;
        - возвращаем prediction, confidence и версию модели.
        """
        try:
            # Преобразуем repeated Feature -> dict[name -> value]
            feats = features_to_dict(request.features)

            # Предсказание через ModelRunner
            pred, conf = self.runner.predict(feats)

            return model_pb2.PredictResponse(
                prediction=pred,
                confidence=conf,
                model_version=self.runner.version,
            )

        # Ошибки валидации входных данных → INVALID_ARGUMENT
        except (ValidationError, ValueError) as ve:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(ve))
            return model_pb2.PredictResponse()

        # Любые другие ошибки → INTERNAL
        except Exception as e:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"internal error: {e}")
            return model_pb2.PredictResponse()


def serve() -> None:
    """
    Запуск gRPC-сервера на указанном порту.
    """
    options = [
        ("grpc.max_send_message_length", 50 * 1024 * 1024),
        ("grpc.max_receive_message_length", 50 * 1024 * 1024),
    ]

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=MAX_WORKERS),
        options=options,
    )

    model_pb2_grpc.add_PredictionServiceServicer_to_server(
        PredictionService(),
        server,
    )

    server.add_insecure_port(f"[::]:{PORT}")
    server.start()
    print(f"gRPC server started on :{PORT}, model={MODEL_PATH}, version={MODEL_VERSION}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()