from typing import Iterable
from ml_grpc_service import model_pb2


class ValidationError(Exception):
    """
    Кастомное исключение для ошибок валидации входных признаков.
    Используется, чтобы отличать ошибки пользователя от внутренних ошибок сервера.
    """
    pass


def features_to_dict(features: Iterable[model_pb2.Feature]) -> dict[str, float]:
    """
    Преобразует признаки из gRPC-запроса (repeated Feature)
    в обычный словарь формата {name: value}.

    Здесь выполняется базовая валидация:
    - имя признака не должно быть пустым;
    - имена признаков не должны повторяться;
    - список признаков не должен быть пустым.
    """
    data: dict[str, float] = {}

    for f in features:
        # Проверяем, что имя признака не пустое
        if not f.name:
            raise ValidationError("Empty feature name")

        # Проверяем, что нет дубликатов признаков
        if f.name in data:
            raise ValidationError(f"Duplicate feature: {f.name}")

        # Сохраняем значение как float (на случай, если тип был другой)
        data[f.name] = float(f.value)

    # Проверяем, что вообще хоть что-то передали
    if not data:
        raise ValidationError("No features provided")

    return data