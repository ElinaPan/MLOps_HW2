import os
from typing import Mapping, Tuple, List

import joblib
import pandas as pd

# Ожидаемые признаки (порядок должен совпадать с тем, как обучали модель)
EXPECTED_FEATURES: List[str] = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

# Имена классов для числовых меток 0/1/2
CLASS_NAMES: List[str] = ["setosa", "versicolor", "virginica"]


class ModelRunner:
    """
    Обёртка для инференса модели на ирисах Фишера.

    - Ждёт 4 признака: sepal_length, sepal_width, petal_length, petal_width;
    - Проверяет, что все обязательные признаки присутствуют;
    - Делает предсказание класса и confidence;
    - Возвращает метку класса в виде строки: "setosa" / "versicolor" / "virginica".
    """

    def __init__(self, model_path: str, version: str | None = None) -> None:
        """
        Загрузка модели с диска и сохранение версии.
        model_path — путь к model.pkl (берётся из переменной окружения MODEL_PATH).
        version    — версия модели (по умолчанию из MODEL_VERSION).
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Модель не найдена по пути: {model_path}")

        # Загружаем обученную модель (scikit-learn, сохранённую через joblib)
        self.model = joblib.load(model_path)

        # Версию берём из аргумента или из переменной окружения MODEL_VERSION
        self.version = version or os.getenv("MODEL_VERSION", "v1.0.0")

    def _prepare_df(self, features: Mapping[str, float]) -> pd.DataFrame:
        """
        Преобразует словарь признаков в DataFrame и
        проверяет, что присутствуют все обязательные признаки.

        Если какого-то признака не хватает — выбрасывает ValueError.
        """
        # Превращаем dict{name -> value} в DataFrame из одной строки
        df = pd.DataFrame([features])

        # Проверяем, что все обязательные признаки есть во входе
        missing = set(EXPECTED_FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f"Отсутствуют признаки: {sorted(missing)}")

        # Оставляем только нужные признаки и упорядочиваем столбцы
        df = df.loc[:, EXPECTED_FEATURES]
        return df

    def _map_label(self, y) -> str:
        """
        Преобразует предсказание модели в человекочитаемую строку.

        Если модель возвращает числовые метки 0/1/2 — маппим через CLASS_NAMES.
        Если формат другой — просто приводим к строке.
        """
        try:
            idx = int(y)
            if 0 <= idx < len(CLASS_NAMES):
                return CLASS_NAMES[idx]
        except Exception:
            # если не получилось интерпретировать как int — падаем в fallback ниже
            pass

        # fallback: просто привести к строке
        return str(y)

    def predict(self, features: Mapping[str, float]) -> Tuple[str, float]:
        """
        Выполняет предсказание для одного объекта.

        На вход:
            features — словарь признаков {name: value}.

        На выход:
            (prediction, confidence):
                prediction — строковая метка класса,
                confidence — максимальная прогнозная вероятность (0..1).
        """
        # Готовим корректный DataFrame с нужными признаками
        df = self._prepare_df(features)

        # Сырое предсказание модели
        y_raw = self.model.predict(df)[0]
        prediction = self._map_label(y_raw)

        # Пытаемся вычислить confidence по predict_proba
        try:
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(df)[0]
                confidence = float(max(proba))
            else:
                confidence = 1.0
        except Exception:
            # Если что-то пошло не так, не валим сервис, а возвращаем 1.0
            confidence = 1.0

        return prediction, confidence