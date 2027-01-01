"""Загрузка пайплайна и расчет вероятности дефолта."""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.features.build_features import RAW_FEATURES

# Каталог с обученной моделью
MODELS = Path(__file__).resolve().parents[2] / "models"


class Predictor:
    """Прогнозирование вероятности дефолта клиента."""

    def __init__(self, models_dir=MODELS):

        # Загружаем порог классификации
        path = models_dir / "threshold.json"

        config = json.loads(path.read_text(encoding="utf-8"))

        self.threshold = float(config["threshold"])

        if not 0 <= self.threshold <= 1:
            raise ValueError("Некорректный порог")

        # Загружаем обученный пайплайн
        self.model = joblib.load(models_dir / "selection/pipeline.joblib")

        if list(self.model.classes_) != [0, 1]:
            raise ValueError("Ожидались классы 0 и 1")

    def predict(self, client):
        """Получение вероятности дефолта и прогнозируемого класса."""

        # Сохраняем порядок признаков, использованный при обучении
        x = pd.DataFrame([client])[RAW_FEATURES]

        probability = float(self.model.predict_proba(x)[0, 1])

        # Применяем порог, подобранный по OOF-прогнозам
        return {
            "default_probability": probability,
            "default_prediction": int(probability >= self.threshold),
            "threshold": self.threshold,
        }
