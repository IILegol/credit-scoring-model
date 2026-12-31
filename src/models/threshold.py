"""Подбор порога классификации по OOF-прогнозам."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.models.evaluate import calculate_metrics

ROOT = Path(__file__).resolve().parents[2]


def select_threshold(y_true, y_proba):
    """Поиск порога, максимизирующего F1-score."""

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        y_proba,
    )

    # Последней точке кривой не соответствует порог
    p = precision[:-1]
    r = recall[:-1]

    # Рассчитываем F1 для всех доступных порогов
    scores = np.divide(
        2 * p * r,
        p + r,
        out=np.zeros_like(p),
        where=(p + r) > 0,
    )

    # При одинаковом F1 выбираем больший порог
    best = np.flatnonzero(
        np.isclose(
            scores,
            scores.max(),
            rtol=0,
            atol=1e-12,
        )
    )

    return float(thresholds[best[-1]])


def main():
    """Определение и сохранение порога классификации."""

    data = pd.read_csv(
        ROOT / "models/selection/oof.csv",
        float_precision="round_trip",
    )

    y = data["target"].to_numpy()
    proba = data["probability"].to_numpy()

    # Рассчитываем метрики при стандартном пороге
    baseline = calculate_metrics(
        y,
        proba,
        threshold=0.5,
    )

    # Подбираем порог по OOF-прогнозам
    threshold = select_threshold(y, proba)

    # Повторно рассчитываем метрики
    selected = calculate_metrics(
        y,
        proba,
        threshold=threshold,
    )

    # Формируем результаты подбора
    result = {
        "criterion": "max_oof_f1",
        "threshold": threshold,
        "rows": len(y),
        "oof_default": baseline,
        "oof_selected": selected,
    }

    # Сохраняем порог для последующего прогнозирования
    path = ROOT / "models/threshold.json"

    path.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("Количество прогнозов:", len(y))
    print("Выбранный порог:", threshold)

    table = pd.DataFrame(
        {
            "Порог 0.5": baseline,
            "Порог по F1": selected,
        }
    )

    print(table.loc[["precision", "recall", "f1", "accuracy"]].round(4))


if __name__ == "__main__":
    main()
