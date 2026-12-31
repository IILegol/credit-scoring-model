"""Оценка качества модели прогнозирования дефолта."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(y_true, y_proba, threshold=0.5):
    """Расчет метрик бинарной классификации."""

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)

    # Проверяем размерность входных данных
    if y_true.ndim != 1 or y_proba.ndim != 1:
        raise ValueError("Ожидаются одномерные массивы")

    if len(y_true) == 0:
        raise ValueError("Получены пустые массивы")

    if len(y_true) != len(y_proba):
        raise ValueError("Размеры массивов не совпадают")

    # Проверяем корректность целевой переменной
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Целевая переменная должна содержать 0 и 1")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Для расчета ROC-AUC необходимы оба класса")

    # Проверяем прогнозируемые вероятности
    if not np.isfinite(y_proba).all():
        raise ValueError("Вероятности содержат некорректные значения")

    if np.any((y_proba < 0) | (y_proba > 1)):
        raise ValueError("Вероятности должны находиться в диапазоне от 0 до 1")

    if not 0 <= threshold <= 1:
        raise ValueError("Некорректный порог классификации")

    # Преобразуем вероятности в классы
    y_pred = (y_proba >= threshold).astype(int)

    # Рассчитываем площади под кривыми
    roc_auc = roc_auc_score(y_true, y_proba)

    precision_curve, recall_curve, _ = precision_recall_curve(
        y_true,
        y_proba,
    )

    pr_auc = auc(recall_curve, precision_curve)

    # Формируем словарь метрик
    metrics = {
        "roc_auc": float(roc_auc),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pr_auc": float(pr_auc),
        "gini": float(2 * roc_auc - 1),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }

    return metrics
