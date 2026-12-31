"""Тестирование расчета метрик классификации."""

import numpy as np
import pytest

from src.models.evaluate import calculate_metrics


def test_perfect_predictions():
    """Проверка идеального прогноза."""

    y_true = [0, 0, 1, 1]
    y_proba = [0.0, 0.0, 1.0, 1.0]

    metrics = calculate_metrics(y_true, y_proba)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(1.0)
    assert metrics["brier_score"] == pytest.approx(0.0)


def test_known_metrics():
    """Сравнение с результатами ручного расчета."""

    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.4, 0.35, 0.8]

    metrics = calculate_metrics(y_true, y_proba)

    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(19 / 24)
    assert metrics["gini"] == pytest.approx(0.5)
    assert metrics["brier_score"] == pytest.approx(0.158125)


def test_threshold_change():
    """Проверка влияния порога классификации."""

    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.2, 0.4, 0.8]

    default = calculate_metrics(y_true, y_proba)
    lower = calculate_metrics(y_true, y_proba, threshold=0.4)

    assert default["recall"] == pytest.approx(0.5)
    assert lower["recall"] == pytest.approx(1.0)

    assert default["roc_auc"] == lower["roc_auc"]
    assert default["pr_auc"] == lower["pr_auc"]
    assert default["brier_score"] == lower["brier_score"]


def test_no_positive_predictions():
    """Проверка ситуации без прогнозируемых дефолтов."""

    y_true = [0, 1, 0, 1]
    y_proba = [0.1, 0.2, 0.3, 0.4]

    metrics = calculate_metrics(y_true, y_proba)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


@pytest.mark.parametrize(
    "y_true, y_proba",
    [
        ([], []),
        ([0, 1], [0.1]),
        ([0, 2], [0.1, 0.9]),
        ([0, 0], [0.1, 0.2]),
        ([1, 1], [0.8, 0.9]),
        ([0, 1], [-0.1, 0.9]),
        ([0, 1], [0.1, 1.1]),
        ([0, 1], [0.1, np.nan]),
        ([0, 1], [0.1, np.inf]),
        ([0, 1], [[0.1], [0.9]]),
    ],
)
def test_invalid_input(y_true, y_proba):
    """Проверка обработки некорректных данных."""

    with pytest.raises(ValueError):
        calculate_metrics(y_true, y_proba)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_invalid_threshold(threshold):
    """Проверка недопустимых порогов классификации."""

    with pytest.raises(ValueError):
        calculate_metrics(
            [0, 1],
            [0.1, 0.9],
            threshold=threshold,
        )
