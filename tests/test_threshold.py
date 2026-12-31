"""Проверка выбора порога классификации."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.models.threshold import select_threshold


@pytest.mark.parametrize(
    "y, proba, expected",
    [
        ([0, 0, 1, 1], [0.1, 0.2, 0.4, 0.8], 0.4),
        ([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3], 0.3),
        ([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6], 0.9),
    ],
)
def test_select_threshold(y, proba, expected):
    """Сравнение результата с перебором всех порогов."""

    proba = np.asarray(proba)

    threshold = select_threshold(y, proba)

    assert threshold == pytest.approx(expected)

    # Независимо проверяем максимальное значение F1
    best = max(f1_score(y, proba >= t) for t in np.unique(proba))

    assert f1_score(
        y,
        proba >= threshold,
    ) == pytest.approx(best)
