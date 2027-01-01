"""Проверка расчета PSI без модели, Docker и реальных данных."""

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import RAW_FEATURES
from src.monitoring.drift import SCORE, calculate_psi, drift_report


@pytest.mark.parametrize("categorical", [True, False])
def test_identical_distributions(categorical):
    x = np.arange(100)
    assert calculate_psi(x, x[::-1], categorical) == pytest.approx(0)


def test_known_psi():
    # После сглаживания доли равны 0.75 и 0.25, затем меняются местами.
    value = calculate_psi([1] * 4 + [2], [1] + [2] * 4, categorical=True)
    assert value == pytest.approx(np.log(3))


def test_unseen_category():
    value = calculate_psi([0] * 100, [9] * 100, categorical=True)
    assert np.isfinite(value) and value > 0.25


@pytest.mark.parametrize("value", [-1, 1])
def test_constant_reference(value):
    assert calculate_psi([0] * 100, [value] * 100) > 0.25


def test_repeated_quantiles():
    assert calculate_psi([0] * 99 + [5], [1] * 100) > 0.25


def test_outside_range():
    assert calculate_psi(np.arange(100), np.arange(100) + 1000) > 0.25


@pytest.mark.parametrize("invalid", [[], [np.nan], [np.inf], [[1], [2]]])
def test_invalid_input(invalid):
    with pytest.raises(ValueError):
        calculate_psi(invalid, [1])
    with pytest.raises(ValueError):
        calculate_psi([1], invalid)


@pytest.fixture
def dataset():
    data = pd.DataFrame({name: np.ones(100) for name in RAW_FEATURES})
    data["AGE"] = np.arange(100) % 40 + 20
    data[SCORE] = np.linspace(0.1, 0.9, 100)
    data["ID"] = np.arange(100)
    data["default.payment.next.month"] = 0
    return data


def test_drift_report(dataset):
    changed = dataset.copy()
    changed["AGE"] += 30
    changed["PAY_0"] = 3
    changed[SCORE] = 0.99
    report = drift_report(dataset, changed)
    assert list(report.index) == [*RAW_FEATURES, SCORE]
    assert (report.kind == "categorical").sum() == 9
    assert set(report.index[report.status == "drift"]) == {"AGE", "PAY_0", SCORE}
    assert (report.status == "stable").sum() == 21


def test_threshold_boundaries(dataset):
    changed = dataset.copy()
    changed["AGE"] += 2
    value = calculate_psi(dataset["AGE"], changed["AGE"])
    assert drift_report(dataset, changed, value, 2 * value).loc["AGE", "status"] == "warning"
    assert drift_report(dataset, changed, value / 2, value).loc["AGE", "status"] == "drift"


def test_invalid_thresholds(dataset):
    with pytest.raises(ValueError):
        drift_report(dataset, dataset, 0.3, 0.2)


def test_missing_feature(dataset):
    with pytest.raises(ValueError, match="AGE"):
        drift_report(dataset, dataset.drop(columns="AGE"))


def test_invalid_probability(dataset):
    with pytest.raises(ValueError, match="Вероятность"):
        drift_report(dataset, dataset.assign(default_probability=1.1))
