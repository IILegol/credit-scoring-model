"""Мониторинг распределений входных признаков и вероятности дефолта."""

import numpy as np
import pandas as pd

from src.features.build_features import RAW_FEATURES, STATUSES

CATEGORIES = {"SEX", "EDUCATION", "MARRIAGE", *STATUSES}
SCORE = "default_probability"


def calculate_psi(reference, current, categorical=False):
    """Сравнение двух одномерных выборок без пропусков."""
    a, b = (np.asarray(x, dtype=float) for x in (reference, current))
    for x in (a, b):
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
            raise ValueError("Ожидался непустой вектор конечных чисел")

    if categorical:
        # Категории, появившиеся только в одном потоке, тоже участвуют в расчете.
        levels = np.union1d(a, b)
        left, right = (np.searchsorted(levels, x) for x in (a, b))
        size = len(levels)
    elif a.min() == a.max():
        # Выделяем значения ниже эталона, равные ему и выше него.
        left, right = (np.sign(x - a[0]).astype(int) + 1 for x in (a, b))
        size = 3
    else:
        # Границы считаем только по эталону. Правая граница входит в следующий интервал.
        cuts = np.unique(np.quantile(a, np.arange(1, 10) / 10))
        if cuts[0] == a.min():
            cuts[0] = np.nextafter(cuts[0], np.inf)
            cuts = np.unique(cuts)
        left, right = (np.searchsorted(cuts, x, side="right") for x in (a, b))
        size = len(cuts) + 1

    def shares(indices):
        counts = np.bincount(indices, minlength=size) + 0.5
        return counts / counts.sum()

    p, q = shares(left), shares(right)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(reference, current, warning=0.10, critical=0.25):
    """Оценка 23 исходных признаков и PD на общей шкале порогов."""
    if not 0 < warning < critical < np.inf:
        raise ValueError("Пороги должны удовлетворять 0 < warning < critical")
    rows = []
    for name in [*RAW_FEATURES, SCORE]:
        for frame in (reference, current):
            if name not in frame:
                raise ValueError(f"Отсутствует столбец {name}")
            if name == SCORE and not frame[name].between(0, 1).all():
                raise ValueError("Вероятность должна быть от 0 до 1")
        categorical = name in CATEGORIES
        value = calculate_psi(reference[name], current[name], categorical)
        status = "stable"
        if value >= critical:
            status = "drift"
        elif value >= warning:
            status = "warning"
        rows.append(
            {
                "feature": name,
                "kind": "categorical" if categorical else "numeric",
                "psi": value,
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("feature")
