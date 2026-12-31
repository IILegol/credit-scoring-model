"""Проверка подготовки CSV, валидации и предобработки модели."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from src.data import make_dataset, validation
from src.features.build_features import BILLS, PAYMENTS, STATUSES
from src.models.pipeline import create_pipeline

TARGET = "default.payment.next.month"


@pytest.fixture
def clients():
    """Создание тестового набора из 40 клиентов."""

    return pd.DataFrame(
        {
            "ID": range(1, 41),
            "LIMIT_BAL": 50000.0,
            "SEX": [1, 2] * 20,
            "EDUCATION": 2,
            "MARRIAGE": 1,
            "AGE": range(21, 61),
            **{name: 0 for name in STATUSES},
            **{name: 100.0 for name in BILLS + PAYMENTS},
            TARGET: [0, 0, 0, 1] * 10,
        }
    )


@pytest.mark.parametrize(
    "case, code",
    [
        ("valid", 0),
        ("bad_age", 1),
        ("missing", 2),
    ],
)
def test_validation_command(tmp_path, monkeypatch, clients, case, code):
    """Проверка запуска валидации с различными входными данными."""

    raw = tmp_path / "input.csv"
    report = tmp_path / "report.json"
    suite = tmp_path / "suite.json"

    # Добавляем некорректный возраст
    if case == "bad_age":
        clients.loc[0, "AGE"] = 150

    # Имитируем отсутствие файла в одном из сценариев
    if case != "missing":
        clients.to_csv(raw, index=False)

    # Перенаправляем результаты во временную директорию
    monkeypatch.setattr(
        validation,
        "SUITE_FILE",
        suite,
    )

    # Передаем аргументы командной строки
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validation",
            "--input",
            str(raw),
            "--report",
            str(report),
        ],
    )

    assert validation.main() == code

    result = json.loads(report.read_text(encoding="utf-8"))

    assert result["success"] == (code == 0)

    if case == "valid":

        assert result["rows"] == len(clients)

        assert result["statistics"]["unsuccessful_expectations"] == 0

        assert json.loads(suite.read_text(encoding="utf-8"))["expectations"]

    elif case == "bad_age":

        assert any(item["column"] == "AGE" for item in result["failures"])

    else:

        assert result["error"] == "FileNotFoundError"


def test_prepare_files(tmp_path, monkeypatch, clients):
    """Проверка сохранения обучающей и тестовой выборок."""

    raw = tmp_path / "input.csv"

    clients.to_csv(raw, index=False)

    original = raw.read_bytes()

    # Используем отдельную конфигурацию разбиения
    config = {
        "prepare": {
            "test_size": 0.25,
            "random_state": 42,
        }
    }

    (tmp_path / "params.yaml").write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    # Изолируем тест от реальных данных проекта
    monkeypatch.setattr(
        make_dataset,
        "ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        make_dataset,
        "RAW",
        raw,
    )

    make_dataset.main()

    folder = tmp_path / "data/processed"

    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")

    # Проверяем размеры полученных выборок
    assert train.shape == (30, 24)
    assert test.shape == (10, 24)

    # Исходный файл должен остаться неизменным
    assert raw.read_bytes() == original

    # Проверяем сохранность всех наблюдений
    restored = pd.concat([train, test]).sort_values("AGE").reset_index(drop=True)

    pd.testing.assert_frame_equal(
        restored,
        clients.drop(columns="ID"),
    )


def test_unseen_category(clients):
    """Проверка обработки категории, отсутствовавшей при обучении."""

    x = clients.drop(columns=["ID", TARGET])

    model = create_pipeline(LogisticRegression(max_iter=1000))

    model.fit(x, clients[TARGET])

    # При обучении встречался только код семейного положения 1
    # Для прогнозирования используем допустимый код 3
    new = x.iloc[:3].assign(MARRIAGE=3)

    batch = model.predict_proba(new)

    single = model.predict_proba(new.iloc[:1])

    assert batch.shape == (3, 2)

    assert np.isfinite(batch).all()

    # Сумма вероятностей классов должна равняться единице
    np.testing.assert_allclose(
        batch.sum(axis=1),
        1.0,
    )

    # Сравниваем одиночное и пакетное прогнозирование
    np.testing.assert_allclose(
        single,
        batch[:1],
    )
