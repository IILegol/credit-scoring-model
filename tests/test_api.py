"""Проверка FastAPI без запущенного сервера и доступа к DVC."""

import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src.api import app as api
from src.features.build_features import BILLS, PAYMENTS, STATUSES
from src.models.pipeline import create_pipeline
from src.models.predict import Predictor


@pytest.fixture
def payload():
    """Корректные данные клиента."""

    return {
        "LIMIT_BAL": 100000.0,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        **{col: 0 for col in STATUSES},
        **{col: 5000.0 for col in BILLS},
        **{col: 1000.0 for col in PAYMENTS},
    }


@pytest.fixture
def threshold():
    return 0.25


@pytest.fixture
def client(tmp_path, monkeypatch, payload, threshold):
    """Создание временной модели и тестового клиента API."""

    # Один дефолт из четырех дает фиксированную вероятность 0.25.
    model = create_pipeline(DummyClassifier(strategy="prior"))

    model.fit(
        pd.DataFrame([payload] * 4),
        [0, 0, 0, 1],
    )

    # Сохраняем модель во временном каталоге
    (tmp_path / "selection").mkdir()

    joblib.dump(
        model,
        tmp_path / "selection/pipeline.joblib",
    )

    # Сохраняем тестовый порог классификации
    (tmp_path / "threshold.json").write_text(
        json.dumps({"threshold": threshold}),
        encoding="utf-8",
    )

    # Загружаем тестовую модель через штатный Predictor
    monkeypatch.setattr(
        api,
        "Predictor",
        lambda: Predictor(tmp_path),
    )

    with TestClient(api.app) as session:
        yield session


def test_health(client):
    """Проверка готовности сервиса."""

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "threshold": 0.25,
    }


@pytest.mark.parametrize(
    "threshold, expected",
    [
        (0.20, 1),
        (0.25, 1),
        (0.30, 0),
    ],
)
def test_threshold(client, payload, threshold, expected):
    """Проверка классификации при разных значениях порога."""

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["default_probability"] == pytest.approx(0.25)
    assert result["default_prediction"] == expected
    assert result["threshold"] == threshold


@pytest.mark.parametrize(
    "field, value",
    [
        ("AGE", 150),
        ("AGE", -10),
        ("AGE", None),
        ("AGE", "35"),
        ("LIMIT_BAL", 0),
        ("LIMIT_BAL", -1000),
        ("SEX", 5),
        ("EDUCATION", 10),
        ("MARRIAGE", 4),
        ("PAY_0", 15),
        ("PAY_AMT1", -500),
        ("ID", 123),
        ("default.payment.next.month", 1),
    ],
)
def test_invalid_input(client, payload, field, value):
    """Проверка отклонения некорректных данных."""

    response = client.post(
        "/predict",
        json={**payload, field: value},
    )

    assert response.status_code == 422

    # Проверяем, что ошибка относится к измененному признаку
    assert any(e["loc"] == ["body", field] for e in response.json()["detail"])


def test_missing_age(client, payload):
    """Проверка отсутствия обязательного признака."""

    payload.pop("AGE")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_empty_request(client):
    """Проверка пустого запроса."""

    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_negative_bill(client, payload):
    """Отрицательный остаток по счету допустим."""

    payload["BILL_AMT1"] = -100.0

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_invalid_threshold(tmp_path):
    """Проверка загрузки некорректного порога."""

    (tmp_path / "threshold.json").write_text(
        '{"threshold": 1.1}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="порог"):
        Predictor(tmp_path)
