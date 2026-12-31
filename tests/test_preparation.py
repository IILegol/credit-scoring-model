"""Проверка разбиения данных и расчета признаков."""

import pandas as pd
import pytest

from src.data.make_dataset import prepare_data
from src.data.validation import TARGET
from src.features.build_features import BILLS, PAYMENTS, STATUSES, build_features


@pytest.fixture
def clients():
    """Создаем тестовый набор из 50 клиентов."""

    return pd.DataFrame(
        {
            "ID": range(1, 51),
            "AGE": list(range(21, 71)),
            "SEX": [1, 2] * 25,
            "EDUCATION": [1, 2, 3, 5, 6] * 10,
            "MARRIAGE": 1,
            "LIMIT_BAL": 10000.0,
            **{col: 0 for col in STATUSES},
            **{col: 0.0 for col in BILLS + PAYMENTS},
            TARGET: [0] * 40 + [1] * 10,
        }
    )


def test_split(clients):
    """Проверяем размеры выборок и сохранение баланса классов."""

    train, test = prepare_data(
        clients,
        test_size=0.2,
        random_state=42,
    )

    assert train.shape == (40, 24)
    assert test.shape == (10, 24)

    assert train[TARGET].sum() == 8
    assert test[TARGET].sum() == 2

    # Каждая исходная строка должна попасть ровно в одну выборку
    restored = pd.concat([train, test]).sort_index()

    pd.testing.assert_frame_equal(
        restored,
        clients.drop(columns="ID"),
    )


def test_reproducibility(clients):
    """Повторное разделение должно давать одинаковые результаты."""

    first = prepare_data(clients, random_state=42)
    second = prepare_data(clients, random_state=42)

    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left, right)


def test_invalid_age_stops_preparation(clients):
    """Некорректные данные должны останавливать подготовку."""

    clients.loc[0, "AGE"] = 150

    with pytest.raises(ValueError, match="Данные не прошли проверку"):
        prepare_data(clients)


def test_features_exclude_id_and_target(clients):
    """Проверяем состав признаков и сохранность исходных данных."""

    original = clients.copy()

    x = build_features(clients)

    assert x.shape == (50, 36)
    assert "ID" not in x
    assert TARGET not in x

    # Исходные данные не должны изменяться
    pd.testing.assert_frame_equal(clients, original)

    # Проверяем обработку отдельного клиента без ID и целевой метки
    one = clients.iloc[[4]].drop(columns=["ID", TARGET])

    pd.testing.assert_frame_equal(
        build_features(one),
        x.iloc[[4]],
    )


def test_categories(clients):
    """Проверяем преобразование категорий и возрастные интервалы."""

    x = build_features(clients)

    # Неизвестные категории образования объединяются
    assert x["EDUCATION"].head().tolist() == [1, 2, 3, 0, 0]

    # Проверяем граничные значения возрастных групп
    ages = x.set_index("AGE")["AGE_GROUP"]

    assert ages.loc[[29, 30, 39, 40, 49, 50, 59, 60]].tolist() == [
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
    ]


def test_delays(clients):
    """Проверяем расчет признаков платежной дисциплины."""

    # Задаем разные сценарии погашения задолженности
    clients.loc[0, STATUSES] = [2, -1, 0, 1, -2, 0]
    clients.loc[1, "PAY_6"] = 3

    x = build_features(clients)

    assert x.loc[0, "DELAY_MONTHS"] == 2
    assert x.loc[0, "MAX_DELAY"] == 2
    assert x.loc[0, "AVG_DELAY"] == pytest.approx(0.5)

    assert x["RECENT_DELAY"].head(3).tolist() == [1, 0, 0]
    assert x["MONTHS_SINCE_DELAY"].head(3).tolist() == [0, 5, 6]


def test_financial_features(clients):
    """Проверяем агрегированные финансовые показатели."""

    # Задаем суммы счетов и платежей с известным результатом
    clients.loc[0, BILLS] = [12000, -600, 0, 600, 0, 0]
    clients.loc[0, PAYMENTS] = [1000, 0, 500, 0, 0, 1500]

    row = build_features(clients).iloc[0]

    assert row["AVG_BILL_AMT"] == 2000
    assert row["MAX_BILL_AMT"] == 12000
    assert row["TOTAL_PAY_AMT"] == 3000
    assert row["AVG_PAY_AMT"] == 500
    assert row["ZERO_PAYMENT_MONTHS"] == 3

    assert row["CREDIT_UTILIZATION"] == pytest.approx(120)
    assert row["AVG_CREDIT_UTILIZATION"] == pytest.approx(20)


@pytest.mark.parametrize("limit", [0, -1000])
def test_invalid_limit(clients, limit):
    """Проверяем обработку недопустимого кредитного лимита."""

    clients.loc[0, "LIMIT_BAL"] = limit

    with pytest.raises(ValueError, match="лимит"):
        build_features(clients)
