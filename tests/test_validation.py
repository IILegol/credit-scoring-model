"""Автоматические тесты проверки качества исходных данных."""

import pandas as pd
import pytest

from src.data.validation import (
    BILLS,
    PAYMENTS,
    STATUSES,
    TARGET,
    build_validation,
    validate_data,
)


@pytest.fixture(scope="module")
def setup():
    """Подготавливаем набор правил Great Expectations."""
    return build_validation()


@pytest.fixture
def sample():
    """Создаем небольшой набор данных для тестирования."""

    return pd.DataFrame(
        {
            "ID": [1, 2],
            "LIMIT_BAL": [20000.0, 100000.0],
            "SEX": [1, 2],
            "EDUCATION": [0, 6],
            "MARRIAGE": [0, 2],
            "AGE": [34, 55],
            **{column: [-2, 0] for column in STATUSES},
            **{column: [-100.0, 300.0] for column in BILLS},
            **{column: [0.0, 150.0] for column in PAYMENTS},
            TARGET: [0, 1],
        }
    )


def test_valid_data(sample, setup):
    """Корректные данные должны успешно проходить проверку."""

    result = validate_data(sample, setup)

    assert result["success"]
    assert result["statistics"]["unsuccessful_expectations"] == 0


@pytest.mark.parametrize(
    "column, value",
    [
        ("ID", 2),
        ("AGE", 150),
        ("LIMIT_BAL", 0),
        ("SEX", 3),
        ("MARRIAGE", 4),
        ("EDUCATION", 7),
        ("PAY_0", -3),
        ("PAY_6", 10),
        ("PAY_AMT1", -1.0),
        ("BILL_AMT2", float("nan")),
        ("BILL_AMT6", float("inf")),
        (TARGET, 2),
    ],
)
def test_invalid_value(sample, setup, column, value):
    """Проверяем обнаружение недопустимых значений."""

    sample.loc[0, column] = value

    result = validate_data(sample, setup)

    assert not result["success"]
    assert column in {item["column"] for item in result["failures"]}


def test_wrong_type(sample, setup):
    """Проверяем обнаружение некорректного типа данных."""

    sample["AGE"] = sample["AGE"].astype("float64")

    result = validate_data(sample, setup)

    assert not result["success"]
    assert any(item["column"] == "AGE" for item in result["failures"])


def test_missing_column(sample, setup):
    """Проверяем отсутствие обязательного столбца."""

    result = validate_data(
        sample.drop(columns=["AGE"]),
        setup,
    )

    assert not result["success"]
    assert result["missing"] == ["AGE"]


def test_extra_column(sample, setup):
    """Проверяем появление неизвестного столбца."""

    result = validate_data(
        sample.assign(extra=1),
        setup,
    )

    assert not result["success"]
    assert result["extra"] == ["extra"]


def test_empty_table(sample, setup):
    """Пустой набор данных не должен проходить проверку."""

    result = validate_data(sample.iloc[:0], setup)

    assert not result["success"]
