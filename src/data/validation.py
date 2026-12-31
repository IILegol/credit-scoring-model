"""Проверка исходных данных PD-модели с помощью Great Expectations."""

import argparse
import json
import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd

# Пути к исходным данным и результатам проверки
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/UCI_Credit_Card.csv"
SUITE_FILE = ROOT / "data/expectations/credit_data_suite.json"
REPORT = ROOT / "reports/metrics/validation_report.json"

# Группы признаков исходного датасета
TARGET = "default.payment.next.month"
STATUSES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]

COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *STATUSES,
    *BILLS,
    *PAYMENTS,
    TARGET,
]


def build_validation():
    """Формирование набора правил проверки исходных данных."""

    context = gx.get_context(mode="ephemeral")
    suite = gx.ExpectationSuite(name="credit_data_suite")

    add = suite.add_expectation
    ex = gx.expectations

    # Проверяем структуру и наличие наблюдений
    add(ex.ExpectTableColumnsToMatchSet(column_set=COLUMNS, exact_match=True))
    add(ex.ExpectTableRowCountToBeBetween(min_value=1))

    # Проверяем отсутствие пропусков и типы данных
    for column in COLUMNS:
        add(ex.ExpectColumnValuesToNotBeNull(column=column))

        if column in ["LIMIT_BAL", *BILLS, *PAYMENTS]:
            add(
                ex.ExpectColumnValuesToBeInTypeList(
                    column=column,
                    type_list=["int64", "float64"],
                )
            )
        else:
            add(
                ex.ExpectColumnValuesToBeOfType(
                    column=column,
                    type_="int64",
                )
            )

    # Проверяем идентификаторы клиентов
    add(ex.ExpectColumnValuesToBeUnique(column="ID"))

    add(
        ex.ExpectColumnValuesToBeBetween(
            column="ID",
            min_value=1,
        )
    )

    # Проверяем допустимый возраст
    add(
        ex.ExpectColumnValuesToBeBetween(
            column="AGE",
            min_value=18,
            max_value=100,
        )
    )

    # Допустимые значения категориальных признаков
    allowed = {
        "SEX": [1, 2],
        "EDUCATION": list(range(7)),
        "MARRIAGE": list(range(4)),
        TARGET: [0, 1],
    }

    # Статусы погашения задолженности
    for column in STATUSES:
        allowed[column] = list(range(-2, 10))

    for column, codes in allowed.items():
        add(
            ex.ExpectColumnValuesToBeInSet(
                column=column,
                value_set=codes,
            )
        )

    # Максимальное конечное значение вещественного числа
    limit = sys.float_info.max

    # Кредитный лимит должен быть положительным
    add(
        ex.ExpectColumnValuesToBeBetween(
            column="LIMIT_BAL",
            min_value=0,
            strict_min=True,
            max_value=limit,
        )
    )

    # Отрицательный баланс счета допускается.
    # Суммы внесенных платежей должны быть неотрицательными.
    for column in BILLS + PAYMENTS:
        minimum = -limit if column in BILLS else 0

        add(
            ex.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=minimum,
                max_value=limit,
            )
        )

    # Создаем источник данных Pandas
    source = context.data_sources.add_pandas(name="credit_source")
    asset = source.add_dataframe_asset(name="credit_data")

    definition = asset.add_batch_definition_whole_dataframe(name="all_rows")

    return definition, suite


def validate_data(df, setup=None):
    """Проверка набора данных и формирование результатов валидации."""

    definition, suite = setup if setup is not None else build_validation()

    # Проверяем структуру перед вычислением метрик по столбцам
    if len(df.columns) != len(COLUMNS) or set(df.columns) != set(COLUMNS):
        return {
            "success": False,
            "rows": len(df),
            "error": "Неверная структура таблицы",
            "missing": sorted(set(COLUMNS) - set(df.columns)),
            "extra": sorted(set(df.columns) - set(COLUMNS)),
            "duplicates": df.columns[df.columns.duplicated()].tolist(),
        }

    # Запускаем проверку всех правил Great Expectations
    batch = definition.get_batch(batch_parameters={"dataframe": df})

    result = batch.validate(suite, result_format="BASIC")

    # Собираем информацию о нарушенных правилах
    failures = []

    for item in result.results:
        if not item.success:
            config = item.expectation_config

            failures.append(
                {
                    "rule": config.type,
                    "column": config.kwargs.get("column"),
                    "unexpected_count": item.result.get("unexpected_count"),
                }
            )

    return {
        "success": bool(result.success),
        "rows": len(df),
        "columns": len(df.columns),
        "statistics": result.statistics,
        "failures": failures,
    }


def save_json(path, data):
    """Сохранение результатов проверки в формате JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Проверка исходных данных кредитного скоринга")

    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--report", type=Path, default=REPORT)

    args = parser.parse_args()

    if args.input.resolve() in (args.report.resolve(), SUITE_FILE.resolve()):
        parser.error("Входной CSV и выходные файлы должны иметь разные пути")

    if args.report.resolve() == SUITE_FILE.resolve():
        parser.error("Укажите для отчёта отдельный файл")

    try:
        # Формируем и сохраняем набор правил
        definition, suite = build_validation()

        save_json(SUITE_FILE, suite.to_json_dict())

        # Загружаем исходные данные и запускаем валидацию
        df = pd.read_csv(args.input)

        report = validate_data(df, (definition, suite))

        # Код завершения для дальнейшего использования в CI
        code = 0 if report["success"] else 1

    except Exception as exc:
        report = {
            "success": False,
            "error": type(exc).__name__,
        }

        print(f"Ошибка запуска проверки: {exc}", file=sys.stderr)
        code = 2

    save_json(args.report, report)

    print(json.dumps(report, ensure_ascii=False, indent=2))

    return code


if __name__ == "__main__":
    raise SystemExit(main())
