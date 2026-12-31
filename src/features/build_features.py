"""Формирование дополнительных признаков кредитного скоринга."""

import numpy as np
import pandas as pd

# Статусы платежей от последнего месяца к наиболее раннему
STATUSES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

# Суммы выставленных счетов
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]

# Суммы внесенных платежей
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Исходные признаки, доступные на момент прогнозирования
RAW_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *STATUSES,
    *BILLS,
    *PAYMENTS,
]


def build_features(data):
    """Создание признаков на основе кредитной истории клиента."""

    # Создаем копию данных без ID и целевой переменной
    x = data[RAW_FEATURES].copy()

    # Проверяем корректность кредитного лимита
    if not x["LIMIT_BAL"].gt(0).all():
        raise ValueError("Кредитный лимит должен быть положительным")

    # Объединяем неизвестные категории образования
    x["EDUCATION"] = x["EDUCATION"].replace(
        {
            5: 0,
            6: 0,
        }
    )

    # Формируем возрастные группы
    x["AGE_GROUP"] = pd.cut(
        x["AGE"],
        bins=[-np.inf, 29, 39, 49, 59, np.inf],
        labels=False,
    )

    # Для расчета просрочек учитываем положительные статусы
    delays = x[STATUSES].clip(lower=0)
    late = delays.gt(0)

    # Характеристики платежной дисциплины
    x["DELAY_MONTHS"] = late.sum(axis=1)
    x["MAX_DELAY"] = delays.max(axis=1)
    x["AVG_DELAY"] = delays.mean(axis=1)

    # Наличие просрочки в последнем месяце
    x["RECENT_DELAY"] = late["PAY_0"].astype(int)

    # Давность последней просрочки
    # 0 — сентябрь, 5 — апрель
    # 6 — просрочки за рассматриваемый период отсутствуют
    x["MONTHS_SINCE_DELAY"] = np.where(
        late.any(axis=1),
        late.to_numpy().argmax(axis=1),
        len(STATUSES),
    )

    # Выделяем финансовые показатели
    bills = x[BILLS]
    payments = x[PAYMENTS]

    # Агрегированные характеристики задолженности
    x["AVG_BILL_AMT"] = bills.mean(axis=1)
    x["MAX_BILL_AMT"] = bills.max(axis=1)

    # Агрегированные характеристики платежей
    x["AVG_PAY_AMT"] = payments.mean(axis=1)
    x["TOTAL_PAY_AMT"] = payments.sum(axis=1)
    x["ZERO_PAYMENT_MONTHS"] = payments.eq(0).sum(axis=1)

    # Отношение суммы счета к кредитному лимиту в процентах
    x["CREDIT_UTILIZATION"] = x["BILL_AMT1"] / x["LIMIT_BAL"] * 100

    # Среднее отношение суммы счета к кредитному лимиту
    x["AVG_CREDIT_UTILIZATION"] = x["AVG_BILL_AMT"] / x["LIMIT_BAL"] * 100

    return x
