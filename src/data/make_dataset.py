"""Подготовка обучающей и тестовой выборок."""

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data.validation import RAW, ROOT, TARGET, validate_data


def prepare_data(df, test_size=0.2, random_state=42):
    """Проверка и разделение исходного набора данных."""

    # Проверяем качество исходных данных
    report = validate_data(df)

    if not report["success"]:
        raise ValueError(f"Данные не прошли проверку: {report}")

    # Сохраняем параметры разделения, использованные при EDA
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET],
    )

    # Проверяем отсутствие общих клиентов между выборками
    if not set(train["ID"]).isdisjoint(test["ID"]):
        raise ValueError("Обнаружены общие ID клиентов")

    # Исключаем технический идентификатор
    return train.drop(columns="ID"), test.drop(columns="ID")


def main():
    # Загружаем настройки подготовки данных
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))

    # Читаем исходный датасет
    df = pd.read_csv(RAW)

    print("Исходный набор данных:", df.shape)

    # Выполняем валидацию и разделение данных
    train, test = prepare_data(df, **params["prepare"])

    # Создаем каталог для подготовленных выборок
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)

    # Сохраняем результаты
    for name, part in [("train", train), ("test", test)]:
        part.to_csv(output / f"{name}.csv", index=False)

        print(f"\nВыборка: {name}")
        print("Размер:", part.shape)
        print("Распределение классов:")
        print(part[TARGET].value_counts().sort_index())

    print("\nПодготовка данных завершена.")


if __name__ == "__main__":
    main()
