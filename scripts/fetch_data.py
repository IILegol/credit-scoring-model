"""Загрузка и проверка исходного набора данных для CI."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import requests

NAME = "UCI_Credit_Card.csv"

URL = "https://api.kaggle.com/v1/datasets/download/uciml/default-of-credit-card-clients-dataset"

SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"


def main():
    """Получение исходного CSV и проверка контрольной суммы."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw") / NAME,
    )

    path = parser.parse_args().output

    # Если файл уже существует, проверяем его содержимое
    if path.exists():
        data = path.read_bytes()

    else:
        print("Загрузка датасета из Kaggle...")

        response = requests.get(
            URL,
            timeout=(15, 90),
        )

        response.raise_for_status()

        # Извлекаем только необходимый CSV
        with ZipFile(BytesIO(response.content)) as archive:
            data = archive.read(NAME)

    # Контролируем соответствие версии исходных данных
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Контрольная сумма CSV не совпадает с версией проекта")

    # Сохраняем проверенный файл
    if not path.exists():
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open("xb") as file:
            file.write(data)

    print(f"{path}: SHA-256 OK, {len(data)} байт")


if __name__ == "__main__":
    main()
