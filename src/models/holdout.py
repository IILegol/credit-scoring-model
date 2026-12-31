"""Итоговая оценка обученной PD-модели на отложенной выборке."""

import json
from hashlib import file_digest

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.models.evaluate import calculate_metrics
from src.models.plots import save_plots
from src.models.tracking import ROOT, setup_tracking


def main():
    """Оценка качества модели на тестовой выборке."""

    # Загружаем обученную модель и порог классификации
    model_path = ROOT / "models/selection/pipeline.joblib"
    threshold_path = ROOT / "models/threshold.json"

    model = joblib.load(model_path)

    settings = json.loads(threshold_path.read_text(encoding="utf-8"))

    threshold = settings["threshold"]

    name = type(model.named_steps["classifier"]).__name__

    # Загружаем отложенную тестовую выборку
    test = pd.read_csv(ROOT / "data/processed/test.csv")

    y = test.pop("default.payment.next.month")

    if list(model.classes_) != [0, 1]:
        raise ValueError("Ожидались классы 0 и 1")

    # Получаем вероятности дефолта
    proba = model.predict_proba(test)[:, 1]

    # Применяем ранее подобранный порог
    pred = (proba >= threshold).astype(int)

    # Рассчитываем итоговые метрики
    metrics = calculate_metrics(
        y,
        proba,
        threshold=threshold,
    )

    # Формируем матрицу ошибок
    matrix = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel().tolist()

    # Формируем итоговый отчет
    report = {
        "rows": len(y),
        "threshold": threshold,
        **metrics,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    # Сохраняем результаты в JSON
    path = ROOT / "reports/metrics/test_metrics.json"

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Строим графики итоговой модели
    figures = ROOT / "reports/figures/holdout"

    save_plots(
        y,
        proba,
        figures,
        model_name=name,
        threshold=threshold,
    )

    # Получаем контрольную сумму модели
    with model_path.open("rb") as file:
        model_hash = file_digest(
            file,
            "sha256",
        ).hexdigest()

    # Сохраняем итоговую оценку в MLflow
    setup_tracking("Credit_Default_Holdout")

    with mlflow.start_run(run_name=name):

        mlflow.log_params(
            {
                "algorithm": name,
                "model_sha256": model_hash,
                "threshold": threshold,
                "criterion": settings["criterion"],
                "test_rows": len(y),
            }
        )

        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})

        mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(threshold_path))

        mlflow.log_artifacts(
            str(figures),
            artifact_path="plots",
        )

    # Выводим итоговые результаты
    print("\n========== MODEL ==========")
    print("Модель:", name)
    print("Тестовая выборка:", test.shape)
    print("Порог:", threshold)

    print("\n========== TEST METRICS ==========")

    for key, value in metrics.items():
        print(f"{key:15s} {value:.6f}")

    print("\n========== CONFUSION MATRIX ==========")
    print(matrix)


if __name__ == "__main__":
    main()
