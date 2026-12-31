"""Сравнение моделей на обучающей выборке и запись результатов в MLflow."""

from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import mlflow
import pandas as pd
import yaml
from joblib import parallel_config
from sklearn.model_selection import cross_val_predict

from src.models.evaluate import calculate_metrics
from src.models.experiments import create_search, fit_search
from src.models.plots import save_plots
from src.models.tracking import ROOT, log_search, setup_tracking


def run_experiment(name, config, x, y):
    """Подбор параметров и получение прогнозов кросс-валидации."""

    with mlflow.start_run(run_name=name):

        start = perf_counter()

        # Подбираем гиперпараметры классификатора
        search = create_search(config, name)
        fit_search(search, x, y)

        model = search.best_estimator_

        # Получаем OOF-прогнозы лучшей конфигурации
        with parallel_config(backend="threading"):
            proba = cross_val_predict(
                model,
                x,
                y,
                cv=search.cv,
                method="predict_proba",
                n_jobs=config["n_jobs"],
            )[:, 1]

        # Сохраняем продолжительность обучения
        mlflow.log_metric(
            "fit_seconds",
            perf_counter() - start,
        )

        # Используем единый порог для сравнения моделей
        mlflow.log_param("comparison_threshold", 0.5)

        metrics = calculate_metrics(
            y,
            proba,
            threshold=0.5,
        )

        # Добавляем префикс к метрикам OOF
        oof = {f"oof_{key}": value for key, value in metrics.items()}

        mlflow.log_metrics(oof)

        # Сохраняем модель и результаты GridSearchCV
        log_search(search, x)

        # Формируем графики и отправляем их в MLflow
        with TemporaryDirectory() as folder:
            save_plots(
                y,
                proba,
                folder,
                model_name=name,
                threshold=0.5,
            )

            mlflow.log_artifacts(
                folder,
                artifact_path="plots",
            )

        # Формируем строку итоговой таблицы
        i = search.best_index_

        row = {
            "name": name,
            "cv_roc_auc": search.best_score_,
            "cv_brier_score": -search.cv_results_["mean_test_neg_brier"][i],
            **oof,
        }

        return row, model, proba


def main():
    """Обучение моделей и выбор лучшей по среднему ROC-AUC."""

    # Загружаем настройки обучения
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))

    config = params["train"]

    # Используем только обучающую выборку
    x = pd.read_csv(ROOT / "data/processed/train.csv")

    y = x.pop("default.payment.next.month")

    # Создаем эксперимент в MLflow
    setup_tracking("Credit_Default_PD")

    rows = []
    best_score = -1.0

    # Последовательно запускаем эксперименты
    for name in config["experiments"]:

        print(f"Обучение {name}...", flush=True)

        row, model, proba = run_experiment(
            name,
            config,
            x,
            y,
        )

        rows.append(row)

        print(
            f"CV ROC-AUC = {row['cv_roc_auc']:.5f}",
            flush=True,
        )

        # Сохраняем лучшую модель
        if row["cv_roc_auc"] > best_score:
            best_score = row["cv_roc_auc"]
            winner = model
            best_proba = proba

    # Сортируем результаты экспериментов
    table = pd.DataFrame(rows).sort_values(
        "cv_roc_auc",
        ascending=False,
        kind="stable",
    )

    # Сохраняем лучший пайплайн
    output = ROOT / "models/selection"
    output.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        winner,
        output / "pipeline.joblib",
        compress=3,
    )

    # Сохраняем прогнозы для последующего подбора порога
    pd.DataFrame(
        {
            "target": y,
            "probability": best_proba,
        }
    ).to_csv(
        output / "oof.csv",
        index=False,
    )

    # Сохраняем сравнительную таблицу моделей
    reports = ROOT / "reports/metrics"
    reports.mkdir(parents=True, exist_ok=True)

    table.to_csv(
        reports / "cv_comparison.csv",
        index=False,
    )

    print("\n========== RESULTS ==========")
    print(table.round(4).to_string(index=False))

    print("\nЛучшая модель:", table.iloc[0]["name"])


if __name__ == "__main__":
    main()
