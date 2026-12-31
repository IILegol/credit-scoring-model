"""Интеграционные тесты обучения, подбора порога и оценки модели."""

import json
import shutil

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.features.build_features import BILLS, PAYMENTS, STATUSES
from src.models import holdout, threshold, tracking, train

TARGET = "default.payment.next.month"


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Создание временного проекта для интеграционного тестирования."""

    root = tmp_path_factory.mktemp("pd_test")

    source = tracking.ROOT

    # Копируем исходный код для сохранения модели в MLflow
    shutil.copytree(
        source / "src",
        root / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    # Загружаем настройки проекта
    params = yaml.safe_load((source / "params.yaml").read_text(encoding="utf-8"))

    # Уменьшаем количество вычислений для тестирования
    cfg = params["train"]

    cfg.update(
        cv_folds=2,
        n_jobs=1,
    )

    cfg["experiments"] = {
        "logistic_tuned": cfg["experiments"]["logistic_tuned"],
        "random_forest": {
            "model": "forest",
            "grid": {"n_estimators": [12]},
        },
    }

    (root / "params.yaml").write_text(
        yaml.safe_dump(params),
        encoding="utf-8",
    )

    # Генерируем небольшой синтетический датасет
    rng = np.random.default_rng(42)

    n = 160

    df = pd.DataFrame(
        {
            "LIMIT_BAL": rng.integers(1, 21, n) * 10000.0,
            "SEX": rng.integers(1, 3, n),
            "EDUCATION": rng.integers(1, 5, n),
            "MARRIAGE": rng.integers(1, 4, n),
            "AGE": rng.integers(21, 70, n),
        }
    )

    # Формируем историю погашения задолженности
    for col in STATUSES:
        df[col] = rng.integers(-2, 4, n)

    # Формируем суммы счетов и платежей
    for col in BILLS + PAYMENTS:
        df[col] = rng.integers(
            0,
            50000,
            n,
        ).astype(float)

    # Создаем зависимость дефолта от последнего статуса платежа
    df[TARGET] = (df["PAY_0"] + rng.normal(size=n) > 2).astype(int)

    # Подготавливаем временные выборки
    data = root / "data/processed"

    data.mkdir(parents=True)

    df.iloc[:120].to_csv(
        data / "train.csv",
        index=False,
    )

    df.iloc[120:].to_csv(
        data / "test.csv",
        index=False,
    )

    # Запоминаем исходный адрес хранилища MLflow
    old_uri = mlflow.get_tracking_uri()

    # Перенаправляем результаты во временную директорию
    with pytest.MonkeyPatch.context() as patch:

        for module in (tracking, train, threshold, holdout):
            patch.setattr(module, "ROOT", root)

        patch.delenv("MLFLOW_RUN_ID", raising=False)

        try:
            train.main()
            threshold.main()
            holdout.main()

            yield root

        finally:
            mlflow.set_tracking_uri(old_uri)


def test_model_selection(project):
    """Проверка выбора лучшей модели и OOF-прогнозов."""

    table = pd.read_csv(project / "reports/metrics/cv_comparison.csv")

    assert set(table["name"]) == {
        "random_forest",
        "logistic_tuned",
    }

    assert table["cv_roc_auc"].is_monotonic_decreasing

    oof = pd.read_csv(project / "models/selection/oof.csv")

    assert len(oof) == 120

    assert oof["probability"].between(0, 1).all()

    assert roc_auc_score(
        oof["target"],
        oof["probability"],
    ) == pytest.approx(table.iloc[0]["oof_roc_auc"])


def test_holdout_metrics(project):
    """Проверка итоговых метрик и порога классификации."""

    settings = json.loads((project / "models/threshold.json").read_text())

    report = json.loads((project / "reports/metrics/test_metrics.json").read_text())

    assert settings["oof_selected"]["f1"] >= settings["oof_default"]["f1"]

    assert report["threshold"] == settings["threshold"]

    assert report["rows"] == 40

    # Загружаем сохраненный пайплайн
    model = joblib.load(project / "models/selection/pipeline.joblib")

    x = pd.read_csv(project / "data/processed/test.csv")

    y = x.pop(TARGET)

    proba = model.predict_proba(x)[:, 1]

    pred = proba >= settings["threshold"]

    # Независимо проверяем расчет ROC-AUC
    assert report["roc_auc"] == pytest.approx(roc_auc_score(y, proba))

    # Проверяем значения матрицы ошибок
    assert confusion_matrix(
        y,
        pred,
    ).ravel().tolist() == [report[k] for k in ("tn", "fp", "fn", "tp")]


def test_mlflow_artifacts(project):
    """Проверка сохранения экспериментов и моделей в MLflow."""

    assert mlflow.get_tracking_uri() == (project / "mlruns").as_uri()

    client = mlflow.MlflowClient()

    exp = client.get_experiment_by_name("Credit_Default_PD")

    runs = client.search_runs([exp.experiment_id])

    assert len(runs) == 2

    # Проверяем результаты каждого эксперимента
    for run in runs:

        assert run.info.status == "FINISHED"

        assert "cv_roc_auc" in run.data.metrics

        assert "algorithm" in run.data.params

        assert (
            len(
                client.list_artifacts(
                    run.info.run_id,
                    "plots",
                )
            )
            == 4
        )

    table = pd.read_csv(project / "reports/metrics/cv_comparison.csv")

    best = next(run for run in runs if run.info.run_name == table.iloc[0]["name"])

    assert best.data.metrics["cv_roc_auc"] == max(run.data.metrics["cv_roc_auc"] for run in runs)

    # Сравниваем локальную модель и модель из MLflow
    restored = mlflow.sklearn.load_model(f"runs:/{best.info.run_id}/model")

    local = joblib.load(project / "models/selection/pipeline.joblib")

    x = pd.read_csv(project / "data/processed/test.csv").drop(columns=TARGET)

    np.testing.assert_allclose(
        local.predict_proba(x),
        restored.predict_proba(x),
    )

    # Проверяем эксперимент итоговой оценки
    final = client.get_experiment_by_name("Credit_Default_Holdout")

    (run,) = client.search_runs([final.experiment_id])

    assert run.info.status == "FINISHED"

    report = json.loads((project / "reports/metrics/test_metrics.json").read_text())

    assert run.data.metrics["test_f1"] == pytest.approx(report["f1"])


def test_saved_plots(project):
    """Проверка сохранения графиков в формате PNG."""

    folder = project / "reports/figures/holdout"

    for name in (
        "roc_curve",
        "precision_recall",
        "confusion_matrix",
        "calibration_curve",
    ):
        path = folder / f"{name}.png"

        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
