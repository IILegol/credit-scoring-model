"""Локальное отслеживание экспериментов PD-модели."""

from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

# Корневая директория проекта
ROOT = Path(__file__).resolve().parents[2]


def setup_tracking(experiment_name):
    """Настройка локального хранилища экспериментов."""

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())

    return mlflow.set_experiment(experiment_name)


def log_search(search, x):
    """Сохранение результатов подбора гиперпараметров."""

    # Получаем лучшую модель и результаты кросс-валидации
    model = search.best_estimator_
    classifier = model.named_steps["classifier"]

    results = pd.DataFrame(search.cv_results_)
    best = results.iloc[search.best_index_]

    # Сохраняем общие параметры эксперимента
    mlflow.log_params(
        {
            "algorithm": type(classifier).__name__,
            "train_rows": len(x),
            "raw_features": x.shape[1],
            "cv_folds": search.n_splits_,
            "candidates": len(results),
            "refit_metric": search.refit,
            "cv_seed": search.cv.random_state,
        }
    )

    # Сохраняем параметры лучшего классификатора
    mlflow.log_params(classifier.get_params(deep=False))

    # Сохраняем метрики кросс-валидации
    mlflow.log_metrics(
        {
            "cv_roc_auc": float(best["mean_test_roc_auc"]),
            "cv_roc_auc_std": float(best["std_test_roc_auc"]),
            "cv_brier_score": -float(best["mean_test_neg_brier"]),
        }
    )

    # Сохраняем результаты проверки всех комбинаций параметров
    mlflow.log_text(
        results.to_csv(index=False),
        "cv_results.csv",
    )

    # Сохраняем конфигурацию проекта
    mlflow.log_artifact(str(ROOT / "params.yaml"))

    # Определяем структуру входных и выходных данных
    sample = x.iloc[:5]

    signature = infer_signature(
        sample,
        model.predict_proba(sample),
    )

    # Зависимости, необходимые для прогнозирования
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "joblib",
        "cloudpickle",
    ]

    # Сохраняем обученный пайплайн вместе с исходным кодом
    return mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        code_paths=[str(ROOT / "src")],
        signature=signature,
        pyfunc_predict_fn="predict_proba",
        pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in packages],
    )
