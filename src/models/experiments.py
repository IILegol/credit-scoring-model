"""Настройка экспериментов и подбора гиперпараметров."""

from joblib import parallel_config
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.models.pipeline import create_pipeline


def create_search(config, name):
    """Создаем поиск параметров для одного эксперимента."""

    seed = config["random_state"]
    experiment = config["experiments"][name]

    # Настраиваем алгоритмы классификации
    models = {
        "logistic": LogisticRegression(
            max_iter=2000,
            random_state=seed,
        ),
        "forest": RandomForestClassifier(
            n_estimators=150,
            random_state=seed,
            n_jobs=1,
        ),
        "boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=seed,
        ),
        "hist": HistGradientBoostingClassifier(
            max_iter=100,
            early_stopping=False,
            random_state=seed,
        ),
    }

    # Создаем единый пайплайн обработки данных и обучения
    pipeline = create_pipeline(models[experiment["model"]])

    # Добавляем префикс этапа классификации
    grid = {f"classifier__{key}": values for key, values in experiment["grid"].items()}

    # Сохраняем соотношение классов в каждом разбиении
    cv = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=seed,
    )

    # Выполняем подбор гиперпараметров
    return GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring={
            "roc_auc": "roc_auc",
            "neg_brier": "neg_brier_score",
        },
        refit="roc_auc",
        cv=cv,
        n_jobs=config["n_jobs"],
        pre_dispatch=config["n_jobs"],
        error_score="raise",
    )


def fit_search(search, x, y):
    """Выполняем поиск в потоках одного процесса."""

    with parallel_config(backend="threading"):
        return search.fit(x, y)
