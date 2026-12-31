"""Создание пайплайна обучения скоринговой модели."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.features.build_features import (
    BILLS,
    PAYMENTS,
    STATUSES,
    build_features,
)

# Категориальные признаки
CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE_GROUP",
    *STATUSES,
]

# Числовые признаки
NUMERIC_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    *BILLS,
    *PAYMENTS,
    "DELAY_MONTHS",
    "MAX_DELAY",
    "AVG_DELAY",
    "RECENT_DELAY",
    "MONTHS_SINCE_DELAY",
    "AVG_BILL_AMT",
    "MAX_BILL_AMT",
    "AVG_PAY_AMT",
    "ZERO_PAYMENT_MONTHS",
    "CREDIT_UTILIZATION",
    "AVG_CREDIT_UTILIZATION",
]


def create_preprocessor():
    """Создание преобразователя числовых и категориальных признаков."""

    # Обработка числовых признаков
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Обработка категориальных признаков
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # Объединение результатов преобразований
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def create_pipeline(classifier):
    """Создание полного пайплайна для выбранного классификатора."""

    pipeline = Pipeline(
        steps=[
            # Формирование дополнительных признаков
            (
                "features",
                FunctionTransformer(
                    build_features,
                    validate=False,
                ),
            ),
            # Предварительная обработка данных
            ("preprocessor", create_preprocessor()),
            # Обучение классификатора
            ("classifier", classifier),
        ]
    )

    return pipeline
