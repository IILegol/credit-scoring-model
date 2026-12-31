"""Визуализация результатов обучения скоринговой модели."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.models.evaluate import calculate_metrics

# Цветовая схема графиков
BLUE = "#3678A8"
RED = "#D45D48"
GRAY = "#666666"


def create_figure():
    """Создание графика с общими настройками."""

    fig = Figure(figsize=(8, 6), layout="constrained")
    ax = fig.subplots()

    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

    return fig, ax


def save_plots(
    y_true,
    y_proba,
    output_dir,
    model_name="Model",
    threshold=0.5,
):
    """Построение и сохранение графиков качества модели."""

    metrics = calculate_metrics(y_true, y_proba, threshold)

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    # ROC-кривая
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    fig, ax = create_figure()

    ax.plot(
        fpr,
        tpr,
        color=BLUE,
        linewidth=2.5,
        label=f"ROC-AUC = {metrics['roc_auc']:.4f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=GRAY,
        label="Случайный классификатор",
    )

    ax.set(
        xlabel="Доля ложноположительных прогнозов (FPR)",
        ylabel="Доля истинно положительных прогнозов (TPR)",
        title=f"ROC-кривая\n{model_name}",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="lower right")

    paths["roc_curve"] = output_dir / "roc_curve.png"
    fig.savefig(paths["roc_curve"], dpi=160)

    # Кривая Precision-Recall
    precision, recall, _ = precision_recall_curve(
        y_true,
        y_proba,
    )

    fig, ax = create_figure()

    ax.plot(
        recall,
        precision,
        color=BLUE,
        linewidth=2,
        label=f"PR-AUC = {metrics['pr_auc']:.4f}",
    )

    ax.axhline(
        y=y_true.mean(),
        color=RED,
        linestyle="--",
        label=f"Доля дефолтов = {y_true.mean():.2%}",
    )

    ax.set(
        xlabel="Полнота (Recall)",
        ylabel="Точность (Precision)",
        title=f"Кривая Precision-Recall\n{model_name}",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="upper right")

    paths["precision_recall"] = output_dir / "precision_recall.png"
    fig.savefig(paths["precision_recall"], dpi=160)

    # Матрица ошибок
    y_pred = (y_proba >= threshold).astype(int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = create_figure()

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Без дефолта", "Дефолт"],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )

    ax.grid(False)

    for text in display.text_.ravel():
        text.set_fontsize(16)

    ax.set_xlabel("Прогнозируемый класс")
    ax.set_ylabel("Фактический класс")

    ax.set_title(f"Матрица ошибок\n{model_name}, порог = {threshold:.2f}")

    paths["confusion_matrix"] = output_dir / "confusion_matrix.png"
    fig.savefig(paths["confusion_matrix"], dpi=160)

    # Калибровочная кривая
    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        y_proba,
        n_bins=10,
        strategy="quantile",
    )

    fig, ax = create_figure()

    ax.plot(
        [0, 1],
        [0, 1],
        color=GRAY,
        linestyle="--",
        label="Идеальная калибровка",
    )

    ax.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        markersize=7,
        linewidth=2,
        color=BLUE,
        label=f"Brier Score = {metrics['brier_score']:.4f}",
    )

    ax.set(
        xlabel="Средняя прогнозируемая вероятность дефолта",
        ylabel="Фактическая доля дефолтов",
        title=f"Калибровочная кривая\n{model_name}",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.legend(loc="upper left")

    paths["calibration_curve"] = output_dir / "calibration_curve.png"
    fig.savefig(paths["calibration_curve"], dpi=160)

    return paths
