"""Имитация двух потоков запросов к локальному API скоринга."""

import argparse
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.features.build_features import RAW_FEATURES
from src.models.predict import Predictor
from src.monitoring.drift import SCORE, drift_report

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"control": "Контроль", "shifted": "Сдвиг"}
COLORS = {"stable": "#10716d", "warning": "#b96a0d", "drift": "#b83541"}


def make_streams(test, count, seed):
    """Одинаковая выборка для обоих сценариев, меняются только три признака."""
    if not 1 <= count <= len(test):
        raise ValueError("Проверьте размер выборки")
    control = test[RAW_FEATURES].sample(n=count, random_state=seed)
    shifted = control.copy()
    shifted["AGE"] = (shifted["AGE"] + 10).clip(upper=100)
    shifted["LIMIT_BAL"] = shifted["LIMIT_BAL"] * 0.5
    shifted["PAY_0"] = shifted["PAY_0"].clip(lower=2)
    return {"control": control, "shifted": shifted}


def send_requests(client, data, predictor, name):
    """Сверяем ответы API с локальным пайплайном перед расчетом PSI."""
    expected = predictor.model.predict_proba(data)[:, 1]
    probabilities = []
    for i, row in enumerate(data.to_dict("records"), 1):
        response = client.post("/predict", json=row)
        response.raise_for_status()
        result = response.json()
        p = result[SCORE]
        if not 0 <= p <= 1 or not np.isclose(p, expected[i - 1], atol=1e-10, rtol=0):
            raise ValueError(f"{name}, запрос {i}. Проверьте версию модели API")
        if result["threshold"] != predictor.threshold or result["default_prediction"] != int(
            p >= predictor.threshold
        ):
            raise ValueError(f"{name}, запрос {i}. Ошибка порога или класса")
        probabilities.append(p)
        if i % 100 == 0 or i == len(data):
            print(f"{name} — {i}/{len(data)}", flush=True)
    return data.assign(**{SCORE: probabilities})


def plot_psi(reports, path, warning, critical):
    """Сравнение значений PSI на одинаковой шкале с числовыми подписями."""
    names = reports["shifted"].sort_values("psi", ascending=False).index.tolist()
    fig = Figure(figsize=(12, 9), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    ymax = max(max(r["psi"].max() for r in reports.values()), critical)
    y = np.arange(len(names))
    for ax, (key, title) in zip(axes, LABELS.items()):
        frame = reports[key].loc[names]
        bars = ax.barh(y, frame["psi"], color=frame["status"].map(COLORS), height=0.6)
        ax.bar_label(
            bars,
            fmt="%.5f",
            padding=4,
            fontsize=9,
            bbox={"facecolor": "white", "pad": 0.5, "edgecolor": "none"},
        )
        for limit, status in [(warning, "warning"), (critical, "drift")]:
            ax.axvline(limit, color=COLORS[status], linestyle="--", linewidth=1)
        ax.set_yticks(y, names)
        ax.set_xscale("symlog", linthresh=0.02, linscale=1.2)
        ticks = [v for v in [0, 0.01, 0.02, 0.1, 0.25, 1, 5, 10] if v <= ymax * 1.5]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_xlim(0, ymax * 4.5)
        ax.grid(axis="x", color="#e7ebef")
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("PSI  (логарифмическая шкала после 0,02)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    axes[0].invert_yaxis()
    fig.suptitle(
        f"Изменение распределений относительно train\n"
        f"Порог предупреждения {warning:g}    •    Порог дрейфа {critical:g}",
        fontsize=15,
    )
    fig.savefig(path, dpi=150)


def run(count, seed, port, warning, critical):
    predictor = Predictor()
    train = pd.read_csv(ROOT / "data/processed/train.csv")[RAW_FEATURES]
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    streams = make_streams(test, count, seed)
    # Одна и та же итоговая модель для эталонной и текущей PD.
    reference = train.assign(**{SCORE: predictor.model.predict_proba(train)[:, 1]})
    reports = {}
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as api:
        health = api.get("/health")
        health.raise_for_status()
        if health.json() != {"status": "ok", "threshold": predictor.threshold}:
            raise ValueError("Проверьте состояние API и порог классификации")
        for key, frame in streams.items():
            current = send_requests(api, frame, predictor, LABELS[key])
            reports[key] = drift_report(reference, current, warning, critical)

    metrics = ROOT / "reports/metrics"
    figures = ROOT / "reports/figures/monitoring"
    for folder in (metrics, figures):
        folder.mkdir(parents=True, exist_ok=True)
    result = pd.concat(reports, names=["scenario", "feature"]).reset_index()
    result.to_csv(metrics / "psi_report.csv", index=False)
    summary = {
        "train_rows": len(reference),
        "rows_per_scenario": count,
        "requests": 2 * count,
        "seed": seed,
        "warning": warning,
        "critical": critical,
        "model_threshold": predictor.threshold,
        "changes": {"AGE": "+10, max 100", "LIMIT_BAL": "x0.5", "PAY_0": "min 2"},
        "scenarios": {},
    }
    for key, frame in reports.items():
        summary["scenarios"][key] = {
            "warnings": frame.index[frame.status == "warning"].tolist(),
            "drift": frame.index[frame.status == "drift"].tolist(),
            "pd_psi": float(frame.loc[SCORE, "psi"]),
        }
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (metrics / "psi_summary.json").write_text(text + "\n", encoding="utf-8")
    plot_psi(reports, figures / "psi_comparison.png", warning, critical)
    print(result.pivot(index="feature", columns="scenario", values="psi").round(6))
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--warning", type=float, default=0.10)
    parser.add_argument("--critical", type=float, default=0.25)
    run(**vars(parser.parse_args()))
