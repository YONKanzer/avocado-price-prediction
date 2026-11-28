from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from copy import deepcopy
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# The original Kaggle API endpoint now returns 404. Microsoft keeps a stable
# byte-for-byte CSV mirror of the same public Avocado Prices dataset.
DATASET_URL = "https://synapseaisolutionsa.z13.web.core.windows.net/data/AvocadoPrice/avocado.csv"
TIME_ORIGIN = pd.Timestamp("2015-01-04")
VOLUME_COLUMNS = [
    "Total Volume",
    "4046",
    "4225",
    "4770",
    "Total Bags",
    "Small Bags",
    "Large Bags",
    "XLarge Bags",
]
LAG_COLUMNS = [
    "price_lag_1",
    "price_lag_2",
    "price_lag_4",
    "price_lag_8",
    "price_rolling_mean_4",
    "price_rolling_std_4",
    "price_rolling_mean_8",
]
NUMERIC_COLUMNS = [
    *[f"log1p_{name}" for name in VOLUME_COLUMNS],
    *LAG_COLUMNS,
    "time_days",
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
]
CATEGORICAL_COLUMNS = ["type", "region"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an MLP to predict avocado prices.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_dataset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "avocado.csv"
    if csv_path.exists():
        return csv_path

    download_path = data_dir / "avocado.csv.download"
    print(f"Downloading dataset from {DATASET_URL}")
    request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, download_path.open("wb") as output:
        output.write(response.read())
    download_path.replace(csv_path)
    return csv_path


def engineer_features(frame: pd.DataFrame, *, drop_incomplete_lags: bool = True) -> pd.DataFrame:
    """Build exactly the features used by both training and inference."""
    frame = frame.copy()
    frame = frame.drop(columns=["Unnamed: 0", "year"], errors="ignore")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    frame = frame.sort_values(["Date", "region", "type"]).reset_index(drop=True)

    for column in VOLUME_COLUMNS:
        frame[f"log1p_{column}"] = np.log1p(frame[column].clip(lower=0))

    # Keep the same origin during training and inference, even when an input
    # file contains only a recent slice of the history.
    frame["time_days"] = (frame["Date"] - TIME_ORIGIN).dt.days.astype(float)
    month = frame["Date"].dt.month.astype(float)
    week = frame["Date"].dt.isocalendar().week.astype(float)
    frame["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    frame["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    frame["week_sin"] = np.sin(2 * np.pi * week / 52.0)
    frame["week_cos"] = np.cos(2 * np.pi * week / 52.0)

    # Past prices turn the table into a genuine one-step-ahead time-series task.
    # Every feature below is shifted, so the target price never leaks into its own row.
    groups = frame.groupby(["region", "type"], sort=False)["AveragePrice"]
    for lag in (1, 2, 4, 8):
        frame[f"price_lag_{lag}"] = groups.shift(lag)
    frame["price_rolling_mean_4"] = groups.transform(
        lambda series: series.shift(1).rolling(4, min_periods=4).mean()
    )
    frame["price_rolling_std_4"] = groups.transform(
        lambda series: series.shift(1).rolling(4, min_periods=4).std()
    )
    frame["price_rolling_mean_8"] = groups.transform(
        lambda series: series.shift(1).rolling(8, min_periods=8).mean()
    )
    if drop_incomplete_lags:
        frame = frame.dropna(subset=LAG_COLUMNS).reset_index(drop=True)
    return frame


def load_and_engineer(csv_path: Path) -> pd.DataFrame:
    return engineer_features(pd.read_csv(csv_path))


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[frame["Date"] < "2017-10-01"].copy()
    validation = frame[(frame["Date"] >= "2017-10-01") & (frame["Date"] < "2018-01-01")].copy()
    test = frame[frame["Date"] >= "2018-01-01"].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise RuntimeError("Chronological split produced an empty subset.")
    return train, validation, test


def make_preprocessor() -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            ("categorical", encoder, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


class AvocadoMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)


@torch.inference_mode()
def predict(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.as_tensor(features, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=2048, shuffle=False)
    outputs: list[np.ndarray] = []
    for (batch,) in loader:
        outputs.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def train_model(
    model: nn.Module,
    train_features: np.ndarray,
    train_target: np.ndarray,
    validation_features: np.ndarray,
    validation_target: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
) -> tuple[nn.Module, pd.DataFrame, int, float]:
    train_dataset = TensorDataset(
        torch.as_tensor(train_features, dtype=torch.float32),
        torch.as_tensor(train_target, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_x = torch.as_tensor(validation_features, dtype=torch.float32, device=device)
    validation_y = torch.as_tensor(validation_target, dtype=torch.float32, device=device)

    loss_function = nn.SmoothL1Loss(beta=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5
    )

    best_state = deepcopy(model.state_dict())
    best_validation_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = loss_function(prediction, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_x)
            total_items += len(batch_x)

        model.eval()
        with torch.inference_mode():
            validation_prediction = model(validation_x)
            validation_loss = float(loss_function(validation_prediction, validation_y).item())
            validation_mae = float(torch.mean(torch.abs(validation_prediction - validation_y)).item())
        train_loss = total_loss / total_items
        scheduler.step(validation_mae)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_mae": validation_mae,
                "learning_rate": current_lr,
            }
        )

        if validation_mae < best_validation_mae - 1e-5:
            best_validation_mae = validation_mae
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | train loss {train_loss:.5f} | "
                f"val MAE {validation_mae:.5f} | lr {current_lr:.2e}"
            )
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch: {best_epoch}")
            break

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    return model, pd.DataFrame(history), best_epoch, elapsed


def save_plots(
    output_dir: Path,
    history: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    dates: pd.Series,
) -> None:
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="Обучение")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Валидация")
    axes[0].set(title="Функция потерь", xlabel="Эпоха", ylabel="Smooth L1")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["validation_mae"], color="tab:orange")
    axes[1].set(title="MAE на валидации", xlabel="Эпоха", ylabel="MAE, USD")
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, s=14, alpha=0.45)
    bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(bounds, bounds, "--", color="black", linewidth=1)
    ax.set(xlabel="Фактическая цена, USD", ylabel="Прогноз, USD", title="Прогноз и фактическая цена")
    fig.tight_layout()
    fig.savefig(output_dir / "predictions_vs_actual.png", dpi=180)
    plt.close(fig)

    residuals = predicted - actual
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(residuals, bins=35, kde=True, ax=axes[0])
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set(title="Распределение ошибок", xlabel="Ошибка прогноза, USD")
    ordered = pd.DataFrame({"Date": pd.to_datetime(dates), "Residual": residuals}).sort_values("Date")
    daily = ordered.groupby("Date", as_index=False)["Residual"].mean()
    axes[1].plot(daily["Date"], daily["Residual"], linewidth=1.2)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(title="Средняя ошибка по датам теста", xlabel="Дата", ylabel="Ошибка, USD")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=180)
    plt.close(fig)


def write_report(
    report_path: Path,
    dataset_rows: int,
    split_sizes: dict[str, int],
    metrics: dict,
) -> None:
    test = metrics["test"]
    baseline = metrics["baseline_median"]
    persistence = metrics["baseline_persistence"]
    improvement = 100 * (persistence["mae"] - test["mae"]) / persistence["mae"]
    text = f"""# Отчёт: предсказание цены авокадо нейронной сетью

## Постановка задачи

Цель проекта — построить нейросетевую регрессионную модель, предсказывающую среднюю цену авокадо по историческим данным о продажах. Целевая переменная — `AveragePrice`, измеряемая в долларах США.

## Данные

Использован набор [Avocado Prices](https://www.kaggle.com/neuromusic/avocado-prices/home). После построения признаков временного ряда доступно {dataset_rows} наблюдений за 2015–2018 годы. Признаки включают дату, регион, тип авокадо, объёмы продаж и прошлые значения цены. Пропущенных значений в исходной таблице нет.

Чтобы оценка отражала прогноз будущего, выполнено временное разбиение:

- обучение: {split_sizes['train']} строк до 1 октября 2017 года;
- валидация: {split_sizes['validation']} строк за октябрь–декабрь 2017 года;
- тест: {split_sizes['test']} строк за 2018 год.

## Предобработка

Индекс исходной таблицы и дублирующий год исключены. Для каждого сочетания региона и типа построены лаги цены за 1, 2, 4 и 8 недель, а также скользящие средние и стандартное отклонение только по прошлым неделям. Объёмы продаж преобразованы функцией `log(1 + x)`, числовые признаки стандартизованы. Для месяца и номера недели добавлены циклические признаки sin/cos. Категории региона и типа закодированы one-hot. Все параметры преобразований обучались только на тренировочной части.

## Модель

Использована полносвязная сеть PyTorch: {metrics['model']['architecture']}. Оптимизатор AdamW, функция потерь Smooth L1, остановка по MAE на валидации. Обучение выполнялось на устройстве `{metrics['runtime']['device_name']}` и остановилось на лучшей эпохе {metrics['training']['best_epoch']}.

## Результаты

| Модель | MAE, USD | RMSE, USD | R² |
|---|---:|---:|---:|
| Медианный прогноз | {baseline['mae']:.4f} | {baseline['rmse']:.4f} | {baseline['r2']:.4f} |
| Перенос последней цены | {persistence['mae']:.4f} | {persistence['rmse']:.4f} | {persistence['r2']:.4f} |
| Нейронная сеть | {test['mae']:.4f} | {test['rmse']:.4f} | {test['r2']:.4f} |

Нейронная сеть уменьшила MAE относительно сильного временного базового прогноза «цена равна прошлой неделе» на {improvement:.1f} %. Результаты относятся к будущему временному отрезку, поэтому они строже и реалистичнее оценки при случайном перемешивании строк.

## Ограничения

Набор заканчивается мартом 2018 года, а рыночные условия со временем меняются. Модель не учитывает внешние факторы: инфляцию, погоду, логистику и акции магазинов. Поэтому веса пригодны для демонстрации метода и воспроизведения эксперимента, но не для актуального коммерческого прогноза без новых данных и повторного обучения.

## Вывод

Нейросетевая модель извлекает полезные зависимости из региона, типа продукта, сезонности и структуры продаж и превосходит простой базовый прогноз. В репозитории сохранены веса, предобработчик, метрики, тестовые предсказания и графики, что делает результат воспроизводимым.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = download_dataset(args.data_dir)
    frame = load_and_engineer(csv_path)
    train_frame, validation_frame, test_frame = chronological_split(frame)
    feature_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

    preprocessor = make_preprocessor()
    train_x = preprocessor.fit_transform(train_frame[feature_columns]).astype(np.float32)
    validation_x = preprocessor.transform(validation_frame[feature_columns]).astype(np.float32)
    test_x = preprocessor.transform(test_frame[feature_columns]).astype(np.float32)
    train_y = train_frame["AveragePrice"].to_numpy(dtype=np.float32)
    validation_y = validation_frame["AveragePrice"].to_numpy(dtype=np.float32)
    test_y = test_frame["AveragePrice"].to_numpy(dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({device_name})")
    print(f"Split sizes: train={len(train_frame)}, validation={len(validation_frame)}, test={len(test_frame)}")
    print(f"Input features after preprocessing: {train_x.shape[1]}")

    model = AvocadoMLP(train_x.shape[1]).to(device)
    model, history, best_epoch, elapsed = train_model(
        model,
        train_x,
        train_y,
        validation_x,
        validation_y,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.patience,
    )

    validation_prediction = predict(model, validation_x, device)
    test_prediction = predict(model, test_x, device)
    baseline_value = float(np.median(train_y))
    baseline_prediction = np.full_like(test_y, baseline_value)
    persistence_prediction = test_frame["price_lag_1"].to_numpy(dtype=np.float32)

    metrics = {
        "dataset": {
            "source": DATASET_URL,
            "rows": int(len(frame)),
            "date_min": str(frame["Date"].min().date()),
            "date_max": str(frame["Date"].max().date()),
            "split_sizes": {
                "train": int(len(train_frame)),
                "validation": int(len(validation_frame)),
                "test": int(len(test_frame)),
            },
        },
        "runtime": {
            "device": str(device),
            "device_name": device_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "training": {
            "seed": args.seed,
            "best_epoch": int(best_epoch),
            "epochs_ran": int(len(history)),
            "elapsed_seconds": round(elapsed, 3),
        },
        "model": {
            "architecture": f"{train_x.shape[1]} → 128 → 64 → 32 → 1",
            "input_dim": int(train_x.shape[1]),
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "validation": regression_metrics(validation_y, validation_prediction),
        "test": regression_metrics(test_y, test_prediction),
        "baseline_persistence": regression_metrics(test_y, persistence_prediction),
        "baseline_median": regression_metrics(test_y, baseline_prediction),
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": int(train_x.shape[1]),
        "seed": args.seed,
        "feature_columns": feature_columns,
        "metrics": metrics["test"],
    }
    torch.save(checkpoint, args.output_dir / "avocado_mlp_weights.pt")
    joblib.dump(preprocessor, args.output_dir / "preprocessor.joblib")
    (args.output_dir / "model_config.json").write_text(
        json.dumps(metrics["model"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history.to_csv(args.output_dir / "training_history.csv", index=False)

    predictions = test_frame[["Date", "region", "type", "AveragePrice"]].copy()
    predictions = predictions.rename(columns={"AveragePrice": "actual_price"})
    predictions["predicted_price"] = test_prediction
    predictions["residual"] = predictions["predicted_price"] - predictions["actual_price"]
    predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)

    save_plots(args.output_dir, history, test_y, test_prediction, test_frame["Date"])
    write_report(
        Path("reports/report.md"),
        len(frame),
        metrics["dataset"]["split_sizes"],
        metrics,
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
