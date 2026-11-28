from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from train import (
    CATEGORICAL_COLUMNS,
    DATASET_URL,
    LAG_COLUMNS,
    NUMERIC_COLUMNS,
    TIME_ORIGIN,
    VOLUME_COLUMNS,
    AvocadoMLP,
    engineer_features,
)


TRAINING_END = pd.Timestamp("2018-03-25")
REQUIRED_COLUMNS = [
    "Date",
    "AveragePrice",
    *VOLUME_COLUMNS,
    *CATEGORICAL_COLUMNS,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict avocado prices with saved weights. Rows with an empty "
            "AveragePrice are treated as targets; earlier rows provide history."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="CSV with history and target rows")
    source.add_argument(
        "--demo",
        action="store_true",
        help="download the dataset, hide its last week and predict that week",
    )
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def load_input(path: Path | None, demo: bool) -> pd.DataFrame:
    if demo:
        print(f"Downloading demo data from {DATASET_URL}")
        frame = pd.read_csv(DATASET_URL)
        frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
        last_date = frame["Date"].max()
        frame.loc[frame["Date"] == last_date, "AveragePrice"] = np.nan
        print(f"Demo target: {last_date.date()} ({frame['AveragePrice'].isna().sum()} rows)")
        return frame

    if path is None or not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    return pd.read_csv(path)


def validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    frame = frame.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    for column in VOLUME_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    original_price = frame["AveragePrice"]
    blank_price = original_price.isna() | original_price.astype(str).str.strip().eq("")
    numeric_price = pd.to_numeric(original_price, errors="coerce")
    invalid_price = numeric_price.isna() & ~blank_price
    if invalid_price.any():
        rows = ", ".join(str(index) for index in frame.index[invalid_price][:10])
        raise ValueError(f"AveragePrice contains non-numeric values in rows: {rows}")
    frame["AveragePrice"] = numeric_price

    if frame["AveragePrice"].isna().sum() == 0:
        raise ValueError("Nothing to predict: add at least one row with an empty AveragePrice")
    if frame[[*VOLUME_COLUMNS, *CATEGORICAL_COLUMNS]].isna().any().any():
        raise ValueError("Volume, type and region columns must not contain empty values")

    frame["_prediction_id"] = np.arange(len(frame), dtype=np.int64)
    return frame


def select_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_model(artifacts_dir: Path, device: torch.device) -> tuple[AvocadoMLP, object]:
    weights_path = artifacts_dir / "avocado_mlp_weights.pt"
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    config_path = artifacts_dir / "model_config.json"
    for path in (weights_path, preprocessor_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact not found: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0
        checkpoint = torch.load(weights_path, map_location=device)

    input_dim = int(checkpoint.get("input_dim", config["input_dim"]))
    model = AvocadoMLP(input_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, joblib.load(preprocessor_path)


@torch.inference_mode()
def predict_batch(
    model: AvocadoMLP,
    preprocessor: object,
    batch: pd.DataFrame,
    device: torch.device,
) -> np.ndarray:
    feature_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    transformed = preprocessor.transform(batch[feature_columns]).astype(np.float32)
    expected = model.network[0].in_features
    if transformed.shape[1] != expected:
        raise RuntimeError(
            f"Preprocessor produced {transformed.shape[1]} features, model expects {expected}"
        )
    tensor = torch.as_tensor(transformed, dtype=torch.float32, device=device)
    return model(tensor).cpu().numpy()


def run_inference(
    frame: pd.DataFrame,
    model: AvocadoMLP,
    preprocessor: object,
    device: torch.device,
) -> pd.DataFrame:
    working = validate_input(frame)
    target_mask = working["AveragePrice"].isna()
    target_ids = set(working.loc[target_mask, "_prediction_id"].tolist())
    target_dates = sorted(working.loc[target_mask, "Date"].unique())
    predicted_by_id: dict[int, float] = {}

    # Predict one date at a time. Predictions from an earlier target date are
    # inserted into the history, enabling recursive multi-week forecasts.
    for target_date in target_dates:
        prepared = engineer_features(working, drop_incomplete_lags=False)
        ids_for_date = set(
            working.loc[target_mask & working["Date"].eq(target_date), "_prediction_id"].tolist()
        )
        batch = prepared[prepared["_prediction_id"].isin(ids_for_date)].copy()
        if len(batch) != len(ids_for_date):
            raise RuntimeError(f"Could not prepare every target row for {pd.Timestamp(target_date).date()}")

        incomplete = batch[LAG_COLUMNS].isna().any(axis=1)
        if incomplete.any():
            bad = batch.loc[incomplete, ["Date", "region", "type"]].to_dict("records")
            raise ValueError(
                "Not enough price history for target rows. Provide at least 8 previous "
                f"weekly observations for each region/type. Problem rows: {bad[:5]}"
            )

        predictions = predict_batch(model, preprocessor, batch, device)
        for prediction_id, value in zip(batch["_prediction_id"], predictions, strict=True):
            prediction_id = int(prediction_id)
            value = float(value)
            predicted_by_id[prediction_id] = value
            working.loc[working["_prediction_id"].eq(prediction_id), "AveragePrice"] = value

    result = frame.copy()
    result["Date"] = pd.to_datetime(result["Date"], errors="raise").dt.strftime("%Y-%m-%d")
    result["_prediction_id"] = np.arange(len(result), dtype=np.int64)
    result = result[result["_prediction_id"].isin(target_ids)].copy()
    result["PredictedAveragePrice"] = result["_prediction_id"].map(predicted_by_id)
    return result.drop(columns=["_prediction_id"])


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    frame = load_input(args.input, args.demo)
    model, preprocessor = load_model(args.artifacts_dir, device)
    result = run_inference(frame, model, preprocessor, device)

    target_dates = pd.to_datetime(result["Date"])
    if target_dates.max() > TRAINING_END:
        print(
            "WARNING: target dates are later than the training data (2018-03-25). "
            "The code will run, but the estimates may be outdated."
        )
    if target_dates.min() < TIME_ORIGIN:
        print("WARNING: target dates precede the time origin used during training.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Device: {device}")
    print(f"Predicted rows: {len(result)}")
    print(f"Saved predictions to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
