from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Persistence, HA, and VAR baselines.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--out-dir", default="outputs/baselines")
    parser.add_argument("--var-lag", type=int, default=6)
    parser.add_argument("--var-alpha", type=float, default=10.0)
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
    )
    return parser.parse_args()


def load_npz(data_dir: Path, split: str) -> dict[str, np.ndarray]:
    data = np.load(data_dir / f"{split}.npz", allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_report(data_dir: Path) -> dict:
    return json.loads((data_dir / "preprocess_report.json").read_text(encoding="utf-8"))


def inverse_zscore(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return values * std + mean


def persistence_predict(x: np.ndarray, horizon: int) -> np.ndarray:
    last_speed = x[:, :, 0, -1]
    return np.repeat(last_speed[:, :, None], horizon, axis=2).astype(np.float32)


def timestamp_key(values: np.ndarray) -> pd.MultiIndex:
    times = pd.to_datetime(values.reshape(-1))
    return pd.MultiIndex.from_arrays(
        [times.weekday, times.hour, times.minute],
        names=["weekday", "hour", "minute"],
    )


def fit_ha(train: dict[str, np.ndarray]) -> tuple[pd.DataFrame, np.ndarray]:
    y_train = train["y"]
    timestamps = train["target_timestamps"]
    n_nodes = y_train.shape[1]

    flat_y = np.transpose(y_train, (0, 2, 1)).reshape(-1, n_nodes)
    keys = timestamp_key(timestamps)
    table = pd.DataFrame(flat_y, index=keys)
    ha_table = table.groupby(level=["weekday", "hour", "minute"]).mean()
    fallback = flat_y.mean(axis=0).astype(np.float32)
    return ha_table, fallback


def ha_predict(
    ha_table: pd.DataFrame,
    fallback: np.ndarray,
    target_timestamps: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    n_samples, horizon = target_timestamps.shape
    pred = np.empty((n_samples * horizon, n_nodes), dtype=np.float32)
    keys = timestamp_key(target_timestamps)

    for i, key in enumerate(keys):
        if key in ha_table.index:
            pred[i] = ha_table.loc[key].to_numpy(dtype=np.float32)
        else:
            pred[i] = fallback

    pred = pred.reshape(n_samples, horizon, n_nodes)
    return np.transpose(pred, (0, 2, 1)).astype(np.float32)


def fit_var(train: dict[str, np.ndarray], lag: int, alpha: float) -> Ridge:
    x_train = train["x"][:, :, 0, -lag:]
    y_next = train["y"][:, :, 0]

    features = np.transpose(x_train, (0, 2, 1)).reshape(len(x_train), -1)
    model = Ridge(alpha=alpha)
    model.fit(features, y_next)
    return model


def var_predict(model: Ridge, x: np.ndarray, lag: int, horizon: int) -> np.ndarray:
    history = x[:, :, 0, -lag:].astype(np.float32)
    preds = []

    for _ in range(horizon):
        features = np.transpose(history, (0, 2, 1)).reshape(len(history), -1)
        next_step = model.predict(features).astype(np.float32)
        preds.append(next_step)
        history = np.concatenate([history[:, :, 1:], next_step[:, :, None]], axis=2)

    return np.stack(preds, axis=2).astype(np.float32)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mask = np.abs(y_true) > 5.0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def threshold_class(avg_speed: np.ndarray) -> np.ndarray:
    labels = np.zeros_like(avg_speed, dtype=np.int64)
    labels[(avg_speed < 60.0) & (avg_speed >= 45.0)] = 1
    labels[(avg_speed < 45.0) & (avg_speed >= 30.0)] = 2
    labels[avg_speed < 30.0] = 3
    return labels


def quantile_class(avg_speed: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    q25, q50, q75 = thresholds["q25"], thresholds["q50"], thresholds["q75"]
    labels = np.zeros_like(avg_speed, dtype=np.int64)
    labels[(avg_speed < q75) & (avg_speed >= q50)] = 1
    labels[(avg_speed < q50) & (avg_speed >= q25)] = 2
    labels[avg_speed < q25] = 3
    return labels


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    return {
        "accuracy": float(accuracy_score(true_flat, pred_flat)),
        "macro_f1": float(f1_score(true_flat, pred_flat, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true_flat, pred_flat, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(true_flat, pred_flat, labels=[0, 1, 2, 3]).tolist(),
    }


def evaluate_prediction(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    scaler: dict[str, float],
    quantile_thresholds: dict[str, float],
) -> dict:
    y_true = inverse_zscore(y_true_scaled, scaler["mean"], scaler["std"])
    y_pred = inverse_zscore(y_pred_scaled, scaler["mean"], scaler["std"])

    true_avg = y_true.mean(axis=1)
    pred_avg = y_pred.mean(axis=1)
    return {
        "forecast": regression_metrics(y_true, y_pred),
        "threshold_classification": classification_metrics(
            threshold_class(true_avg), threshold_class(pred_avg)
        ),
        "quantile_classification": classification_metrics(
            quantile_class(true_avg, quantile_thresholds),
            quantile_class(pred_avg, quantile_thresholds),
        ),
    }


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = load_report(data_dir)
    scaler = report["scaler"]
    quantile_thresholds = report["quantile_thresholds_from_train"]

    train = load_npz(data_dir, "train")
    eval_data = {split: load_npz(data_dir, split) for split in args.eval_splits}
    horizon = train["y"].shape[2]
    n_nodes = train["y"].shape[1]

    ha_table, ha_fallback = fit_ha(train)
    var_model = fit_var(train, lag=args.var_lag, alpha=args.var_alpha)

    results: list[dict] = []
    detailed: dict[str, dict] = {}

    for split, data in eval_data.items():
        predictions = {
            "Persistence": persistence_predict(data["x"], horizon),
            "HA": ha_predict(ha_table, ha_fallback, data["target_timestamps"], n_nodes),
            f"VAR(lag={args.var_lag})": var_predict(var_model, data["x"], args.var_lag, horizon),
        }

        for model_name, pred in predictions.items():
            metrics = evaluate_prediction(data["y"], pred, scaler, quantile_thresholds)
            detailed[f"{split}/{model_name}"] = metrics
            results.append(
                {
                    "split": split,
                    "model": model_name,
                    **metrics["forecast"],
                    "threshold_accuracy": metrics["threshold_classification"]["accuracy"],
                    "threshold_macro_f1": metrics["threshold_classification"]["macro_f1"],
                    "threshold_weighted_f1": metrics["threshold_classification"]["weighted_f1"],
                    "quantile_accuracy": metrics["quantile_classification"]["accuracy"],
                    "quantile_macro_f1": metrics["quantile_classification"]["macro_f1"],
                    "quantile_weighted_f1": metrics["quantile_classification"]["weighted_f1"],
                }
            )

    summary = pd.DataFrame(results)
    summary.to_csv(out_dir / "baseline_summary.csv", index=False)
    (out_dir / "baseline_details.json").write_text(
        json.dumps(detailed, indent=2), encoding="utf-8"
    )

    with pd.option_context("display.max_columns", None, "display.width", 180):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
