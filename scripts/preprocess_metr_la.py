from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean METR-LA speed data and build spatio-temporal windows."
    )
    parser.add_argument("--speed-csv", default="data/raw/vel_metr_la.csv")
    parser.add_argument("--adj-csv", default="data/raw/wam_metr_la.csv")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--input-len", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--missing-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat speed value 0 as missing data.",
    )
    parser.add_argument(
        "--save-clean-csv",
        action="store_true",
        help="Also save cleaned speed and normalized adjacency CSV files.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional smoke-test limit after window construction.",
    )
    return parser.parse_args()


def read_speed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "timestamp"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def clean_speed(df: pd.DataFrame, missing_zero: bool = True) -> pd.DataFrame:
    cleaned = df.copy()
    if missing_zero:
        cleaned = cleaned.mask(cleaned <= 0)

    full_index = pd.date_range(cleaned.index.min(), cleaned.index.max(), freq="5min")
    cleaned = cleaned.reindex(full_index)
    cleaned.index.name = "timestamp"

    cleaned = cleaned.interpolate(method="time", limit_direction="both")
    cleaned = cleaned.ffill().bfill()
    return cleaned.astype(np.float32)


def read_adjacency(path: Path, n_nodes: int) -> np.ndarray:
    adj = pd.read_csv(path, header=None).to_numpy(dtype=np.float32)
    if adj.shape != (n_nodes, n_nodes):
        raise ValueError(f"Adjacency shape {adj.shape} does not match ({n_nodes}, {n_nodes}).")
    if np.isnan(adj).any():
        raise ValueError("Adjacency matrix contains NaN values.")
    return np.clip(adj, 0.0, 1.0)


def normalize_adjacency(adj: np.ndarray, add_self_loop: bool = True) -> np.ndarray:
    a = adj.astype(np.float32).copy()
    if add_self_loop:
        a = a + np.eye(a.shape[0], dtype=np.float32)

    degree = a.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5, where=degree > 0)
    degree_inv_sqrt[degree <= 0] = 0.0
    d_inv_sqrt = np.diag(degree_inv_sqrt.astype(np.float32))
    return (d_inv_sqrt @ a @ d_inv_sqrt).astype(np.float32)


def build_windows(values: np.ndarray, input_len: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    total_len = input_len + horizon
    if len(values) < total_len:
        raise ValueError("Not enough time steps to build windows.")

    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=total_len, axis=0)
    windows = np.moveaxis(windows, -1, 1)

    x = windows[:, :input_len, :]
    y = windows[:, input_len:, :]

    x = np.transpose(x, (0, 2, 1))[:, :, None, :]
    y = np.transpose(y, (0, 2, 1))
    return x.astype(np.float32), y.astype(np.float32)


def split_indices(n_samples: int, train_ratio: float, val_ratio: float) -> tuple[slice, slice, slice]:
    train_end = int(n_samples * train_ratio)
    val_end = train_end + int(n_samples * val_ratio)
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, n_samples)


def standardize_by_train(
    x: np.ndarray,
    y: np.ndarray,
    train_slice: slice,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    train_values = x[train_slice]
    mean = float(train_values.mean())
    std = float(train_values.std())
    if std == 0.0:
        std = 1.0

    x_scaled = ((x - mean) / std).astype(np.float32)
    y_scaled = ((y - mean) / std).astype(np.float32)
    return x_scaled, y_scaled, {"mean": mean, "std": std}


def speed_to_class(avg_speed: np.ndarray) -> np.ndarray:
    labels = np.zeros_like(avg_speed, dtype=np.int64)
    labels[(avg_speed < 60.0) & (avg_speed >= 45.0)] = 1
    labels[(avg_speed < 45.0) & (avg_speed >= 30.0)] = 2
    labels[avg_speed < 30.0] = 3
    return labels


def speed_to_quantile_class(
    avg_speed: np.ndarray,
    train_slice: slice,
) -> tuple[np.ndarray, list[float]]:
    q25, q50, q75 = np.quantile(avg_speed[train_slice].reshape(-1), [0.25, 0.5, 0.75])
    labels = np.zeros_like(avg_speed, dtype=np.int64)
    labels[(avg_speed < q75) & (avg_speed >= q50)] = 1
    labels[(avg_speed < q50) & (avg_speed >= q25)] = 2
    labels[avg_speed < q25] = 3
    return labels, [float(q25), float(q50), float(q75)]


def save_split(
    out_dir: Path,
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    y_class_threshold: np.ndarray,
    y_class_quantile: np.ndarray,
    target_timestamps: np.ndarray,
    split_slice: slice,
) -> None:
    np.savez_compressed(
        out_dir / f"{name}.npz",
        x=x[split_slice],
        y=y[split_slice],
        y_class=y_class_threshold[split_slice],
        y_class_threshold=y_class_threshold[split_slice],
        y_class_quantile=y_class_quantile[split_slice],
        target_timestamps=target_timestamps[split_slice],
    )


def main() -> None:
    args = parse_args()
    speed_path = Path(args.speed_csv)
    adj_path = Path(args.adj_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_speed = read_speed(speed_path)
    cleaned_speed = clean_speed(raw_speed, missing_zero=args.missing_zero)
    adj = read_adjacency(adj_path, n_nodes=cleaned_speed.shape[1])
    adj_norm = normalize_adjacency(adj)

    values = cleaned_speed.to_numpy(dtype=np.float32)
    x_raw, y_raw = build_windows(values, args.input_len, args.horizon)
    if args.max_samples is not None:
        x_raw = x_raw[: args.max_samples]
        y_raw = y_raw[: args.max_samples]

    train_slice, val_slice, test_slice = split_indices(
        len(x_raw), args.train_ratio, args.val_ratio
    )
    x, y, scaler = standardize_by_train(x_raw, y_raw, train_slice)

    avg_future_speed = y_raw.mean(axis=1)
    y_class_threshold = speed_to_class(avg_future_speed)
    y_class_quantile, quantile_thresholds = speed_to_quantile_class(
        avg_future_speed, train_slice
    )

    all_targets = np.array(
        cleaned_speed.index[args.input_len : args.input_len + len(y_raw) + args.horizon - 1]
    )
    target_windows = np.lib.stride_tricks.sliding_window_view(
        all_targets, window_shape=args.horizon, axis=0
    )[: len(y_raw)]

    np.save(out_dir / "adjacency.npy", adj.astype(np.float32))
    np.save(out_dir / "adjacency_norm.npy", adj_norm)

    save_split(out_dir, "train", x, y, y_class_threshold, y_class_quantile, target_windows, train_slice)
    save_split(out_dir, "val", x, y, y_class_threshold, y_class_quantile, target_windows, val_slice)
    save_split(out_dir, "test", x, y, y_class_threshold, y_class_quantile, target_windows, test_slice)

    if args.save_clean_csv:
        cleaned_speed.to_csv(out_dir / "speed_clean.csv")
        pd.DataFrame(adj_norm).to_csv(out_dir / "adjacency_norm.csv", header=False, index=False)

    report = {
        "raw_speed_shape": list(raw_speed.shape),
        "cleaned_speed_shape": list(cleaned_speed.shape),
        "adjacency_shape": list(adj.shape),
        "input_len": args.input_len,
        "horizon": args.horizon,
        "x_shape": list(x.shape),
        "y_shape": list(y.shape),
        "y_class_shape": list(y_class_threshold.shape),
        "splits": {
            "train": len(x[train_slice]),
            "val": len(x[val_slice]),
            "test": len(x[test_slice]),
        },
        "raw_zero_count": int((raw_speed == 0).sum().sum()),
        "raw_all_zero_rows": int((raw_speed == 0).all(axis=1).sum()),
        "remaining_nan_count": int(cleaned_speed.isna().sum().sum()),
        "scaler": scaler,
        "threshold_class_counts": {
            "train": np.bincount(y_class_threshold[train_slice].reshape(-1), minlength=4).tolist(),
            "val": np.bincount(y_class_threshold[val_slice].reshape(-1), minlength=4).tolist(),
            "test": np.bincount(y_class_threshold[test_slice].reshape(-1), minlength=4).tolist(),
        },
        "quantile_class_counts": {
            "train": np.bincount(y_class_quantile[train_slice].reshape(-1), minlength=4).tolist(),
            "val": np.bincount(y_class_quantile[val_slice].reshape(-1), minlength=4).tolist(),
            "test": np.bincount(y_class_quantile[test_slice].reshape(-1), minlength=4).tolist(),
        },
        "quantile_thresholds_from_train": {
            "q25": quantile_thresholds[0],
            "q50": quantile_thresholds[1],
            "q75": quantile_thresholds[2],
        },
    }
    (out_dir / "preprocess_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
