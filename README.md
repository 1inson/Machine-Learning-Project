# Machine Learning Project: METR-LA Traffic Forecasting and Classification

This project uses METR-LA traffic speed data and a 207-node sensor adjacency matrix.

## Data

Expected local files:

```text
data/raw/vel_metr_la.csv
data/raw/wam_metr_la.csv
```

These raw data files are intentionally ignored by Git because they are large.

## Preprocessing

Build cleaned tensors with:

```bash
python scripts/preprocess_metr_la.py ^
  --speed-csv data/raw/vel_metr_la.csv ^
  --adj-csv data/raw/wam_metr_la.csv ^
  --out-dir data/processed
```

Generated files:

```text
data/processed/train.npz
data/processed/val.npz
data/processed/test.npz
data/processed/adjacency.npy
data/processed/adjacency_norm.npy
data/processed/preprocess_report.json
```

Tensor shapes:

```text
X: [samples, 207, 1, 12]
Y: [samples, 207, 12]
```

The main task is speed forecasting. Classification labels are derived from future average speed.

## Planned Models

1. HA / VAR baselines
2. GRU
3. STGCN
4. DCRNN or spatio-temporal attention model

## Baselines

Run the baseline models with:

```bash
python scripts/run_baselines.py
```

Implemented baselines:

```text
Persistence: repeat the latest observed speed for all future steps
HA: historical average by weekday and time of day
VAR: ridge-regularized vector autoregression
```

The script writes:

```text
outputs/baselines/baseline_summary.csv
outputs/baselines/baseline_details.json
```
