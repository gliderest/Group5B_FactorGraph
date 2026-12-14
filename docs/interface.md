# Interface specification

## 1. Problem definition

Estimate the 2D (baseline) or 3D 6-DoF (v1 advanced) trajectory of an autonomous vehicle or UAV by fusing high-rate IMU measurements (50–100 Hz) with lower-rate GPS observations (2 Hz) using a Factor-Graph nonlinear least-squares solver.

## 2. Input data

Each dataset is stored as a directory containing separated CSV files and `metadata.json`:

| File | Fields | Unit | Required | Description |
|---|---|---|---|---|
| `imu.csv` | Baseline: `t, ax, ay, gyro`<br>v1: `t, ax, ay, az, gx, gy, gz` | `s`, `m/s^2`, `rad/s` | Yes | High-rate inertial measurements in body frame |
| `gps.csv` | Baseline: `t, x, y`<br>v1: `t, x, y, z` | `s`, `m` | Yes | Low-rate GPS position observations in world/ENU frame |
| `ground_truth.csv` | Baseline: `t, x, y, vx, vy, theta, omega`<br>v1: `t, x, y, z, vx, vy, vz, roll, pitch, yaw, bax, bay, baz, bgx, bgy, bgz` | `s`, `m`, `m/s`, `rad`, `rad/s`, `m/s^2` | For evaluation | Reference trajectory and true IMU biases |
| `metadata.json` | JSON object | - | Yes | Sampling rates, noise/bias stds, `lever_arm_b`, `gps_time_offset_s`, `gps_outages`, `seed` |

## 3. Algorithm output

| File / Field | Type/shape | Unit | Description |
|---|---|---|---|
| `estimated.csv` | `t, x, y, vx, vy, theta` (baseline) | `s`, `m`, `m/s`, `rad` | Estimated trajectory aligned to `imu.csv` timestamps |

## 4. Program entry point

```text
# Baseline data generator
.\.venv\Scripts\python.exe src/data_generator/baseline_generator.py --mode preset --preset figure8

# Advanced v1 data generator
.\.venv\Scripts\python.exe src/data_generator/advanced_generator.py --config configs/scenarios/full_challenge.yaml

# Baseline factor-graph algorithm
.\.venv\Scripts\python.exe src/algorithm/baseline_factor_graph.py data/baseline/baseline_preset --output artifacts/est_preset.csv

# Advanced v1 3D factor-graph algorithm
.\.venv\Scripts\python.exe src/algorithm/advanced_factor_graph.py data/advanced/full_challenge --output artifacts/est_full_challenge.csv

# Baseline table evaluator
.\.venv\Scripts\python.exe src/evaluator/baseline_evaluator.py data/baseline/baseline_preset artifacts/est_preset.csv

# Advanced v1 3D table evaluator
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe src/evaluator/advanced_evaluator.py data/advanced/full_challenge artifacts/est_full_challenge.csv --table artifacts/eval_full_challenge.md
```

## 5. Versioning and compatibility

- Interface version: `1.0.0`
- Latest change: Added v1 3D 6-DoF CSV schema (`imu.csv`, `gps.csv`, `ground_truth.csv`, `metadata.json`) while preserving baseline 2D CSV compatibility.
- Backward-compatibility policy: Baseline 2D datasets remain supported by `baseline_factor_graph.py` and `baseline_evaluator.py`.
