# Evaluator and validator

[`baseline_evaluator.py`](baseline_evaluator.py) validates a baseline CSV dataset folder and prints a comparison evaluation table for **IMU Dead Reckoning**, **Raw GPS**, and **Factor Graph (Baseline)** against `ground_truth.csv`.

## Metrics and units

- **`Pos RMSE (m)`** (`m`): $\sqrt{\frac{1}{N}\sum_{k=1}^N \|\hat{\mathbf{p}}_k - \mathbf{p}_k\|_2^2}$
- **`Pos Max Err (m)`** (`m`): $\max_k \|\hat{\mathbf{p}}_k - \mathbf{p}_k\|_2$
- **`Vel RMSE (m/s)`** (`m/s`): $\sqrt{\frac{1}{N}\sum_{k=1}^N \|\hat{\mathbf{v}}_k - \mathbf{v}_k\|_2^2}$
- **`Heading RMSE (deg)`** (`deg`): $\frac{180}{\pi}\sqrt{\frac{1}{N}\sum_{k=1}^N \operatorname{wrap}(\hat{\theta}_k - \theta_k)^2}$

## Validity conditions and error handling

- `dataset` folder must contain `imu.csv` (4 cols), `gps.csv` (3 cols), `ground_truth.csv` (7 cols), and `metadata.json`.
- `estimated` CSV must contain at least 6 columns (`t, x, y, vx, vy, theta`), match the row count of `ground_truth.csv`, and match timestamps within `1e-4` s.
- All values must be finite (no `NaN` or `Inf`); otherwise `FileNotFoundError` or `ValueError` is raised.

## How to run

```powershell
.\.venv\Scripts\python.exe src/evaluator/baseline_evaluator.py data/baseline/baseline_preset artifacts/est_preset.csv --table artifacts/eval_preset.md --report artifacts/eval_preset.json
```
