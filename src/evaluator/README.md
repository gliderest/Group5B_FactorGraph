# Evaluator and validator

[`baseline_evaluator.py`](baseline_evaluator.py) validates a baseline CSV dataset folder and evaluates an estimated trajectory CSV (`t, x, y, vx, vy, theta`) against `ground_truth.csv`.

## Metrics and units

- **`pos_rmse_m`** (`m`): $\sqrt{\frac{1}{N}\sum_{k=1}^N \|\hat{\mathbf{p}}_k - \mathbf{p}_k\|_2^2}$
- **`pos_max_err_m`** (`m`): $\max_k \|\hat{\mathbf{p}}_k - \mathbf{p}_k\|_2$
- **`vel_rmse_mps`** (`m/s`): $\sqrt{\frac{1}{N}\sum_{k=1}^N \|\hat{\mathbf{v}}_k - \mathbf{v}_k\|_2^2}$
- **`heading_rmse_rad`** (`rad`) / **`heading_rmse_deg`** (`deg`): RMSE of wrapped heading error $\operatorname{wrap}(\hat{\theta}_k - \theta_k) \in [-\pi, \pi]$

## Validity conditions and error handling

- `dataset` folder must contain `imu.csv` (4 cols), `gps.csv` (3 cols), `ground_truth.csv` (7 cols), and `metadata.json`.
- `estimated` CSV must contain at least 6 columns (`t, x, y, vx, vy, theta`), match the row count of `ground_truth.csv`, and match timestamps within `1e-4` s.
- All values must be finite (no `NaN` or `Inf`); otherwise `FileNotFoundError` or `ValueError` is raised.

## How to run

```powershell
.\.venv\Scripts\python.exe src/evaluator/baseline_evaluator.py data/baseline/baseline_preset artifacts/est_preset.csv --plot artifacts/eval_preset.png --report artifacts/eval_preset.json
```
