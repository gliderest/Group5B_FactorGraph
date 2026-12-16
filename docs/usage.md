# Usage instructions

## Installation

Create/activate the project virtual environment (`.venv`, Python 3.11+) and install dependencies from `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data generation

Run [`src/data_generator/baseline_generator.py`](../src/data_generator/baseline_generator.py) using one of the three ground-truth modes:

1. **Preset trajectory** (`figure8` or `circle`):
   ```powershell
   .\.venv\Scripts\python.exe src/data_generator/baseline_generator.py --mode preset --preset figure8
   ```
2. **Random Fourier nonlinear trajectory** (controlled by `--seed`):
   ```powershell
   .\.venv\Scripts\python.exe src/data_generator/baseline_generator.py --mode random_fourier --seed 7
   ```
3. **Custom equation** (user-provided `x(t)` and `y(t)` expressions):
   ```powershell
   .\.venv\Scripts\python.exe src/data_generator/baseline_generator.py --mode custom_equation --x-expr "20*cos(0.15*t) + 5*sin(0.45*t)" --y-expr "20*sin(0.15*t)"
   ```

Each run writes `imu.csv`, `gps.csv`, `ground_truth.csv`, and `metadata.json` to `data/baseline/baseline_<mode>/` (override with `--output-dir`).

Optional parameters: `--duration` (s), `--imu-hz`, `--gps-hz`, `--seed`, `--output-dir`.

### Advanced v1 3D Data Generation

Run [`src/data_generator/advanced_generator.py`](../src/data_generator/advanced_generator.py) with a YAML scenario config from `configs/scenarios/` (`nominal_3d.yaml`, `gps_outage.yaml`, `gps_outliers.yaml`, `full_challenge.yaml`):

```powershell
.\.venv\Scripts\python.exe src/data_generator/advanced_generator.py --config configs/scenarios/full_challenge.yaml
```

Each run writes `imu.csv`, `gps.csv`, `ground_truth.csv`, and `metadata.json` to `data/advanced/<scenario_name>/`.

## Running the algorithm

Run the basic Factor-Graph INS/GPS baseline ([`src/algorithm/baseline_factor_graph.py`](../src/algorithm/baseline_factor_graph.py)) on a generated dataset folder, optionally saving the estimated trajectory CSV (`--output`) and a trajectory plot (`--plot`):

```powershell
.\.venv\Scripts\python.exe src/algorithm/baseline_factor_graph.py data/baseline/baseline_preset --output artifacts/est_preset.csv --plot artifacts/baseline_preset.png
```

The script prints position RMSE (in meters) for open-loop IMU dead reckoning, raw GPS, and the Factor-Graph estimate.

## Evaluation

Validate the dataset and print a comparison evaluation table against `ground_truth.csv` using [`src/evaluator/baseline_evaluator.py`](../src/evaluator/baseline_evaluator.py):

```powershell
.\.venv\Scripts\python.exe src/evaluator/baseline_evaluator.py data/baseline/baseline_preset artifacts/est_preset.csv --table artifacts/eval_preset.md --report artifacts/eval_preset.json
```

This outputs a comparison table (`Pos RMSE (m)`, `Pos Max Err (m)`, `Vel RMSE (m/s)`, `Heading RMSE (deg)`) for IMU Dead Reckoning, Raw GPS, and Factor Graph (Baseline).

### Advanced v1 3D Algorithm & Evaluation

Run [`src/algorithm/advanced_factor_graph.py`](../src/algorithm/advanced_factor_graph.py) and [`src/evaluator/advanced_evaluator.py`](../src/evaluator/advanced_evaluator.py) on any scenario in `data/advanced/` (`nominal_3d`, `gps_outage`, `gps_outliers`, `full_challenge`):

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe src/algorithm/advanced_factor_graph.py data/advanced/full_challenge --output artifacts/est_full_challenge.csv
.\.venv\Scripts\python.exe src/evaluator/advanced_evaluator.py data/advanced/full_challenge artifacts/est_full_challenge.csv --table artifacts/eval_full_challenge.md
```

### Real-Time v2 Closed-Loop Drone Stabilization & Web UI

Run the v2 sliding-window Factor Graph simulation or launch the interactive web UI (`http://127.0.0.1:8000`) supporting both v1 and v2:

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe src/algorithm/realtime_factor_graph_v2.py --mode preset --preset spiral_3d --duration 25
.\.venv\Scripts\python.exe src/web/app.py
```

In v2 mode the page shows a small panel in the bottom-right corner with the simulated drone's current position and velocity (FG v2 or IMU only), plus a log with one row every 0.5 s of simulated time. The values come from the `state` field of each stream chunk.

Below the trajectory plots, the page draws the signals over time for both v1 and v2: raw accelerometer and gyroscope samples (100 Hz, body frame), GPS fixes, and the UAV position and velocity per axis, with GPS outages shaded. v2 streams them in the `signals` field of each chunk; v1 returns them in the `signals` field of the `/api/run` result.

The form's "Tham số nhiễu (Noise) và Factor Graph" section sets the standard deviation of every simulated error source (accelerometer and gyroscope white noise, turn-on bias and bias random walk, GPS noise per axis, GPS outlier size, wind gusts in v2; 0 switches a source off) and the factor-graph tuning: window size, keyframe rate, GPS gate and Gauss-Newton iterations for v2; keyframe rate, IRLS iterations and Cauchy scale for v1. The factor graph weights its factors with the same noise values. The defaults reproduce the previous results; out-of-range values are rejected with an error message.
