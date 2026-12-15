"""Reproduce V2 tracking metrics, GPS plots and the V1 bias diagnostic.

Run from the repository root: ``python -m src.evaluator.realtime_evaluator``.
It writes ``metrics.json``, ``tracking.png`` and the flight CSV files to ``artifacts/v2_eval``
and reads the committed datasets in ``data/advanced``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

if __package__ in (None, ""):  # run as `python src/evaluator/realtime_evaluator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.algorithm.realtime_factor_graph_v2 import simulate_closed_loop_drone_stream
from src.common.dataset_io import read_table, write_json
from src.common.ins3d import imu_dead_reckoning_3d, initial_state_from_ground_truth
from src.evaluator.reporting import rmse

OUTPUT_DIR = Path("artifacts/v2_eval")
ADVANCED_DATA_DIR = Path("data/advanced")

# The simulation defaults this evaluator checks against: 25 s flight, GPS at 2 Hz with an
# outage from 8 s to 13 s (both ends included).
DURATION_S = 25.0
GPS_PERIOD_S = 0.5
OUTAGE_START_S, OUTAGE_END_S = 8, 13
STREAM_ROUNDING_TOL_M = 0.00051  # streamed positions are rounded to 1 mm

# Columns of v2_closed_loop.csv: t, then x/y/z of the reference, IMU-only and FG v2 flights.
REF_COL, IMU_ONLY_COL, FG_COL = 1, 4, 7


def check_imu(case: str) -> dict[str, dict[str, float]]:
    """Dead-reckon a v1 dataset with and without the true IMU bias removed.

    A small error with the "oracle" bias confirms that the IMU data and the mechanization
    are consistent, so the large raw drift is caused by the bias alone.
    """
    gt = read_table(ADVANCED_DATA_DIR / case / "ground_truth.csv")
    imu = read_table(ADVANCED_DATA_DIR / case / "imu.csv")
    np.testing.assert_allclose(gt[:, 0], imu[:, 0])
    init = initial_state_from_ground_truth(gt[0])

    result = {}
    # Offline diagnostic only. Never feed true bias into the estimator.
    for name, bias in [("raw", 0), ("oracle_bias", gt[:, 10:16])]:
        m = imu[:, 1:7] - bias
        dr = imu_dead_reckoning_3d(imu[:, 0], m[:, :3], m[:, 3:], init)
        error = np.linalg.norm(dr[:, :3] - gt[:, 1:4], axis=1)
        result[name] = dict(rmse_m=rmse(error), final_m=float(error[-1]))
    return result


def _tracking_error(flight: np.ndarray, first_col: int) -> np.ndarray:
    """3D distance to the reference at every step, for the flight starting at ``first_col``."""
    return np.linalg.norm(flight[:, first_col : first_col + 3] - flight[:, REF_COL:4], axis=1)


def _check_saved_files(
    gps: np.ndarray, flight: np.ndarray, streamed_gps: list, metrics: dict[str, float]
) -> None:
    """Self-test: the CSV files must agree with the streamed chunks and the reported metrics."""
    # Every GPS fix shown in the stream is in v2_gps.csv (up to the stream's rounding).
    np.testing.assert_allclose(streamed_gps, gps[:, 1:], atol=STREAM_ROUNDING_TOL_M)
    # Fixes arrive every 0.5 s, except during the outage.
    times = np.arange(0, DURATION_S + GPS_PERIOD_S, GPS_PERIOD_S)
    np.testing.assert_array_equal(
        gps[:, 0], times[(times < OUTAGE_START_S) | (times > OUTAGE_END_S)]
    )
    # Metrics recomputed from the saved trajectories match the ones reported on-line.
    imu_error = _tracking_error(flight, IMU_ONLY_COL)
    np.testing.assert_allclose(np.sqrt(np.mean(imu_error**2)), metrics["tracking_rmse_no_fg_m"])
    np.testing.assert_allclose(imu_error.max(), metrics["tracking_max_no_fg_m"])
    error = _tracking_error(flight, FG_COL)
    np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["tracking_rmse_fg_v2_m"])


def _plot_tracking(plot_path: Path, gps: np.ndarray, flight: np.ndarray) -> None:
    """Left: top-down flight paths with GPS fixes. Right: tracking error over time."""
    fig = Figure(figsize=(12, 5), layout="constrained")
    xy, err = fig.subplots(1, 2)
    for col, color, label in [
        (REF_COL, "black", "Reference"),
        (IMU_ONLY_COL, "#ce4242", "IMU only"),
        (FG_COL, "#008463", "FG v2"),
    ]:
        style = "--" if col == IMU_ONLY_COL else "-"
        xy.plot(flight[:, col], flight[:, col + 1], color=color, linestyle=style, label=label)
        if col != REF_COL:
            err.plot(flight[:, 0], _tracking_error(flight, col), color=color, linestyle=style, label=label)
    xy.scatter(gps[:, 1], gps[:, 2], color="#2563eb", s=22, label="GPS antenna", zorder=4)
    xy.set(xlabel="East (m)", ylabel="North (m)", aspect="equal", title="Spiral / seed 42")
    err.axvspan(OUTAGE_START_S, OUTAGE_END_S, color="grey", alpha=.18, label="GPS outage")
    err.set(xlabel="Time (s)", ylabel="3D tracking error (m)", title="Closed-loop flight")
    for ax in (xy, err):
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(plot_path, dpi=150)


def evaluate(out: Path | None, preset: str, seed: int, window: int) -> dict[str, object]:
    """Run one closed-loop simulation and return its configuration and final metrics.

    When ``out`` is given, the flight is also saved there, cross-checked and plotted.
    """
    events = simulate_closed_loop_drone_stream(
        preset_name=preset, seed=seed, window_size=window, output_dir=out
    )
    streamed_gps = []
    for event in events:
        if event["type"] == "chunk":
            streamed_gps.extend(zip(*(event["gps"][axis] for axis in "xyz")))
    assert event["type"] == "done"
    metrics = event["metrics"]

    if out:
        gps = read_table(out / "v2_gps.csv")
        flight = read_table(out / "v2_closed_loop.csv")
        _check_saved_files(gps, flight, streamed_gps, metrics)
        _plot_tracking(out / "tracking.png", gps, flight)
    return dict(preset=preset, seed=seed, window=window, **metrics)


def main() -> None:
    # The reference run (web configuration) is saved and plotted; the others only report metrics.
    runs = [evaluate(OUTPUT_DIR, "spiral_3d", 42, 12)]
    runs.append(evaluate(None, "spiral_3d", 42, 16))
    for preset in ("spiral_3d", "figure8_3d"):
        for seed in (7, 23, 42):
            if (preset, seed) != ("spiral_3d", 42):
                runs.append(evaluate(None, preset, seed, 12))

    report = dict(runs=runs, imu={case: check_imu(case) for case in ("nominal_3d", "full_challenge")})
    write_json(OUTPUT_DIR / "metrics.json", report)
    for run in runs:
        print(run["preset"], run["seed"], run["window"],
              *(round(run[k], 3) for k in ("tracking_rmse_no_fg_m", "tracking_rmse_fg_v2_m",
                                          "tracking_max_fg_v2_m", "mean_solve_time_ms")))


if __name__ == "__main__":
    main()
