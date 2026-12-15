"""Baseline validator and table evaluator for 2D INS/GPS Factor-Graph outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as `python src/evaluator/baseline_evaluator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.dataset_io import nearest_index, read_table, validate_dataset_files
from src.common.ins2d import imu_dead_reckoning
from src.common.rotations import wrap_angle
from src.evaluator.reporting import (
    format_metrics_table,
    position_only_metrics,
    rmse,
    save_report,
)

# (metric key, table column title)
METRIC_COLUMNS = [
    ("pos_rmse_m", "Pos RMSE (m)"),
    ("pos_max_err_m", "Pos Max Err (m)"),
    ("vel_rmse_mps", "Vel RMSE (m/s)"),
    ("heading_rmse_deg", "Heading RMSE (deg)"),
]
METRIC_KEYS = [key for key, _ in METRIC_COLUMNS]


def validate_dataset(dataset_dir: Path) -> None:
    """Check required baseline CSV files exist and contain finite values."""
    validate_dataset_files(dataset_dir, {"imu.csv": 4, "gps.csv": 3, "ground_truth.csv": 7})


def _compute_metrics(est_states: np.ndarray, gt_states: np.ndarray) -> dict[str, float]:
    """Compute RMSE and max error against ground-truth [x, y, vx, vy, theta]."""
    pos_err = np.linalg.norm(est_states[:, 0:2] - gt_states[:, 0:2], axis=1)
    vel_err = np.linalg.norm(est_states[:, 2:4] - gt_states[:, 2:4], axis=1)
    heading_err = wrap_angle(est_states[:, 4] - gt_states[:, 4])
    return {
        "pos_rmse_m": rmse(pos_err),
        "pos_max_err_m": float(np.max(pos_err)),
        "vel_rmse_mps": rmse(vel_err),
        "heading_rmse_deg": float(np.degrees(rmse(heading_err))),
    }


def evaluate_trajectory(
    dataset_dir: Path,
    estimated_csv: Path,
    table_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[dict[str, dict[str, float | None]], str]:
    """Validate dataset and evaluate IMU DR, Raw GPS, and Factor Graph in a table.

    Returns ``(results, table)``: the metrics per method and the Markdown table.
    """
    validate_dataset(dataset_dir)
    if not estimated_csv.is_file():
        raise FileNotFoundError(f"Missing estimated trajectory file: {estimated_csv}")

    imu = read_table(dataset_dir / "imu.csv")
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")
    est = read_table(estimated_csv)

    if est.ndim != 2 or est.shape[1] < 6:
        raise ValueError(f"Expected >= 6 columns in {estimated_csv}, got {est.shape}")
    if est.shape[0] != gt.shape[0]:
        raise ValueError(
            f"Length mismatch: estimated has {est.shape[0]} rows, ground_truth has {gt.shape[0]}"
        )
    if not np.all(np.isfinite(est)):
        raise ValueError(f"Non-finite values detected in {estimated_csv}")
    if not np.allclose(est[:, 0], gt[:, 0], atol=1e-4):
        raise ValueError("Timestamp mismatch between estimated CSV and ground_truth.csv")

    gt_states = gt[:, 1:6]  # [x, y, vx, vy, theta]

    # Reference 1: open-loop IMU integration from the true initial state.
    imu_dr_states = imu_dead_reckoning(imu[:, 0], imu[:, 1:3], imu[:, 3], gt_states[0])

    # Reference 2: raw GPS fixes, each compared with the ground truth closest in time.
    gps_idx = nearest_index(gt[:, 0], gps[:, 0])
    gps_err = np.linalg.norm(gps[:, 1:3] - gt_states[gps_idx, 0:2], axis=1)

    rows = [
        ("IMU Dead Reckoning", dict(_compute_metrics(imu_dr_states, gt_states))),
        ("Raw GPS", position_only_metrics(gps_err, METRIC_KEYS)),
        ("Factor Graph (Baseline)", dict(_compute_metrics(est[:, 1:6], gt_states))),
    ]
    table_str = format_metrics_table(METRIC_COLUMNS, rows)
    results = {name: m for name, m in rows}

    save_report(results, table_str, table_path, report_path)
    return results, table_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline INS/GPS table evaluator")
    parser.add_argument("dataset", type=Path, help="Path to baseline CSV dataset folder")
    parser.add_argument("estimated", type=Path, help="Path to estimated trajectory CSV")
    parser.add_argument("--table", type=Path, default=None, help="Optional Markdown table output path")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    _, table_str = evaluate_trajectory(
        args.dataset, args.estimated, table_path=args.table, report_path=args.report
    )
    print(table_str)


if __name__ == "__main__":
    main()
