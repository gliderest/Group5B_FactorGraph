"""v1 3D validator and table evaluator for advanced INS/GPS Factor-Graph outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as `python src/evaluator/advanced_evaluator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.dataset_io import (
    nearest_index,
    read_metadata,
    read_table,
    validate_dataset_files,
)
from src.common.ins3d import POS, ROT, VEL, imu_dead_reckoning_3d, initial_state_from_ground_truth
from src.common.rotations import rotvec_to_rpy, wrap_angle
from src.evaluator.reporting import (
    format_metrics_table,
    position_only_metrics,
    rmse,
    save_report,
)

# (metric key, table column title)
METRIC_COLUMNS = [
    ("pos_rmse_m", "Pos RMSE (m)"),
    ("pos_max_err_m", "Pos Max (m)"),
    ("vel_rmse_mps", "Vel RMSE (m/s)"),
    ("roll_rmse_deg", "Roll RMSE (deg)"),
    ("pitch_rmse_deg", "Pitch RMSE (deg)"),
    ("yaw_rmse_deg", "Yaw RMSE (deg)"),
]
METRIC_KEYS = [key for key, _ in METRIC_COLUMNS]


def validate_advanced_dataset(dataset_dir: Path) -> None:
    """Check required v1 3D CSV files exist and contain finite values."""
    validate_dataset_files(dataset_dir, {"imu.csv": 7, "gps.csv": 4, "ground_truth.csv": 16})


def _compute_3d_metrics(
    pos_est: np.ndarray,
    vel_est: np.ndarray,
    rpy_est: np.ndarray,
    gt: np.ndarray,
) -> dict[str, float]:
    """Errors against ground-truth rows ``t, x, y, z, vx, vy, vz, roll, pitch, yaw, ...``."""
    pos_err = np.linalg.norm(pos_est - gt[:, 1:4], axis=1)
    vel_err = np.linalg.norm(vel_est - gt[:, 4:7], axis=1)
    rpy_err = np.degrees(wrap_angle(rpy_est - gt[:, 7:10]))
    return {
        "pos_rmse_m": rmse(pos_err),
        "pos_max_err_m": float(np.max(pos_err)),
        "vel_rmse_mps": rmse(vel_err),
        "roll_rmse_deg": rmse(rpy_err[:, 0]),
        "pitch_rmse_deg": rmse(rpy_err[:, 1]),
        "yaw_rmse_deg": rmse(rpy_err[:, 2]),
    }


def evaluate_advanced(
    dataset_dir: Path,
    estimated_csv: Path,
    table_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[dict[str, dict[str, float | None]], str]:
    """Evaluate 3D IMU DR, Raw GPS, and Advanced Factor Graph in a comparison table.

    Returns ``(results, table)``: the metrics per method and the Markdown table.
    """
    validate_advanced_dataset(dataset_dir)
    if not estimated_csv.is_file():
        raise FileNotFoundError(f"Missing estimated trajectory file: {estimated_csv}")

    meta = read_metadata(dataset_dir)
    imu = read_table(dataset_dir / "imu.csv")
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")
    est = read_table(estimated_csv)

    if est.ndim != 2 or est.shape[1] < 10 or est.shape[0] != gt.shape[0]:
        raise ValueError(f"Invalid estimated CSV shape {est.shape} vs gt {gt.shape}")
    if not np.all(np.isfinite(est)):
        raise ValueError(f"Non-finite values detected in {estimated_csv}")

    # Reference 1: open-loop IMU integration from the true initial state.
    init_state = initial_state_from_ground_truth(gt[0])
    dr_full = imu_dead_reckoning_3d(imu[:, 0], imu[:, 1:4], imu[:, 4:7], init_state)
    dr_rpy = rotvec_to_rpy(dr_full[:, ROT])

    # Reference 2: raw GPS fixes (time stamps corrected), compared with the closest ground truth.
    time_offset_s = float(meta.get("gps_time_offset_s", 0.0))
    gps_idx = nearest_index(gt[:, 0], gps[:, 0] - time_offset_s)
    gps_err = np.linalg.norm(gps[:, 1:4] - gt[gps_idx, 1:4], axis=1)

    rows = [
        (
            "IMU Dead Reckoning (3D)",
            dict(_compute_3d_metrics(dr_full[:, POS], dr_full[:, VEL], dr_rpy, gt)),
        ),
        ("Raw GPS (3D)", position_only_metrics(gps_err, METRIC_KEYS)),
        (
            "Factor Graph (v1 3D)",
            dict(_compute_3d_metrics(est[:, 1:4], est[:, 4:7], est[:, 7:10], gt)),
        ),
    ]
    table_str = format_metrics_table(METRIC_COLUMNS, rows)
    results = {name: m for name, m in rows}

    save_report(results, table_str, table_path, report_path)
    return results, table_str


def main() -> None:
    parser = argparse.ArgumentParser(description="v1 3D INS/GPS table evaluator")
    parser.add_argument("dataset", type=Path, help="Path to advanced CSV dataset folder")
    parser.add_argument("estimated", type=Path, help="Path to estimated 3D trajectory CSV")
    parser.add_argument("--table", type=Path, default=None, help="Optional Markdown table path")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    _, table_str = evaluate_advanced(
        args.dataset, args.estimated, table_path=args.table, report_path=args.report
    )
    print(table_str)


if __name__ == "__main__":
    main()
