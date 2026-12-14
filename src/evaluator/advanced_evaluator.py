"""v1 3D validator and table evaluator for advanced INS/GPS Factor-Graph outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.algorithm.advanced_factor_graph import imu_dead_reckoning_3d


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def validate_advanced_dataset(dataset_dir: Path) -> None:
    """Check required v1 3D CSV files exist and contain finite values."""
    for name in ["imu.csv", "gps.csv", "ground_truth.csv", "metadata.json"]:
        path = dataset_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {path}")

    for csv_name, expected_cols in [
        ("imu.csv", 7),
        ("gps.csv", 4),
        ("ground_truth.csv", 16),
    ]:
        arr = np.loadtxt(dataset_dir / csv_name, delimiter=",", skiprows=1)
        if arr.ndim != 2 or arr.shape[1] != expected_cols or arr.shape[0] < 2:
            raise ValueError(f"Invalid shape {arr.shape} in {csv_name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {csv_name}")


def _compute_3d_metrics(
    pos_est: np.ndarray,
    vel_est: np.ndarray,
    rpy_est: np.ndarray,
    gt: np.ndarray,
) -> dict[str, float]:
    pos_err = np.linalg.norm(pos_est - gt[:, 1:4], axis=1)
    vel_err = np.linalg.norm(vel_est - gt[:, 4:7], axis=1)
    rpy_err = np.degrees(_wrap_angle(rpy_est - gt[:, 7:10]))
    return {
        "pos_rmse_m": float(np.sqrt(np.mean(pos_err**2))),
        "pos_max_err_m": float(np.max(pos_err)),
        "vel_rmse_mps": float(np.sqrt(np.mean(vel_err**2))),
        "roll_rmse_deg": float(np.sqrt(np.mean(rpy_err[:, 0] ** 2))),
        "pitch_rmse_deg": float(np.sqrt(np.mean(rpy_err[:, 1] ** 2))),
        "yaw_rmse_deg": float(np.sqrt(np.mean(rpy_err[:, 2] ** 2))),
    }


def _format_table(rows: list[tuple[str, dict[str, float | None]]]) -> str:
    lines = [
        "| Method | Pos RMSE (m) | Pos Max (m) | Vel RMSE (m/s) | Roll RMSE (deg) | Pitch RMSE (deg) | Yaw RMSE (deg) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        def fmt(k: str) -> str:
            return f"{m[k]:.3f}" if m[k] is not None else "N/A"

        lines.append(
            f"| {name} | {fmt('pos_rmse_m')} | {fmt('pos_max_err_m')} | {fmt('vel_rmse_mps')} "
            f"| {fmt('roll_rmse_deg')} | {fmt('pitch_rmse_deg')} | {fmt('yaw_rmse_deg')} |"
        )
    return "\n".join(lines)


def evaluate_advanced(
    dataset_dir: Path,
    estimated_csv: Path,
    table_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[dict[str, dict[str, float | None]], str]:
    """Evaluate 3D IMU DR, Raw GPS, and Advanced Factor Graph in a comparison table."""
    validate_advanced_dataset(dataset_dir)
    if not estimated_csv.is_file():
        raise FileNotFoundError(f"Missing estimated trajectory file: {estimated_csv}")

    meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    imu = np.loadtxt(dataset_dir / "imu.csv", delimiter=",", skiprows=1)
    gps = np.loadtxt(dataset_dir / "gps.csv", delimiter=",", skiprows=1)
    gt = np.loadtxt(dataset_dir / "ground_truth.csv", delimiter=",", skiprows=1)
    est = np.loadtxt(estimated_csv, delimiter=",", skiprows=1)

    if est.ndim != 2 or est.shape[1] < 10 or est.shape[0] != gt.shape[0]:
        raise ValueError(f"Invalid estimated CSV shape {est.shape} vs gt {gt.shape}")
    if not np.all(np.isfinite(est)):
        raise ValueError(f"Non-finite values detected in {estimated_csv}")

    r0 = Rotation.from_euler("ZYX", [gt[0, 9], gt[0, 8], gt[0, 7]], degrees=False).as_rotvec()
    init_state = np.concatenate([gt[0, 1:4], gt[0, 4:7], r0, np.zeros(6)])
    dr_full = imu_dead_reckoning_3d(imu[:, 0], imu[:, 1:4], imu[:, 4:7], init_state)
    dr_rpy = Rotation.from_rotvec(dr_full[:, 6:9]).as_euler("ZYX", degrees=False)[:, [2, 1, 0]]

    time_offset_s = float(meta.get("gps_time_offset_s", 0.0))
    gps_idx = np.argmin(np.abs(gt[:, 0][:, None] - (gps[:, 0] - time_offset_s)[None, :]), axis=0)
    gps_err = np.linalg.norm(gps[:, 1:4] - gt[gps_idx, 1:4], axis=1)

    imu_metrics: dict[str, float | None] = dict(
        _compute_3d_metrics(dr_full[:, 0:3], dr_full[:, 3:6], dr_rpy, gt)
    )
    gps_metrics: dict[str, float | None] = {
        "pos_rmse_m": float(np.sqrt(np.mean(gps_err**2))),
        "pos_max_err_m": float(np.max(gps_err)),
        "vel_rmse_mps": None,
        "roll_rmse_deg": None,
        "pitch_rmse_deg": None,
        "yaw_rmse_deg": None,
    }
    fg_metrics: dict[str, float | None] = dict(
        _compute_3d_metrics(est[:, 1:4], est[:, 4:7], est[:, 7:10], gt)
    )

    rows = [
        ("IMU Dead Reckoning (3D)", imu_metrics),
        ("Raw GPS (3D)", gps_metrics),
        ("Factor Graph (v1 3D)", fg_metrics),
    ]
    table_str = _format_table(rows)
    results = {name: m for name, m in rows}

    if table_path is not None:
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(table_str + "\n", encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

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
