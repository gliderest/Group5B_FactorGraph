"""Baseline validator and table evaluator for 2D INS/GPS Factor-Graph outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def validate_dataset(dataset_dir: Path) -> None:
    """Check required baseline CSV files exist and contain finite values."""
    required_files = ["imu.csv", "gps.csv", "ground_truth.csv", "metadata.json"]
    for name in required_files:
        path = dataset_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {path}")

    for csv_name, expected_cols in [
        ("imu.csv", 4),
        ("gps.csv", 3),
        ("ground_truth.csv", 7),
    ]:
        arr = np.loadtxt(dataset_dir / csv_name, delimiter=",", skiprows=1)
        if arr.ndim != 2 or arr.shape[1] != expected_cols or arr.shape[0] < 2:
            raise ValueError(f"Invalid shape {arr.shape} in {csv_name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {csv_name}")


def _imu_dead_reckoning(imu: np.ndarray, gt0: np.ndarray) -> np.ndarray:
    """Integrate IMU measurements from initial ground-truth state [x, y, vx, vy, theta]."""
    n = imu.shape[0]
    states = np.zeros((n, 5), dtype=float)
    states[0] = gt0
    for k in range(n - 1):
        dt = float(imu[k + 1, 0] - imu[k, 0])
        px, py, vx, vy, th = states[k]
        c, s = np.cos(th), np.sin(th)
        ax_w = c * imu[k, 1] - s * imu[k, 2]
        ay_w = s * imu[k, 1] + c * imu[k, 2]
        states[k + 1] = [
            px + vx * dt + 0.5 * ax_w * (dt**2),
            py + vy * dt + 0.5 * ay_w * (dt**2),
            vx + ax_w * dt,
            vy + ay_w * dt,
            float(_wrap_angle(np.array([th + imu[k, 3] * dt]))[0]),
        ]
    return states


def _compute_metrics(est_states: np.ndarray, gt_states: np.ndarray) -> dict[str, float]:
    """Compute RMSE and max error against ground-truth [x, y, vx, vy, theta]."""
    pos_err = np.linalg.norm(est_states[:, 0:2] - gt_states[:, 0:2], axis=1)
    vel_err = np.linalg.norm(est_states[:, 2:4] - gt_states[:, 2:4], axis=1)
    heading_err = _wrap_angle(est_states[:, 4] - gt_states[:, 4])
    return {
        "pos_rmse_m": float(np.sqrt(np.mean(pos_err**2))),
        "pos_max_err_m": float(np.max(pos_err)),
        "vel_rmse_mps": float(np.sqrt(np.mean(vel_err**2))),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(heading_err**2)))),
    }


def _format_table(rows: list[tuple[str, dict[str, float | None]]]) -> str:
    """Format evaluation results as a Markdown / ASCII table."""
    lines = [
        "| Method | Pos RMSE (m) | Pos Max Err (m) | Vel RMSE (m/s) | Heading RMSE (deg) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        pos_rmse = f"{m['pos_rmse_m']:.3f}" if m["pos_rmse_m"] is not None else "N/A"
        pos_max = f"{m['pos_max_err_m']:.3f}" if m["pos_max_err_m"] is not None else "N/A"
        vel_rmse = f"{m['vel_rmse_mps']:.3f}" if m["vel_rmse_mps"] is not None else "N/A"
        hdg_rmse = f"{m['heading_rmse_deg']:.3f}" if m["heading_rmse_deg"] is not None else "N/A"
        lines.append(f"| {name} | {pos_rmse} | {pos_max} | {vel_rmse} | {hdg_rmse} |")
    return "\n".join(lines)


def evaluate_trajectory(
    dataset_dir: Path,
    estimated_csv: Path,
    table_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[dict[str, dict[str, float | None]], str]:
    """Validate dataset and evaluate IMU DR, Raw GPS, and Factor Graph in a table."""
    validate_dataset(dataset_dir)
    if not estimated_csv.is_file():
        raise FileNotFoundError(f"Missing estimated trajectory file: {estimated_csv}")

    imu = np.loadtxt(dataset_dir / "imu.csv", delimiter=",", skiprows=1)
    gps = np.loadtxt(dataset_dir / "gps.csv", delimiter=",", skiprows=1)
    gt = np.loadtxt(dataset_dir / "ground_truth.csv", delimiter=",", skiprows=1)
    est = np.loadtxt(estimated_csv, delimiter=",", skiprows=1)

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
    imu_dr_states = _imu_dead_reckoning(imu, gt_states[0])

    gps_idx = np.argmin(np.abs(gt[:, 0][:, None] - gps[:, 0][None, :]), axis=0)
    gps_err = np.linalg.norm(gps[:, 1:3] - gt_states[gps_idx, 0:2], axis=1)

    imu_metrics: dict[str, float | None] = dict(_compute_metrics(imu_dr_states, gt_states))
    gps_metrics: dict[str, float | None] = {
        "pos_rmse_m": float(np.sqrt(np.mean(gps_err**2))),
        "pos_max_err_m": float(np.max(gps_err)),
        "vel_rmse_mps": None,
        "heading_rmse_deg": None,
    }
    fg_metrics: dict[str, float | None] = dict(_compute_metrics(est[:, 1:6], gt_states))

    rows = [
        ("IMU Dead Reckoning", imu_metrics),
        ("Raw GPS", gps_metrics),
        ("Factor Graph (Baseline)", fg_metrics),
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
