"""Baseline validator and evaluator for 2D INS/GPS Factor-Graph outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def evaluate_trajectory(
    dataset_dir: Path,
    estimated_csv: Path,
    plot_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, float]:
    """Evaluate estimated trajectory CSV (t, x, y, vx, vy, theta) against ground truth."""
    validate_dataset(dataset_dir)
    if not estimated_csv.is_file():
        raise FileNotFoundError(f"Missing estimated trajectory file: {estimated_csv}")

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

    t = gt[:, 0]
    pos_err = np.linalg.norm(est[:, 1:3] - gt[:, 1:3], axis=1)
    vel_err = np.linalg.norm(est[:, 3:5] - gt[:, 3:5], axis=1)
    heading_err = _wrap_angle(est[:, 5] - gt[:, 5])

    metrics = {
        "pos_rmse_m": float(np.sqrt(np.mean(pos_err**2))),
        "pos_max_err_m": float(np.max(pos_err)),
        "vel_rmse_mps": float(np.sqrt(np.mean(vel_err**2))),
        "heading_rmse_rad": float(np.sqrt(np.mean(heading_err**2))),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(heading_err**2)))),
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        axes[0].plot(t, pos_err, "b-", linewidth=1.5)
        axes[0].set_ylabel("Position error [m]")
        axes[0].set_title(
            f"Evaluation Error | Pos RMSE = {metrics['pos_rmse_m']:.3f} m"
        )
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, np.degrees(np.abs(heading_err)), "r-", linewidth=1.5)
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Heading error [deg]")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline INS/GPS evaluator")
    parser.add_argument("dataset", type=Path, help="Path to baseline CSV dataset folder")
    parser.add_argument("estimated", type=Path, help="Path to estimated trajectory CSV")
    parser.add_argument("--plot", type=Path, default=None, help="Optional error plot path")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    metrics = evaluate_trajectory(
        args.dataset, args.estimated, plot_path=args.plot, report_path=args.report
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
