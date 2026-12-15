"""Baseline 2D INS/GPS data generator.

Supports three ground-truth trajectory modes:
1. preset: built-in smooth trajectories ('figure8', 'circle').
2. random_fourier: random smooth nonlinear trajectory from Fourier harmonics.
3. custom_equation: user-provided x(t), y(t) expressions differentiated with SymPy.

Sensor model (see docs/data-model.md):
- IMU at ``imu_hz``: body-frame acceleration and yaw rate, each with white Gaussian noise.
- GPS at ``gps_hz``: world-frame position with white Gaussian noise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

if __package__ in (None, ""):  # run as `python src/data_generator/baseline_generator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.dataset_io import write_json, write_table
from src.common.rotations import wrap_angle
from src.common.trajectory import expression_axis, fourier_axis, fourier_base_frequency


class Trajectory2D(NamedTuple):
    """World-frame position, velocity and acceleration per axis, plus a text description."""

    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    ax: np.ndarray
    ay: np.ndarray
    description: str


def _preset_trajectory(t: np.ndarray, preset_name: str = "figure8") -> Trajectory2D:
    """Analytical position, velocity and acceleration of a preset path."""
    if preset_name == "circle":
        r, w = 25.0, 0.2
        x = r * np.cos(w * t)
        y = r * np.sin(w * t)
        vx = -r * w * np.sin(w * t)
        vy = r * w * np.cos(w * t)
        ax = -r * (w**2) * np.cos(w * t)
        ay = -r * (w**2) * np.sin(w * t)
        desc = f"circle: x={r}*cos({w}*t), y={r}*sin({w}*t)"
    else:
        # Default: figure-8 (Lissajous curve with frequency ratio 1:2)
        ax_amp, ay_amp, w = 30.0, 15.0, 0.2
        x = ax_amp * np.sin(w * t)
        y = ay_amp * np.sin(2.0 * w * t)
        vx = ax_amp * w * np.cos(w * t)
        vy = ay_amp * 2.0 * w * np.cos(2.0 * w * t)
        ax = -ax_amp * (w**2) * np.sin(w * t)
        ay = -ay_amp * (2.0 * w) ** 2 * np.sin(2.0 * w * t)
        desc = f"figure8: x={ax_amp}*sin({w}*t), y={ay_amp}*sin({2*w}*t)"
    return Trajectory2D(x, y, vx, vy, ax, ay, desc)


def _random_fourier_trajectory(t: np.ndarray, seed: int, n_harmonics: int = 3) -> Trajectory2D:
    """Random smooth nonlinear trajectory from a truncated Fourier series (x axis drawn first)."""
    rng = np.random.default_rng(seed)
    base_w = fourier_base_frequency(t)
    x, vx, ax, x_str = fourier_axis(t, rng, base_w, n_harmonics, amp_range=(5.0, 18.0))
    y, vy, ay, y_str = fourier_axis(t, rng, base_w, n_harmonics, amp_range=(5.0, 18.0))
    return Trajectory2D(x, y, vx, vy, ax, ay, f"x(t)={x_str}; y(t)={y_str}")


def _custom_equation_trajectory(t: np.ndarray, x_expr: str, y_expr: str) -> Trajectory2D:
    """Trajectory from user-supplied x(t), y(t) expressions and their derivatives."""
    x, vx, ax = expression_axis(x_expr, t)
    y, vy, ay = expression_axis(y_expr, t)
    return Trajectory2D(x, y, vx, vy, ax, ay, f"x(t)={x_expr}; y(t)={y_expr}")


def _build_trajectory(
    mode: str, t: np.ndarray, preset_name: str, seed: int, x_expr: str, y_expr: str
) -> Trajectory2D:
    if mode == "preset":
        return _preset_trajectory(t, preset_name)
    if mode == "random_fourier":
        return _random_fourier_trajectory(t, seed)
    if mode == "custom_equation":
        return _custom_equation_trajectory(t, x_expr, y_expr)
    raise ValueError(f"Unsupported mode: {mode}")


def generate_baseline_dataset(
    mode: str = "preset",
    preset_name: str = "figure8",
    x_expr: str = "25*sin(0.2*t)",
    y_expr: str = "15*sin(0.4*t)",
    duration: float = 30.0,
    imu_hz: float = 50.0,
    gps_hz: float = 2.0,
    accel_noise_std: float = 0.15,
    gyro_noise_std: float = 0.02,
    gps_noise_std: float = 1.2,
    seed: int = 42,
    output_dir: Path | None = None,
) -> Path:
    """Generate a baseline INS/GPS dataset and save it as separate CSV files.

    Writes ``imu.csv``, ``gps.csv``, ``ground_truth.csv`` and ``metadata.json`` and returns
    the output folder (default ``data/baseline/baseline_<mode>``).
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration * imu_hz)) + 1
    t_imu = np.linspace(0.0, duration, n_steps)

    x, y, vx, vy, ax, ay, eq_desc = _build_trajectory(mode, t_imu, preset_name, seed, x_expr, y_expr)
    true_pos = np.column_stack([x, y])
    true_vel = np.column_stack([vx, vy])

    # Heading follows the velocity vector; omega = d(theta)/dt = (vx*ay - vy*ax) / |v|^2.
    speed_sq = vx**2 + vy**2 + 1e-9
    true_theta = np.unwrap(np.arctan2(vy, vx))
    true_omega = (vx * ay - vy * ax) / speed_sq

    # Rotate world acceleration into the body frame: a_body = R(theta)^T * a_world.
    cos_t = np.cos(true_theta)
    sin_t = np.sin(true_theta)
    a_bx_true = cos_t * ax + sin_t * ay
    a_by_true = -sin_t * ax + cos_t * ay

    # The order of the random draws (accelerometer, gyroscope, GPS) fixes the dataset.
    imu_acc = np.column_stack([a_bx_true, a_by_true]) + rng.normal(
        0.0, accel_noise_std, size=(n_steps, 2)
    )
    imu_gyro = true_omega + rng.normal(0.0, gyro_noise_std, size=n_steps)

    # GPS observes every `gps_step`-th IMU sample.
    gps_step = max(1, int(round(imu_hz / gps_hz)))
    gps_idx = np.arange(0, n_steps, gps_step, dtype=int)
    t_gps = t_imu[gps_idx]
    gps_pos = true_pos[gps_idx] + rng.normal(0.0, gps_noise_std, size=(len(gps_idx), 2))

    if output_dir is None:
        output_dir = Path("data/baseline") / f"baseline_{mode}"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "mode": mode,
        "preset_name": preset_name if mode == "preset" else None,
        "equation": eq_desc,
        "duration_s": duration,
        "imu_hz": imu_hz,
        "gps_hz": gps_hz,
        "accel_noise_std": accel_noise_std,
        "gyro_noise_std": gyro_noise_std,
        "gps_noise_std": gps_noise_std,
        "seed": seed,
        "n_imu": int(n_steps),
        "n_gps": int(len(gps_idx)),
    }

    write_table(
        output_dir / "imu.csv",
        ["t", "ax", "ay", "gyro"],
        np.column_stack([t_imu, imu_acc, imu_gyro]),
    )
    write_table(
        output_dir / "gps.csv",
        ["t", "x", "y"],
        np.column_stack([t_gps, gps_pos]),
    )
    write_table(
        output_dir / "ground_truth.csv",
        ["t", "x", "y", "vx", "vy", "theta", "omega"],
        np.column_stack([t_imu, true_pos, true_vel, wrap_angle(true_theta), true_omega]),
    )
    write_json(output_dir / "metadata.json", metadata)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline 2D INS/GPS data generator")
    parser.add_argument(
        "--mode",
        choices=["preset", "random_fourier", "custom_equation"],
        default="preset",
        help="Trajectory generation mode",
    )
    parser.add_argument("--preset", choices=["figure8", "circle"], default="figure8")
    parser.add_argument("--x-expr", default="25*sin(0.2*t)", help="x(t) for custom_equation")
    parser.add_argument("--y-expr", default="15*sin(0.4*t)", help="y(t) for custom_equation")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--imu-hz", type=float, default=50.0)
    parser.add_argument("--gps-hz", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    out = generate_baseline_dataset(
        mode=args.mode,
        preset_name=args.preset,
        x_expr=args.x_expr,
        y_expr=args.y_expr,
        duration=args.duration,
        imu_hz=args.imu_hz,
        gps_hz=args.gps_hz,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Saved baseline CSV dataset to: {out}")


if __name__ == "__main__":
    main()
