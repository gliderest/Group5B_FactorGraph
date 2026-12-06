"""Baseline 2D INS/GPS data generator.

Supports three ground-truth trajectory modes:
1. preset: built-in smooth trajectories ('figure8', 'circle').
2. random_fourier: random smooth nonlinear trajectory from Fourier harmonics.
3. custom_equation: user-provided x(t), y(t) expressions differentiated with SymPy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _preset_trajectory(
    t: np.ndarray, preset_name: str = "figure8"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate analytical position, velocity, and acceleration for preset paths."""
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
        # Default: figure-8 (Lissajous)
        ax_amp, ay_amp, w = 30.0, 15.0, 0.2
        x = ax_amp * np.sin(w * t)
        y = ay_amp * np.sin(2.0 * w * t)
        vx = ax_amp * w * np.cos(w * t)
        vy = ay_amp * 2.0 * w * np.cos(2.0 * w * t)
        ax = -ax_amp * (w**2) * np.sin(w * t)
        ay = -ay_amp * (2.0 * w) ** 2 * np.sin(2.0 * w * t)
        desc = f"figure8: x={ax_amp}*sin({w}*t), y={ay_amp}*sin({2*w}*t)"
    return x, y, vx, vy, ax, ay, desc


def _random_fourier_trajectory(
    t: np.ndarray, seed: int, n_harmonics: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate a random smooth nonlinear trajectory using a truncated Fourier series."""
    rng = np.random.default_rng(seed)
    base_w = 2.0 * np.pi / max(float(t[-1] - t[0]), 1.0)

    def _build_axis() -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        pos = np.zeros_like(t)
        vel = np.zeros_like(t)
        acc = np.zeros_like(t)
        terms = []
        for k in range(1, n_harmonics + 1):
            amp = rng.uniform(5.0, 18.0) / k
            phase = rng.uniform(0.0, 2.0 * np.pi)
            w = k * base_w * rng.uniform(0.8, 1.3)
            pos += amp * np.sin(w * t + phase)
            vel += amp * w * np.cos(w * t + phase)
            acc += -amp * (w**2) * np.sin(w * t + phase)
            terms.append(f"{amp:.2f}*sin({w:.3f}*t+{phase:.2f})")
        return pos, vel, acc, " + ".join(terms)

    x, vx, ax, x_str = _build_axis()
    y, vy, ay, y_str = _build_axis()
    return x, y, vx, vy, ax, ay, f"x(t)={x_str}; y(t)={y_str}"


def _custom_equation_trajectory(
    t: np.ndarray, x_expr: str, y_expr: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Evaluate user-supplied x(t), y(t) expressions and their exact derivatives."""
    sym_t = sp.Symbol("t", real=True)
    x_sym = sp.sympify(x_expr)
    y_sym = sp.sympify(y_expr)

    def _eval_with_derivs(expr: sp.Expr) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d1 = sp.diff(expr, sym_t)
        d2 = sp.diff(d1, sym_t)
        f0 = sp.lambdify(sym_t, expr, modules="numpy")
        f1 = sp.lambdify(sym_t, d1, modules="numpy")
        f2 = sp.lambdify(sym_t, d2, modules="numpy")
        p = np.broadcast_to(np.asarray(f0(t), dtype=float), t.shape).copy()
        v = np.broadcast_to(np.asarray(f1(t), dtype=float), t.shape).copy()
        a = np.broadcast_to(np.asarray(f2(t), dtype=float), t.shape).copy()
        return p, v, a

    x, vx, ax = _eval_with_derivs(x_sym)
    y, vy, ay = _eval_with_derivs(y_sym)
    return x, y, vx, vy, ax, ay, f"x(t)={x_expr}; y(t)={y_expr}"


def _write_csv(path: Path, header: list[str], rows: np.ndarray) -> None:
    """Write a 2D numeric array to CSV with a header row."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows.tolist())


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
    """Generate baseline INS/GPS dataset and save as separated CSV files."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration * imu_hz)) + 1
    t_imu = np.linspace(0.0, duration, n_steps)

    if mode == "preset":
        x, y, vx, vy, ax, ay, eq_desc = _preset_trajectory(t_imu, preset_name)
    elif mode == "random_fourier":
        x, y, vx, vy, ax, ay, eq_desc = _random_fourier_trajectory(t_imu, seed)
    elif mode == "custom_equation":
        x, y, vx, vy, ax, ay, eq_desc = _custom_equation_trajectory(t_imu, x_expr, y_expr)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Heading along velocity vector and exact angular velocity omega = d(theta)/dt
    speed_sq = vx**2 + vy**2 + 1e-9
    true_theta = np.unwrap(np.arctan2(vy, vx))
    true_omega = (vx * ay - vy * ax) / speed_sq

    # Rotate world acceleration into body frame: a_body = R(theta)^T * a_world
    cos_t = np.cos(true_theta)
    sin_t = np.sin(true_theta)
    a_bx_true = cos_t * ax + sin_t * ay
    a_by_true = -sin_t * ax + cos_t * ay

    # Add basic white Gaussian noise to IMU
    imu_acc = np.column_stack([a_bx_true, a_by_true]) + rng.normal(
        0.0, accel_noise_std, size=(n_steps, 2)
    )
    imu_gyro = true_omega + rng.normal(0.0, gyro_noise_std, size=n_steps)

    # Downsample for GPS observations
    gps_step = max(1, int(round(imu_hz / gps_hz)))
    gps_idx = np.arange(0, n_steps, gps_step, dtype=int)
    t_gps = t_imu[gps_idx]
    true_pos = np.column_stack([x, y])
    true_vel = np.column_stack([vx, vy])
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

    _write_csv(
        output_dir / "imu.csv",
        ["t", "ax", "ay", "gyro"],
        np.column_stack([t_imu, imu_acc, imu_gyro]),
    )
    _write_csv(
        output_dir / "gps.csv",
        ["t", "x", "y"],
        np.column_stack([t_gps, gps_pos]),
    )
    _write_csv(
        output_dir / "ground_truth.csv",
        ["t", "x", "y", "vx", "vy", "theta", "omega"],
        np.column_stack([t_imu, true_pos, true_vel, _wrap_angle(true_theta), true_omega]),
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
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
