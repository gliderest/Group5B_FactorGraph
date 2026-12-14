"""v1 Full 3D (6-DoF) INS/GPS data generator.

Models:
- 3D ENU trajectory (preset, random_fourier, custom_equation)
- 6-DoF attitude (ZYX Euler: roll, pitch, yaw) & exact body angular velocity
- Specific force with gravity g = [0, 0, -9.81] m/s^2
- IMU white noise + turn-on bias + bias random walk
- GPS 3D observations with lever-arm offset, time-sync offset, outages, and outliers
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
import yaml
from scipy.spatial.transform import Rotation

GRAVITY_ENU = np.array([0.0, 0.0, -9.81], dtype=float)


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _write_csv(path: Path, header: list[str], rows: np.ndarray) -> None:
    """Write a 2D numeric array to CSV with a header row."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows.tolist())


def _preset_trajectory_3d(
    t: np.ndarray, preset_name: str = "spiral_3d"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate 3D position, velocity, and acceleration for preset trajectories."""
    if preset_name == "figure8_3d":
        ax_amp, ay_amp, az_amp, w = 30.0, 15.0, 4.0, 0.2
        x = ax_amp * np.sin(w * t)
        y = ay_amp * np.sin(2.0 * w * t)
        z = 10.0 + az_amp * np.sin(w * t)
        vx = ax_amp * w * np.cos(w * t)
        vy = ay_amp * 2.0 * w * np.cos(2.0 * w * t)
        vz = az_amp * w * np.cos(w * t)
        ax = -ax_amp * (w**2) * np.sin(w * t)
        ay = -ay_amp * (2.0 * w) ** 2 * np.sin(2.0 * w * t)
        az = -az_amp * (w**2) * np.sin(w * t)
        desc = f"figure8_3d: x={ax_amp}*sin({w}*t), y={ay_amp}*sin({2*w}*t), z=10+{az_amp}*sin({w}*t)"
    else:
        # Default: spiral_3d
        r, w, vz_const = 25.0, 0.2, 0.4
        x = r * np.cos(w * t)
        y = r * np.sin(w * t)
        z = 5.0 + vz_const * t + 1.5 * np.sin(0.15 * t)
        vx = -r * w * np.sin(w * t)
        vy = r * w * np.cos(w * t)
        vz = vz_const + 1.5 * 0.15 * np.cos(0.15 * t)
        ax = -r * (w**2) * np.cos(w * t)
        ay = -r * (w**2) * np.sin(w * t)
        az = -1.5 * (0.15**2) * np.sin(0.15 * t)
        desc = f"spiral_3d: r={r}, w={w}, vz={vz_const}"

    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return pos, vel, acc, desc


def _random_fourier_trajectory_3d(
    t: np.ndarray, seed: int, n_harmonics: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate a smooth 3D nonlinear trajectory using a truncated Fourier series."""
    rng = np.random.default_rng(seed)
    base_w = 2.0 * np.pi / max(float(t[-1] - t[0]), 1.0)

    def _build_axis(amp_range: tuple[float, float], offset: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        pos = np.full_like(t, offset)
        vel = np.zeros_like(t)
        acc = np.zeros_like(t)
        terms = []
        for k in range(1, n_harmonics + 1):
            amp = rng.uniform(*amp_range) / k
            phase = rng.uniform(0.0, 2.0 * np.pi)
            w = k * base_w * rng.uniform(0.8, 1.3)
            pos += amp * np.sin(w * t + phase)
            vel += amp * w * np.cos(w * t + phase)
            acc += -amp * (w**2) * np.sin(w * t + phase)
            terms.append(f"{amp:.2f}*sin({w:.3f}*t+{phase:.2f})")
        return pos, vel, acc, " + ".join(terms)

    x, vx, ax, x_s = _build_axis((6.0, 18.0), 0.0)
    y, vy, ay, y_s = _build_axis((6.0, 18.0), 0.0)
    z, vz, az, z_s = _build_axis((1.5, 4.5), 10.0)
    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return pos, vel, acc, f"x(t)={x_s}; y(t)={y_s}; z(t)=10+{z_s}"


def _custom_equation_trajectory_3d(
    t: np.ndarray, x_expr: str, y_expr: str, z_expr: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Evaluate user-supplied 3D x(t), y(t), z(t) expressions with SymPy derivatives."""
    sym_t = sp.Symbol("t", real=True)

    def _eval_axis(expr_str: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        expr = sp.sympify(expr_str)
        d1 = sp.diff(expr, sym_t)
        d2 = sp.diff(d1, sym_t)
        f0 = sp.lambdify(sym_t, expr, modules="numpy")
        f1 = sp.lambdify(sym_t, d1, modules="numpy")
        f2 = sp.lambdify(sym_t, d2, modules="numpy")
        p = np.broadcast_to(np.asarray(f0(t), dtype=float), t.shape).copy()
        v = np.broadcast_to(np.asarray(f1(t), dtype=float), t.shape).copy()
        a = np.broadcast_to(np.asarray(f2(t), dtype=float), t.shape).copy()
        return p, v, a

    x, vx, ax = _eval_axis(x_expr)
    y, vy, ay = _eval_axis(y_expr)
    z, vz, az = _eval_axis(z_expr)
    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return pos, vel, acc, f"x(t)={x_expr}; y(t)={y_expr}; z(t)={z_expr}"


def _compute_attitude_and_omega(
    t: np.ndarray, vel: np.ndarray, acc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth ZYX Euler angles (roll, pitch, yaw), R_wb matrices, and body omega."""
    vx, vy, vz = vel[:, 0], vel[:, 1], vel[:, 2]
    ax, ay = acc[:, 0], acc[:, 1]

    v_horiz = np.sqrt(vx**2 + vy**2) + 1e-6
    yaw = np.unwrap(np.arctan2(vy, vx))
    pitch = -np.arctan2(vz, v_horiz)
    lat_acc = -np.sin(yaw) * ax + np.cos(yaw) * ay
    roll = 0.5 * np.arctan2(lat_acc, 9.81)

    euler_zyx = np.column_stack([yaw, pitch, roll])
    rot = Rotation.from_euler("ZYX", euler_zyx, degrees=False)
    r_wb = rot.as_matrix()  # shape (N, 3, 3)

    n = len(t)
    omega_b = np.zeros((n, 3), dtype=float)
    for k in range(n - 1):
        dt = float(t[k + 1] - t[k])
        delta_r = r_wb[k].T @ r_wb[k + 1]
        omega_b[k] = Rotation.from_matrix(delta_r).as_rotvec() / dt
    omega_b[-1] = omega_b[-2]

    euler_rpy = np.column_stack([_wrap_angle(roll), _wrap_angle(pitch), _wrap_angle(yaw)])
    return euler_rpy, r_wb, omega_b


def _simulate_bias_random_walk(
    rng: np.random.Generator,
    n_steps: int,
    dt: float,
    init_std: float,
    rw_std: float,
) -> np.ndarray:
    """Simulate 3-axis turn-on bias + random walk drift."""
    bias = np.zeros((n_steps, 3), dtype=float)
    bias[0] = rng.normal(0.0, init_std, size=3)
    step_sigma = rw_std * np.sqrt(dt)
    for k in range(n_steps - 1):
        bias[k + 1] = bias[k] + rng.normal(0.0, step_sigma, size=3)
    return bias


def generate_advanced_dataset(cfg: dict[str, Any], output_dir: Path | None = None) -> Path:
    """Generate full 3D INS/GPS dataset from configuration dict and save as CSVs."""
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    duration = float(cfg.get("duration_s", 40.0))
    imu_hz = float(cfg.get("imu_hz", 100.0))
    gps_hz = float(cfg.get("gps_hz", 2.0))
    dt = 1.0 / imu_hz
    n_steps = int(round(duration * imu_hz)) + 1
    t_imu = np.linspace(0.0, duration, n_steps)

    mode = str(cfg.get("mode", "preset"))
    if mode == "preset":
        pos, vel, acc, eq_desc = _preset_trajectory_3d(
            t_imu, str(cfg.get("preset_name", "spiral_3d"))
        )
    elif mode == "random_fourier":
        pos, vel, acc, eq_desc = _random_fourier_trajectory_3d(t_imu, seed)
    elif mode == "custom_equation":
        pos, vel, acc, eq_desc = _custom_equation_trajectory_3d(
            t_imu,
            str(cfg.get("x_expr", "25*cos(0.2*t)")),
            str(cfg.get("y_expr", "25*sin(0.2*t)")),
            str(cfg.get("z_expr", "10 + 0.3*t")),
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    euler_rpy, r_wb, omega_true = _compute_attitude_and_omega(t_imu, vel, acc)

    # Specific force in body frame: f_b = R_wb^T * (a_w - g)
    specific_force_w = acc - GRAVITY_ENU[None, :]
    f_b_true = np.einsum("nji,nj->ni", r_wb, specific_force_w)

    # IMU noise and bias random walk
    acc_noise_std = float(cfg.get("accel_noise_std", 0.08))
    gyro_noise_std = float(cfg.get("gyro_noise_std", 0.008))
    acc_bias_init = float(cfg.get("accel_bias_init_std", 0.15))
    acc_bias_rw = float(cfg.get("accel_bias_rw_std", 0.005))
    gyro_bias_init = float(cfg.get("gyro_bias_init_std", 0.01))
    gyro_bias_rw = float(cfg.get("gyro_bias_rw_std", 0.0005))

    b_a = _simulate_bias_random_walk(rng, n_steps, dt, acc_bias_init, acc_bias_rw)
    b_g = _simulate_bias_random_walk(rng, n_steps, dt, gyro_bias_init, gyro_bias_rw)

    imu_acc = f_b_true + b_a + rng.normal(0.0, acc_noise_std, size=(n_steps, 3))
    imu_gyro = omega_true + b_g + rng.normal(0.0, gyro_noise_std, size=(n_steps, 3))

    # GPS model: lever-arm, time-sync offset, outages, and outliers
    lever_arm_b = np.asarray(cfg.get("lever_arm_b", [0.25, -0.10, 0.15]), dtype=float)
    time_offset_s = float(cfg.get("gps_time_offset_s", 0.02))
    gps_noise_std = np.asarray(cfg.get("gps_noise_std", [1.0, 1.0, 1.8]), dtype=float)
    outage_intervals = cfg.get("gps_outages", [])
    outlier_prob = float(cfg.get("gps_outlier_prob", 0.0))
    outlier_std = float(cfg.get("gps_outlier_std", 15.0))

    gps_step = max(1, int(round(imu_hz / gps_hz)))
    raw_gps_idx = np.arange(0, n_steps, gps_step, dtype=int)

    # Filter out GPS samples falling inside outage windows
    keep_mask = np.ones(len(raw_gps_idx), dtype=bool)
    for start_s, end_s in outage_intervals:
        t_samples = t_imu[raw_gps_idx]
        keep_mask &= (t_samples < float(start_s)) | (t_samples > float(end_s))

    gps_idx = raw_gps_idx[keep_mask]
    t_gps_true = t_imu[gps_idx]
    t_gps_reported = t_gps_true + time_offset_s

    # Antenna position in world frame: p_ant = p + R_wb * lever_arm_b
    ant_offset_w = np.einsum("nij,j->ni", r_wb[gps_idx], lever_arm_b)
    gps_pos_clean = pos[gps_idx] + ant_offset_w
    gps_noise = rng.normal(0.0, gps_noise_std, size=(len(gps_idx), 3))

    outlier_mask = rng.random(len(gps_idx)) < outlier_prob
    outlier_noise = np.zeros_like(gps_noise)
    if np.any(outlier_mask):
        outlier_noise[outlier_mask] = rng.normal(
            0.0, outlier_std, size=(int(np.sum(outlier_mask)), 3)
        )

    gps_pos = gps_pos_clean + gps_noise + outlier_noise

    scenario_name = str(cfg.get("scenario_name", f"advanced_{mode}"))
    if output_dir is None:
        output_dir = Path("data/advanced") / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": "1.0",
        "scenario_name": scenario_name,
        "mode": mode,
        "equation": eq_desc,
        "duration_s": duration,
        "imu_hz": imu_hz,
        "gps_hz": gps_hz,
        "seed": seed,
        "gravity_enu": GRAVITY_ENU.tolist(),
        "accel_noise_std": acc_noise_std,
        "gyro_noise_std": gyro_noise_std,
        "accel_bias_init_std": acc_bias_init,
        "accel_bias_rw_std": acc_bias_rw,
        "gyro_bias_init_std": gyro_bias_init,
        "gyro_bias_rw_std": gyro_bias_rw,
        "lever_arm_b": lever_arm_b.tolist(),
        "gps_time_offset_s": time_offset_s,
        "gps_noise_std": gps_noise_std.tolist(),
        "gps_outages": outage_intervals,
        "gps_outlier_prob": outlier_prob,
        "gps_outlier_std": outlier_std,
        "n_imu": int(n_steps),
        "n_gps": int(len(gps_idx)),
        "n_gps_outliers": int(np.sum(outlier_mask)),
    }

    _write_csv(
        output_dir / "imu.csv",
        ["t", "ax", "ay", "az", "gx", "gy", "gz"],
        np.column_stack([t_imu, imu_acc, imu_gyro]),
    )
    _write_csv(
        output_dir / "gps.csv",
        ["t", "x", "y", "z"],
        np.column_stack([t_gps_reported, gps_pos]),
    )
    _write_csv(
        output_dir / "ground_truth.csv",
        [
            "t",
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            "roll",
            "pitch",
            "yaw",
            "bax",
            "bay",
            "baz",
            "bgx",
            "bgy",
            "bgz",
        ],
        np.column_stack([t_imu, pos, vel, euler_rpy, b_a, b_g]),
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="v1 Full 3D INS/GPS data generator")
    parser.add_argument("--config", type=Path, default=None, help="YAML scenario config file")
    parser.add_argument(
        "--mode",
        choices=["preset", "random_fourier", "custom_equation"],
        default=None,
    )
    parser.add_argument("--preset", choices=["spiral_3d", "figure8_3d"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.mode is not None:
        cfg["mode"] = args.mode
    if args.preset is not None:
        cfg["preset_name"] = args.preset
    if args.seed is not None:
        cfg["seed"] = args.seed

    out = generate_advanced_dataset(cfg, output_dir=args.output_dir)
    print(f"Saved v1 advanced CSV dataset to: {out}")


if __name__ == "__main__":
    main()
