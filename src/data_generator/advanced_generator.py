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
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

if __package__ in (None, ""):  # run as `python src/data_generator/advanced_generator.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.dataset_io import write_json, write_table
from src.common.ins3d import GRAVITY_ENU
from src.common.rotations import so3_log, wrap_angle
from src.common.trajectory import expression_axis, fourier_axis, fourier_base_frequency

# (position, velocity, acceleration, description); the arrays have shape (N, 3).
Trajectory3D = tuple[np.ndarray, np.ndarray, np.ndarray, str]


# --------------------------------------------------------------------------------------
# Reference trajectories
# --------------------------------------------------------------------------------------
def preset_trajectory_3d(t: np.ndarray, preset_name: str = "spiral_3d") -> Trajectory3D:
    """Analytical 3D position, velocity and acceleration of a preset trajectory."""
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
        # Default: spiral_3d (circle in XY, slow climb with a gentle vertical wave)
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


def random_fourier_trajectory_3d(t: np.ndarray, seed: int, n_harmonics: int = 3) -> Trajectory3D:
    """Smooth 3D nonlinear trajectory from a truncated Fourier series (axes drawn in x, y, z order)."""
    rng = np.random.default_rng(seed)
    base_w = fourier_base_frequency(t)
    x, vx, ax, x_s = fourier_axis(t, rng, base_w, n_harmonics, amp_range=(6.0, 18.0), offset=0.0)
    y, vy, ay, y_s = fourier_axis(t, rng, base_w, n_harmonics, amp_range=(6.0, 18.0), offset=0.0)
    z, vz, az, z_s = fourier_axis(t, rng, base_w, n_harmonics, amp_range=(1.5, 4.5), offset=10.0)
    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return pos, vel, acc, f"x(t)={x_s}; y(t)={y_s}; z(t)=10+{z_s}"


def custom_equation_trajectory_3d(
    t: np.ndarray, x_expr: str, y_expr: str, z_expr: str
) -> Trajectory3D:
    """Trajectory from user-supplied x(t), y(t), z(t) expressions and their derivatives."""
    x, vx, ax = expression_axis(x_expr, t)
    y, vy, ay = expression_axis(y_expr, t)
    z, vz, az = expression_axis(z_expr, t)
    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return pos, vel, acc, f"x(t)={x_expr}; y(t)={y_expr}; z(t)={z_expr}"


def reference_trajectory_3d(
    mode: str,
    t: np.ndarray,
    preset_name: str,
    seed: int,
    x_expr: str,
    y_expr: str,
    z_expr: str,
) -> Trajectory3D:
    """Build the ground-truth trajectory for one of the three generation modes."""
    if mode == "preset":
        return preset_trajectory_3d(t, preset_name)
    if mode == "random_fourier":
        return random_fourier_trajectory_3d(t, seed)
    if mode == "custom_equation":
        return custom_equation_trajectory_3d(t, x_expr, y_expr, z_expr)
    raise ValueError(f"Unsupported mode: {mode}")


# --------------------------------------------------------------------------------------
# Attitude and sensor error models
# --------------------------------------------------------------------------------------
def compute_attitude_and_omega(
    t: np.ndarray, vel: np.ndarray, acc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attitude of a vehicle that flies nose-first along its velocity and banks into turns.

    Returns ``(euler_rpy, r_wb, omega_b)``:
    - ``euler_rpy`` (N, 3): wrapped roll, pitch, yaw.
    - ``r_wb`` (N, 3, 3): body -> world rotation matrices.
    - ``omega_b`` (N, 3): body angular velocity, exact for the sampled attitude because it is
      derived from consecutive rotations: omega_k = Log(R_k^T R_{k+1}) / dt.
    """
    vx, vy, vz = vel[:, 0], vel[:, 1], vel[:, 2]
    ax, ay = acc[:, 0], acc[:, 1]

    v_horiz = np.sqrt(vx**2 + vy**2) + 1e-6
    yaw = np.unwrap(np.arctan2(vy, vx))
    pitch = -np.arctan2(vz, v_horiz)
    lat_acc = -np.sin(yaw) * ax + np.cos(yaw) * ay  # acceleration to the left of the heading
    roll = 0.5 * np.arctan2(lat_acc, 9.81)

    euler_zyx = np.column_stack([yaw, pitch, roll])
    r_wb = Rotation.from_euler("ZYX", euler_zyx, degrees=False).as_matrix()  # shape (N, 3, 3)

    n = len(t)
    omega_b = np.zeros((n, 3), dtype=float)
    for k in range(n - 1):
        dt = float(t[k + 1] - t[k])
        delta_r = r_wb[k].T @ r_wb[k + 1]
        omega_b[k] = so3_log(delta_r) / dt
    omega_b[-1] = omega_b[-2]

    euler_rpy = np.column_stack([wrap_angle(roll), wrap_angle(pitch), wrap_angle(yaw)])
    return euler_rpy, r_wb, omega_b


def simulate_bias_random_walk(
    rng: np.random.Generator,
    n_steps: int,
    dt: float,
    init_std: float,
    rw_std: float,
) -> np.ndarray:
    """Simulate a 3-axis sensor bias: random turn-on value plus a random-walk drift.

        b_0 ~ N(0, init_std^2),   b_{k+1} = b_k + N(0, rw_std^2 * dt)
    """
    bias = np.zeros((n_steps, 3), dtype=float)
    bias[0] = rng.normal(0.0, init_std, size=3)
    step_sigma = rw_std * np.sqrt(dt)
    for k in range(n_steps - 1):
        bias[k + 1] = bias[k] + rng.normal(0.0, step_sigma, size=3)
    return bias


# --------------------------------------------------------------------------------------
# Scenario configuration
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """All parameters of one simulated dataset (see ``configs/scenarios/*.yaml``)."""

    scenario_name: str
    mode: str
    preset_name: str
    x_expr: str
    y_expr: str
    z_expr: str
    duration_s: float
    imu_hz: float
    gps_hz: float
    seed: int
    # IMU errors
    accel_noise_std: float
    gyro_noise_std: float
    accel_bias_init_std: float
    accel_bias_rw_std: float
    gyro_bias_init_std: float
    gyro_bias_rw_std: float
    # GPS errors
    lever_arm_b: np.ndarray  # antenna position in the body frame [m]
    gps_time_offset_s: float  # reported GPS time = true time + offset
    gps_noise_std: np.ndarray  # per-axis standard deviation [m]
    gps_outages: list  # [[start_s, end_s], ...] intervals without GPS
    gps_outlier_prob: float
    gps_outlier_std: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Scenario":
        """Read a configuration dict, filling in the default for every missing key."""
        mode = str(cfg.get("mode", "preset"))
        return cls(
            scenario_name=str(cfg.get("scenario_name", f"advanced_{mode}")),
            mode=mode,
            preset_name=str(cfg.get("preset_name", "spiral_3d")),
            x_expr=str(cfg.get("x_expr", "25*cos(0.2*t)")),
            y_expr=str(cfg.get("y_expr", "25*sin(0.2*t)")),
            z_expr=str(cfg.get("z_expr", "10 + 0.3*t")),
            duration_s=float(cfg.get("duration_s", 40.0)),
            imu_hz=float(cfg.get("imu_hz", 100.0)),
            gps_hz=float(cfg.get("gps_hz", 2.0)),
            seed=int(cfg.get("seed", 42)),
            accel_noise_std=float(cfg.get("accel_noise_std", 0.08)),
            gyro_noise_std=float(cfg.get("gyro_noise_std", 0.008)),
            accel_bias_init_std=float(cfg.get("accel_bias_init_std", 0.15)),
            accel_bias_rw_std=float(cfg.get("accel_bias_rw_std", 0.005)),
            gyro_bias_init_std=float(cfg.get("gyro_bias_init_std", 0.01)),
            gyro_bias_rw_std=float(cfg.get("gyro_bias_rw_std", 0.0005)),
            lever_arm_b=np.asarray(cfg.get("lever_arm_b", [0.25, -0.10, 0.15]), dtype=float),
            gps_time_offset_s=float(cfg.get("gps_time_offset_s", 0.02)),
            gps_noise_std=np.asarray(cfg.get("gps_noise_std", [1.0, 1.0, 1.8]), dtype=float),
            gps_outages=cfg.get("gps_outages", []),
            gps_outlier_prob=float(cfg.get("gps_outlier_prob", 0.0)),
            gps_outlier_std=float(cfg.get("gps_outlier_std", 15.0)),
        )


# --------------------------------------------------------------------------------------
# Sensor simulation
# --------------------------------------------------------------------------------------
def _simulate_imu(
    rng: np.random.Generator,
    sc: Scenario,
    acc_w: np.ndarray,
    r_wb: np.ndarray,
    omega_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate accelerometer and gyroscope samples; returns ``(imu_acc, imu_gyro, b_a, b_g)``.

        accelerometer: f_b = R_wb^T (a_w - g) + b_a + n_a     (specific force)
        gyroscope:     w_b = omega_b + b_g + n_g

    Random draws happen in this order: accel bias, gyro bias, accel noise, gyro noise.
    """
    n_steps = len(acc_w)
    dt = 1.0 / sc.imu_hz

    specific_force_w = acc_w - GRAVITY_ENU[None, :]
    f_b_true = np.einsum("nji,nj->ni", r_wb, specific_force_w)

    b_a = simulate_bias_random_walk(rng, n_steps, dt, sc.accel_bias_init_std, sc.accel_bias_rw_std)
    b_g = simulate_bias_random_walk(rng, n_steps, dt, sc.gyro_bias_init_std, sc.gyro_bias_rw_std)

    imu_acc = f_b_true + b_a + rng.normal(0.0, sc.accel_noise_std, size=(n_steps, 3))
    imu_gyro = omega_b + b_g + rng.normal(0.0, sc.gyro_noise_std, size=(n_steps, 3))
    return imu_acc, imu_gyro, b_a, b_g


def _simulate_gps(
    rng: np.random.Generator,
    sc: Scenario,
    t_imu: np.ndarray,
    pos: np.ndarray,
    r_wb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Simulate GPS fixes; returns ``(t_gps_reported, gps_pos, n_outliers)``.

    The receiver measures the antenna position p + R_wb * lever_arm with per-axis white
    noise, drops every sample inside an outage interval, time-stamps its fixes late by
    ``gps_time_offset_s`` and occasionally adds a large outlier error.
    """
    gps_step = max(1, int(round(sc.imu_hz / sc.gps_hz)))
    raw_gps_idx = np.arange(0, len(t_imu), gps_step, dtype=int)

    # Drop GPS samples falling inside outage windows.
    t_samples = t_imu[raw_gps_idx]
    keep_mask = np.ones(len(raw_gps_idx), dtype=bool)
    for start_s, end_s in sc.gps_outages:
        keep_mask &= (t_samples < float(start_s)) | (t_samples > float(end_s))
    gps_idx = raw_gps_idx[keep_mask]
    t_gps_reported = t_imu[gps_idx] + sc.gps_time_offset_s

    # Antenna position in the world frame: p_ant = p + R_wb * lever_arm_b
    ant_offset_w = np.einsum("nij,j->ni", r_wb[gps_idx], sc.lever_arm_b)
    gps_pos_clean = pos[gps_idx] + ant_offset_w
    gps_noise = rng.normal(0.0, sc.gps_noise_std, size=(len(gps_idx), 3))

    outlier_mask = rng.random(len(gps_idx)) < sc.gps_outlier_prob
    n_outliers = int(np.sum(outlier_mask))
    outlier_noise = np.zeros_like(gps_noise)
    if np.any(outlier_mask):
        outlier_noise[outlier_mask] = rng.normal(0.0, sc.gps_outlier_std, size=(n_outliers, 3))

    gps_pos = gps_pos_clean + gps_noise + outlier_noise
    return t_gps_reported, gps_pos, n_outliers


def generate_advanced_dataset(cfg: dict[str, Any], output_dir: Path | None = None) -> Path:
    """Generate a full 3D INS/GPS dataset from a configuration dict and save it as CSV files.

    Writes ``imu.csv``, ``gps.csv``, ``ground_truth.csv`` and ``metadata.json`` and returns
    the output folder (default ``data/advanced/<scenario_name>``).
    """
    sc = Scenario.from_config(cfg)
    rng = np.random.default_rng(sc.seed)

    n_steps = int(round(sc.duration_s * sc.imu_hz)) + 1
    t_imu = np.linspace(0.0, sc.duration_s, n_steps)

    pos, vel, acc, eq_desc = reference_trajectory_3d(
        sc.mode, t_imu, sc.preset_name, sc.seed, sc.x_expr, sc.y_expr, sc.z_expr
    )
    euler_rpy, r_wb, omega_true = compute_attitude_and_omega(t_imu, vel, acc)

    # The IMU must be simulated before the GPS: both consume the same random stream.
    imu_acc, imu_gyro, b_a, b_g = _simulate_imu(rng, sc, acc, r_wb, omega_true)
    t_gps_reported, gps_pos, n_outliers = _simulate_gps(rng, sc, t_imu, pos, r_wb)

    if output_dir is None:
        output_dir = Path("data/advanced") / sc.scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": "1.0",
        "scenario_name": sc.scenario_name,
        "mode": sc.mode,
        "equation": eq_desc,
        "duration_s": sc.duration_s,
        "imu_hz": sc.imu_hz,
        "gps_hz": sc.gps_hz,
        "seed": sc.seed,
        "gravity_enu": GRAVITY_ENU.tolist(),
        "accel_noise_std": sc.accel_noise_std,
        "gyro_noise_std": sc.gyro_noise_std,
        "accel_bias_init_std": sc.accel_bias_init_std,
        "accel_bias_rw_std": sc.accel_bias_rw_std,
        "gyro_bias_init_std": sc.gyro_bias_init_std,
        "gyro_bias_rw_std": sc.gyro_bias_rw_std,
        "lever_arm_b": sc.lever_arm_b.tolist(),
        "gps_time_offset_s": sc.gps_time_offset_s,
        "gps_noise_std": sc.gps_noise_std.tolist(),
        "gps_outages": sc.gps_outages,
        "gps_outlier_prob": sc.gps_outlier_prob,
        "gps_outlier_std": sc.gps_outlier_std,
        "n_imu": int(n_steps),
        "n_gps": int(len(gps_pos)),
        "n_gps_outliers": n_outliers,
    }

    write_table(
        output_dir / "imu.csv",
        ["t", "ax", "ay", "az", "gx", "gy", "gz"],
        np.column_stack([t_imu, imu_acc, imu_gyro]),
    )
    write_table(
        output_dir / "gps.csv",
        ["t", "x", "y", "z"],
        np.column_stack([t_gps_reported, gps_pos]),
    )
    write_table(
        output_dir / "ground_truth.csv",
        ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw",
         "bax", "bay", "baz", "bgx", "bgy", "bgz"],
        np.column_stack([t_imu, pos, vel, euler_rpy, b_a, b_g]),
    )
    write_json(output_dir / "metadata.json", metadata)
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

    # Command-line options override values from the YAML file.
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
