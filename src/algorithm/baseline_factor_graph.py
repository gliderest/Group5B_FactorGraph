"""Basic 2D Factor-Graph INS/GPS fusion baseline (Sparse NLLS via SciPy)."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


STATE_DIM = 5  # [px, py, vx, vy, theta]


def _wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class PriorFactor:
    idx: int
    target: np.ndarray
    inv_std: np.ndarray


@dataclass
class ImuFactor:
    k: int
    acc_b: np.ndarray
    omega: float
    dt: float
    inv_std: np.ndarray  # length 5: [px, py, vx, vy, theta]


@dataclass
class GpsFactor:
    idx: int
    gps_xy: np.ndarray
    inv_std: np.ndarray  # length 2


class BasicFactorGraph:
    """Minimal factor graph solved with standard sparse nonlinear least squares."""

    def __init__(self, n_states: int) -> None:
        self.n_states = n_states
        self.priors: list[PriorFactor] = []
        self.imus: list[ImuFactor] = []
        self.gps: list[GpsFactor] = []

    def add_prior(self, idx: int, target: np.ndarray, std: np.ndarray) -> None:
        self.priors.append(PriorFactor(idx=idx, target=target, inv_std=1.0 / std))

    def add_imu_factor(
        self, k: int, acc_b: np.ndarray, omega: float, dt: float, std: np.ndarray
    ) -> None:
        self.imus.append(
            ImuFactor(k=k, acc_b=acc_b, omega=omega, dt=dt, inv_std=1.0 / std)
        )

    def add_gps_factor(self, idx: int, gps_xy: np.ndarray, std: np.ndarray) -> None:
        self.gps.append(GpsFactor(idx=idx, gps_xy=gps_xy, inv_std=1.0 / std))

    def _residual(self, flat_states: np.ndarray) -> np.ndarray:
        X = flat_states.reshape(self.n_states, STATE_DIM)
        res_parts: list[np.ndarray] = []

        for f in self.priors:
            diff = X[f.idx] - f.target
            diff[4] = _wrap_angle(diff[4])
            res_parts.append(diff * f.inv_std)

        for f in self.imus:
            xk = X[f.k]
            xk1 = X[f.k + 1]
            c, s = np.cos(xk[4]), np.sin(xk[4])
            ax_w = c * f.acc_b[0] - s * f.acc_b[1]
            ay_w = s * f.acc_b[0] + c * f.acc_b[1]

            pred_px = xk[0] + xk[2] * f.dt + 0.5 * ax_w * (f.dt**2)
            pred_py = xk[1] + xk[3] * f.dt + 0.5 * ay_w * (f.dt**2)
            pred_vx = xk[2] + ax_w * f.dt
            pred_vy = xk[3] + ay_w * f.dt
            pred_th = xk[4] + f.omega * f.dt

            err = np.array(
                [
                    xk1[0] - pred_px,
                    xk1[1] - pred_py,
                    xk1[2] - pred_vx,
                    xk1[3] - pred_vy,
                    _wrap_angle(xk1[4] - pred_th),
                ]
            )
            res_parts.append(err * f.inv_std)

        for f in self.gps:
            err = X[f.idx, :2] - f.gps_xy
            res_parts.append(err * f.inv_std)

        return np.concatenate(res_parts)

    def _sparsity_pattern(self) -> lil_matrix:
        n_res = len(self.priors) * STATE_DIM + len(self.imus) * STATE_DIM + len(self.gps) * 2
        n_vars = self.n_states * STATE_DIM
        S = lil_matrix((n_res, n_vars), dtype=int)
        row = 0

        for f in self.priors:
            c0 = f.idx * STATE_DIM
            S[row : row + STATE_DIM, c0 : c0 + STATE_DIM] = 1
            row += STATE_DIM

        for f in self.imus:
            c0 = f.k * STATE_DIM
            c1 = (f.k + 1) * STATE_DIM
            S[row : row + STATE_DIM, c0 : c0 + STATE_DIM] = 1
            S[row : row + STATE_DIM, c1 : c1 + STATE_DIM] = 1
            row += STATE_DIM

        for f in self.gps:
            c0 = f.idx * STATE_DIM
            S[row : row + 2, c0 : c0 + 2] = 1
            row += 2

        return S

    def solve(self, init_states: np.ndarray, max_nfev: int = 200) -> np.ndarray:
        """Solve basic nonlinear least squares (no robust kernel or extra tuning)."""
        result = least_squares(
            self._residual,
            init_states.ravel(),
            jac_sparsity=self._sparsity_pattern(),
            method="trf",
            loss="linear",
            max_nfev=max_nfev,
        )
        est = result.x.reshape(self.n_states, STATE_DIM)
        est[:, 4] = _wrap_angle(est[:, 4])
        return est


def imu_dead_reckoning(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    init_state: np.ndarray,
) -> np.ndarray:
    """Simple open-loop IMU integration used as initial guess for the factor graph."""
    n = len(t_imu)
    states = np.zeros((n, STATE_DIM), dtype=float)
    states[0] = init_state
    for k in range(n - 1):
        dt = float(t_imu[k + 1] - t_imu[k])
        px, py, vx, vy, th = states[k]
        c, s = np.cos(th), np.sin(th)
        ax_w = c * imu_acc[k, 0] - s * imu_acc[k, 1]
        ay_w = s * imu_acc[k, 0] + c * imu_acc[k, 1]
        states[k + 1] = [
            px + vx * dt + 0.5 * ax_w * (dt**2),
            py + vy * dt + 0.5 * ay_w * (dt**2),
            vx + ax_w * dt,
            vy + ay_w * dt,
            _wrap_angle(th + imu_gyro[k] * dt),
        ]
    return states


def _load_csv_dataset(dataset_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load separated imu.csv, gps.csv, ground_truth.csv, and metadata.json."""
    meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    imu_data = np.loadtxt(dataset_dir / "imu.csv", delimiter=",", skiprows=1)
    gps_data = np.loadtxt(dataset_dir / "gps.csv", delimiter=",", skiprows=1)
    gt_data = np.loadtxt(dataset_dir / "ground_truth.csv", delimiter=",", skiprows=1)

    t_imu = imu_data[:, 0]
    imu_acc = imu_data[:, 1:3]
    imu_gyro = imu_data[:, 3]

    t_gps = gps_data[:, 0]
    gps_pos = gps_data[:, 1:3]
    # Match each GPS timestamp to the nearest IMU state index
    gps_idx = np.argmin(np.abs(t_imu[:, None] - t_gps[None, :]), axis=0)

    true_pos = gt_data[:, 1:3]
    true_vel = gt_data[:, 3:5]
    true_theta = gt_data[:, 5]
    return meta, t_imu, imu_acc, imu_gyro, gps_idx, gps_pos, true_pos, true_vel, true_theta


def run_baseline_fusion(
    dataset_dir: Path,
    plot_path: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, float]:
    """Load CSV dataset, build basic factor graph, solve, and compute RMSE."""
    (
        meta,
        t_imu,
        imu_acc,
        imu_gyro,
        gps_idx,
        gps_pos,
        true_pos,
        true_vel,
        true_theta,
    ) = _load_csv_dataset(dataset_dir)

    n_states = len(t_imu)
    init_state = np.array(
        [true_pos[0, 0], true_pos[0, 1], true_vel[0, 0], true_vel[0, 1], true_theta[0]],
        dtype=float,
    )
    init_traj = imu_dead_reckoning(t_imu, imu_acc, imu_gyro, init_state)

    graph = BasicFactorGraph(n_states)
    graph.add_prior(0, init_state, std=np.array([0.5, 0.5, 0.2, 0.2, 0.05]))

    acc_std = float(meta["accel_noise_std"])
    gyro_std = float(meta["gyro_noise_std"])
    gps_std = float(meta["gps_noise_std"])

    for k in range(n_states - 1):
        dt = float(t_imu[k + 1] - t_imu[k])
        imu_std = np.array(
            [
                max(0.5 * acc_std * dt, 1e-2),
                max(0.5 * acc_std * dt, 1e-2),
                max(acc_std * dt, 1e-2),
                max(acc_std * dt, 1e-2),
                max(gyro_std * dt, 1e-3),
            ]
        )
        graph.add_imu_factor(k, imu_acc[k], float(imu_gyro[k]), dt, imu_std)

    for idx, xy in zip(gps_idx, gps_pos):
        graph.add_gps_factor(int(idx), xy, std=np.array([gps_std, gps_std]))

    est_states = graph.solve(init_traj)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "x", "y", "vx", "vy", "theta"])
            writer.writerows(np.column_stack([t_imu, est_states]).tolist())

    fg_pos_rmse = float(np.sqrt(np.mean(np.sum((est_states[:, :2] - true_pos) ** 2, axis=1))))
    imu_pos_rmse = float(np.sqrt(np.mean(np.sum((init_traj[:, :2] - true_pos) ** 2, axis=1))))
    gps_pos_rmse = float(
        np.sqrt(np.mean(np.sum((gps_pos - true_pos[gps_idx]) ** 2, axis=1)))
    )

    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(8, 6))
        plt.plot(true_pos[:, 0], true_pos[:, 1], "k-", linewidth=2, label="True")
        plt.plot(init_traj[:, 0], init_traj[:, 1], "r--", alpha=0.6, label="IMU Dead Reckoning")
        plt.scatter(gps_pos[:, 0], gps_pos[:, 1], s=18, c="tab:blue", alpha=0.7, label="GPS")
        plt.plot(est_states[:, 0], est_states[:, 1], "g-", linewidth=2, label="Factor Graph (Baseline)")
        plt.xlabel("x [m]")
        plt.ylabel("y [m]")
        plt.title(f"Baseline Factor-Graph INS/GPS ({meta['mode']}) | FG RMSE = {fg_pos_rmse:.3f} m")
        plt.legend()
        plt.axis("equal")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()

    return {
        "imu_dr_rmse_m": imu_pos_rmse,
        "gps_rmse_m": gps_pos_rmse,
        "factor_graph_rmse_m": fg_pos_rmse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic Factor-Graph INS/GPS baseline")
    parser.add_argument("dataset", type=Path, help="Path to baseline CSV dataset folder")
    parser.add_argument("--plot", type=Path, default=None, help="Optional output plot path")
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional output estimated trajectory CSV"
    )
    args = parser.parse_args()

    metrics = run_baseline_fusion(
        args.dataset, plot_path=args.plot, output_csv=args.output
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
