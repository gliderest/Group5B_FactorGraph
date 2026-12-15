"""Basic 2D Factor-Graph INS/GPS fusion baseline (Sparse NLLS via SciPy).

One state per IMU sample, x_k = [px, py, vx, vy, theta], and three kinds of factors:

- prior factor on the first state,
- IMU factor between consecutive states (planar strapdown motion model),
- GPS factor on the position of the state closest in time to each GPS fix.

Every factor contributes a whitened residual (error divided by its standard deviation).
The trajectory estimate minimises the sum of squared residuals over all states at once.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

if __package__ in (None, ""):  # run as `python src/algorithm/baseline_factor_graph.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.dataset_io import nearest_index, read_metadata, read_table, write_table
from src.common.ins2d import STATE_DIM, THETA, imu_dead_reckoning, predict_next_state
from src.common.rotations import wrap_angle

GPS_DIM = 2  # a GPS fix observes [px, py]

# Standard deviation of the prior on the first state [m, m, m/s, m/s, rad].
PRIOR_STD = np.array([0.5, 0.5, 0.2, 0.2, 0.05])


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
        """Stack the whitened residuals of all factors (priors, then IMU, then GPS)."""
        X = flat_states.reshape(self.n_states, STATE_DIM)
        res_parts: list[np.ndarray] = []

        for f in self.priors:
            err = X[f.idx] - f.target
            err[THETA] = wrap_angle(err[THETA])
            res_parts.append(err * f.inv_std)

        for f in self.imus:
            err = X[f.k + 1] - predict_next_state(X[f.k], f.acc_b, f.omega, f.dt)
            err[THETA] = wrap_angle(err[THETA])
            res_parts.append(err * f.inv_std)

        for f in self.gps:
            err = X[f.idx, :GPS_DIM] - f.gps_xy
            res_parts.append(err * f.inv_std)

        return np.concatenate(res_parts)

    def _sparsity_pattern(self) -> lil_matrix:
        """Mark which state entries each residual row depends on (rows ordered as in `_residual`).

        SciPy uses this pattern to estimate the Jacobian with few function evaluations.
        """
        n_res = (len(self.priors) + len(self.imus)) * STATE_DIM + len(self.gps) * GPS_DIM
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
            S[row : row + GPS_DIM, c0 : c0 + GPS_DIM] = 1
            row += GPS_DIM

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
        est[:, THETA] = wrap_angle(est[:, THETA])
        return est


@dataclass
class BaselineDataset:
    """Contents of a baseline dataset folder, split into named columns."""

    meta: dict
    t_imu: np.ndarray  # (N,) IMU timestamps [s]
    imu_acc: np.ndarray  # (N, 2) body-frame acceleration [m/s^2]
    imu_gyro: np.ndarray  # (N,) yaw rate [rad/s]
    gps_idx: np.ndarray  # (M,) index of the IMU sample closest to each GPS fix
    gps_pos: np.ndarray  # (M, 2) GPS positions [m]
    true_pos: np.ndarray  # (N, 2)
    true_vel: np.ndarray  # (N, 2)
    true_theta: np.ndarray  # (N,)


def load_baseline_dataset(dataset_dir: Path) -> BaselineDataset:
    """Load separated imu.csv, gps.csv, ground_truth.csv, and metadata.json."""
    meta = read_metadata(dataset_dir)
    imu = read_table(dataset_dir / "imu.csv")
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")
    t_imu = imu[:, 0]
    return BaselineDataset(
        meta=meta,
        t_imu=t_imu,
        imu_acc=imu[:, 1:3],
        imu_gyro=imu[:, 3],
        gps_idx=nearest_index(t_imu, gps[:, 0]),
        gps_pos=gps[:, 1:3],
        true_pos=gt[:, 1:3],
        true_vel=gt[:, 3:5],
        true_theta=gt[:, 5],
    )


def _imu_factor_std(acc_std: float, gyro_std: float, dt: float) -> np.ndarray:
    """Noise of one integration step, with floors that keep the problem well conditioned."""
    return np.array(
        [
            max(0.5 * acc_std * dt, 1e-2),
            max(0.5 * acc_std * dt, 1e-2),
            max(acc_std * dt, 1e-2),
            max(acc_std * dt, 1e-2),
            max(gyro_std * dt, 1e-3),
        ]
    )


def _build_graph(data: BaselineDataset, init_state: np.ndarray) -> BasicFactorGraph:
    """Create the prior, one IMU factor per step, and one GPS factor per fix."""
    n_states = len(data.t_imu)
    acc_std = float(data.meta["accel_noise_std"])
    gyro_std = float(data.meta["gyro_noise_std"])
    gps_std = float(data.meta["gps_noise_std"])

    graph = BasicFactorGraph(n_states)
    graph.add_prior(0, init_state, std=PRIOR_STD)

    for k in range(n_states - 1):
        dt = float(data.t_imu[k + 1] - data.t_imu[k])
        graph.add_imu_factor(
            k, data.imu_acc[k], float(data.imu_gyro[k]), dt, _imu_factor_std(acc_std, gyro_std, dt)
        )

    for idx, xy in zip(data.gps_idx, data.gps_pos):
        graph.add_gps_factor(int(idx), xy, std=np.array([gps_std, gps_std]))

    return graph


def _position_rmse(estimated_xy: np.ndarray, true_xy: np.ndarray) -> float:
    """Root-mean-square of the Euclidean position error [m]."""
    return float(np.sqrt(np.mean(np.sum((estimated_xy - true_xy) ** 2, axis=1))))


def _plot_result(
    plot_path: Path,
    data: BaselineDataset,
    init_traj: np.ndarray,
    est_states: np.ndarray,
    fg_pos_rmse: float,
) -> None:
    """Plot ground truth, IMU dead reckoning, GPS fixes and the factor-graph estimate."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot(data.true_pos[:, 0], data.true_pos[:, 1], "k-", linewidth=2, label="True")
    plt.plot(init_traj[:, 0], init_traj[:, 1], "r--", alpha=0.6, label="IMU Dead Reckoning")
    plt.scatter(data.gps_pos[:, 0], data.gps_pos[:, 1], s=18, c="tab:blue", alpha=0.7, label="GPS")
    plt.plot(est_states[:, 0], est_states[:, 1], "g-", linewidth=2, label="Factor Graph (Baseline)")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(
        f"Baseline Factor-Graph INS/GPS ({data.meta['mode']}) | FG RMSE = {fg_pos_rmse:.3f} m"
    )
    plt.legend()
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()


def run_baseline_fusion(
    dataset_dir: Path,
    plot_path: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, float]:
    """Load CSV dataset, build basic factor graph, solve, and compute RMSE."""
    data = load_baseline_dataset(dataset_dir)

    # Start from the true initial state; dead reckoning provides the initial guess.
    init_state = np.array(
        [
            data.true_pos[0, 0],
            data.true_pos[0, 1],
            data.true_vel[0, 0],
            data.true_vel[0, 1],
            data.true_theta[0],
        ],
        dtype=float,
    )
    init_traj = imu_dead_reckoning(data.t_imu, data.imu_acc, data.imu_gyro, init_state)

    est_states = _build_graph(data, init_state).solve(init_traj)

    if output_csv is not None:
        write_table(
            output_csv,
            ["t", "x", "y", "vx", "vy", "theta"],
            np.column_stack([data.t_imu, est_states]),
        )

    fg_pos_rmse = _position_rmse(est_states[:, :2], data.true_pos)
    imu_pos_rmse = _position_rmse(init_traj[:, :2], data.true_pos)
    gps_pos_rmse = _position_rmse(data.gps_pos, data.true_pos[data.gps_idx])

    if plot_path is not None:
        _plot_result(plot_path, data, init_traj, est_states, fg_pos_rmse)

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
