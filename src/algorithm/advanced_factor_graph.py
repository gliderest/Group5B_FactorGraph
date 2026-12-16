"""v1 3D (6-DoF) Factor-Graph INS/GPS fusion with IMU preintegration and robust GPS.

The graph has one 15-dim node per keyframe, [p(3), v(3), rotvec(3), ba(3), bg(3)]
(layout in ``src/common/ins3d.py``), connected by three kinds of factors:

- a prior on the first keyframe,
- a preintegrated IMU factor between consecutive keyframes
  (``src/algorithm/imu_preintegration.py``),
- a GPS factor on every keyframe that has a fix, modelling the antenna lever arm and
  down-weighted by a Cauchy robust weight so that outliers lose their influence.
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

if __package__ in (None, ""):  # run as `python src/algorithm/advanced_factor_graph.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.algorithm.imu_preintegration import PreintegratedImu, preintegrate_imu_segment
from src.common.dataset_io import nearest_index, read_metadata, read_table, write_table
from src.common.ins3d import (
    BIAS_ACC,
    BIAS_GYRO,
    GRAVITY_ENU,
    POS,
    ROT,
    STATE_DIM,
    VEL,
    imu_dead_reckoning_3d,
    initial_state_from_ground_truth,
    propagate_imu_step,
)
from src.common.rotations import batch_so3_exp, batch_so3_log, rotvec_to_rpy, so3_exp, so3_log

GPS_DIM = 3  # a GPS fix observes the antenna position [x, y, z]

# Standard deviation of the prior on the first keyframe, 3 axes per block:
# position [m], velocity [m/s], rotation [rad], accel bias [m/s^2], gyro bias [rad/s].
PRIOR_STD = np.repeat([0.3, 0.2, 0.05, 0.5, 0.05], 3)

IRLS_ITERATIONS = 3  # solve, re-weight GPS factors, solve again, ...
CAUCHY_SCALE = 3.0  # whitened GPS error (in sigmas) at which the weight drops to 1/2
MEDIAN_WINDOW = 5  # GPS fixes used by the median filter that seeds the initial guess
# Smallest GPS sigma the graph accepts, so a noise-free simulated GPS keeps a finite weight.
MIN_GPS_STD = 0.01


@dataclass
class GpsFactor3D:
    kf_idx: int
    gps_xyz: np.ndarray
    lever_arm_b: np.ndarray
    inv_std: np.ndarray  # length 3
    weight: float = 1.0


def gps_whitened_error_norm(
    state: np.ndarray, gps_xyz: np.ndarray, lever_arm_b: np.ndarray, inv_std: np.ndarray
) -> float:
    """Distance between predicted and measured antenna position, in standard deviations."""
    pred_ant = state[POS] + so3_exp(state[ROT]) @ lever_arm_b
    return float(np.linalg.norm((pred_ant - gps_xyz) * inv_std))


def _rotate(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Row-wise R @ v for stacks R (M, 3, 3) and v (M, 3)."""
    return np.einsum("mij,mj->mi", R, v)


def _rotate_inverse(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Row-wise R^T @ v for stacks R (M, 3, 3) and v (M, 3)."""
    return np.einsum("mji,mj->mi", R, v)


class AdvancedFactorGraph3D:
    """3D Factor Graph with IMU preintegration and robust GPS factors."""

    def __init__(self, n_keyframes: int) -> None:
        self.n_keyframes = n_keyframes
        self.prior_target: np.ndarray | None = None
        self.prior_inv_std: np.ndarray | None = None
        self.imus: list[PreintegratedImu] = []
        self.gps: list[GpsFactor3D] = []

    def set_prior(self, target: np.ndarray, std: np.ndarray) -> None:
        self.prior_target = target.copy()
        self.prior_inv_std = 1.0 / std

    def add_imu_factor(self, factor: PreintegratedImu) -> None:
        self.imus.append(factor)

    def add_gps_factor(self, factor: GpsFactor3D) -> None:
        self.gps.append(factor)

    # ---------------------------------------------------------------- residuals
    def build_cache(self) -> dict[str, np.ndarray]:
        """Stack the per-factor data into arrays so residuals can be evaluated vectorised.

        Entry m of every ``imu_*``/``delta_*``/``j_*`` array belongs to IMU factor m, and
        entry m of every ``gps_*`` array to GPS factor m.
        """
        cache: dict[str, np.ndarray] = {}
        if self.imus:
            cache["imu_i"] = np.array([f.i for f in self.imus], dtype=int)
            cache["imu_j"] = np.array([f.j for f in self.imus], dtype=int)
            cache["dt"] = np.array([f.dt_ij for f in self.imus], dtype=float)
            for name in ("delta_r", "delta_v", "delta_p",
                         "j_r_bg", "j_v_ba", "j_v_bg", "j_p_ba", "j_p_bg"):
                cache[name] = np.stack([getattr(f, name) for f in self.imus], axis=0)
            cache["imu_inv_std"] = np.stack([f.inv_std for f in self.imus], axis=0)
        if self.gps:
            cache["gps_idx"] = np.array([g.kf_idx for g in self.gps], dtype=int)
            cache["gps_xyz"] = np.stack([g.gps_xyz for g in self.gps], axis=0)
            cache["gps_lever"] = np.stack([g.lever_arm_b for g in self.gps], axis=0)
            cache["gps_inv_std"] = np.stack([g.inv_std for g in self.gps], axis=0)
            cache["gps_weight"] = np.array([g.weight for g in self.gps], dtype=float)
        return cache

    def residual(self, flat_states: np.ndarray, cache: dict[str, np.ndarray]) -> np.ndarray:
        """Stack the whitened residuals of all factors (prior, then IMU, then GPS)."""
        X = flat_states.reshape(self.n_keyframes, STATE_DIM)
        R_all = batch_so3_exp(X[:, ROT])
        res_parts: list[np.ndarray] = []
        if self.prior_target is not None and self.prior_inv_std is not None:
            res_parts.append(self._prior_residual(X[0], R_all[0]))
        if self.imus:
            res_parts.append(self._imu_residual(X, R_all, cache))
        if self.gps:
            res_parts.append(self._gps_residual(X, R_all, cache))
        return np.concatenate(res_parts)

    def _prior_residual(self, x0: np.ndarray, r0: np.ndarray) -> np.ndarray:
        """Deviation of the first keyframe from the prior; rotation error is Log(R_prior^T R_0)."""
        diff = x0 - self.prior_target
        diff[ROT] = so3_log(so3_exp(self.prior_target[ROT]).T @ r0)
        return diff * self.prior_inv_std

    def _imu_residual(
        self, X: np.ndarray, R_all: np.ndarray, cache: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Preintegrated IMU residuals between keyframes i and j of every IMU factor.

            e_p  = R_i^T (p_j - p_i - v_i dt - 1/2 g dt^2) - delta_p(b_i)
            e_v  = R_i^T (v_j - v_i - g dt)                - delta_v(b_i)
            e_R  = Log(delta_R(b_i)^T R_i^T R_j)
            e_ba = ba_j - ba_i,   e_bg = bg_j - bg_i       (bias random walk)

        where delta_*(b_i) are the preintegrated measurements corrected for the bias at i.
        """
        ii, jj = cache["imu_i"], cache["imu_j"]
        xi, xj = X[ii], X[jj]
        ri, rj = R_all[ii], R_all[jj]
        bai, bgi = xi[:, BIAS_ACC], xi[:, BIAS_GYRO]
        dt = cache["dt"][:, None]

        dr_corr = cache["delta_r"] @ batch_so3_exp(_rotate(cache["j_r_bg"], bgi))
        dv_corr = cache["delta_v"] + _rotate(cache["j_v_ba"], bai) + _rotate(cache["j_v_bg"], bgi)
        dp_corr = cache["delta_p"] + _rotate(cache["j_p_ba"], bai) + _rotate(cache["j_p_bg"], bgi)

        dp_w = xj[:, POS] - xi[:, POS] - xi[:, VEL] * dt - 0.5 * GRAVITY_ENU[None, :] * (dt**2)
        dv_w = xj[:, VEL] - xi[:, VEL] - GRAVITY_ENU[None, :] * dt

        err_p = _rotate_inverse(ri, dp_w) - dp_corr
        err_v = _rotate_inverse(ri, dv_w) - dv_corr
        err_r = batch_so3_log(np.transpose(dr_corr, (0, 2, 1)) @ np.transpose(ri, (0, 2, 1)) @ rj)
        err_ba = xj[:, BIAS_ACC] - bai
        err_bg = xj[:, BIAS_GYRO] - bgi

        err_imu = np.concatenate([err_p, err_v, err_r, err_ba, err_bg], axis=1)
        return (err_imu * cache["imu_inv_std"]).ravel()

    def _gps_residual(
        self, X: np.ndarray, R_all: np.ndarray, cache: dict[str, np.ndarray]
    ) -> np.ndarray:
        """GPS residuals: predicted antenna position p + R * lever_arm minus the measured fix."""
        gk = cache["gps_idx"]
        pred_ant = X[gk, POS] + _rotate(R_all[gk], cache["gps_lever"])
        err_gps = (pred_ant - cache["gps_xyz"]) * cache["gps_inv_std"] * cache["gps_weight"][:, None]
        return err_gps.ravel()

    def sparsity_pattern(self) -> lil_matrix:
        """Mark which state entries each residual row depends on (rows ordered as in `residual`).

        SciPy uses this pattern to estimate the Jacobian with few function evaluations.
        """
        n_prior = STATE_DIM if self.prior_target is not None else 0
        n_res = n_prior + len(self.imus) * STATE_DIM + len(self.gps) * GPS_DIM
        n_vars = self.n_keyframes * STATE_DIM
        S = lil_matrix((n_res, n_vars), dtype=int)
        row = 0

        if self.prior_target is not None:
            S[row : row + STATE_DIM, 0:STATE_DIM] = 1
            row += STATE_DIM

        for f in self.imus:
            c0 = f.i * STATE_DIM
            c1 = f.j * STATE_DIM
            S[row : row + STATE_DIM, c0 : c0 + STATE_DIM] = 1
            S[row : row + STATE_DIM, c1 : c1 + STATE_DIM] = 1
            row += STATE_DIM

        for g in self.gps:
            # Pose block of the keyframe: position, velocity and rotation columns.
            c0 = g.kf_idx * STATE_DIM
            S[row : row + GPS_DIM, c0 : c0 + ROT.stop] = 1
            row += GPS_DIM

        return S

    # ------------------------------------------------------------------- solver
    def solve(
        self,
        init_states: np.ndarray,
        max_nfev: int = 1500,
        irls_iterations: int = IRLS_ITERATIONS,
        cauchy_scale: float = CAUCHY_SCALE,
    ) -> np.ndarray:
        """Solve sparse NLLS with IRLS Cauchy weighting on GPS factors for outlier rejection.

        Iteratively re-weighted least squares: after each solve, every GPS factor gets the
        Cauchy weight w = 1 / (1 + (r / c)^2), where r is its whitened error norm and c is
        ``cauchy_scale``, and the problem is solved again starting from the previous
        solution; ``irls_iterations`` solves are run in total.
        """
        x_curr = init_states.copy()
        sparsity = self.sparsity_pattern()
        cache = self.build_cache()

        for irls_iter in range(irls_iterations):
            result = least_squares(
                lambda x: self.residual(x, cache),
                x_curr.ravel(),
                jac_sparsity=sparsity,
                method="trf",
                loss="linear",
                ftol=1e-5,
                xtol=1e-5,
                max_nfev=max_nfev,
            )
            x_curr = result.x.reshape(self.n_keyframes, STATE_DIM)

            is_last_iteration = irls_iter == irls_iterations - 1
            if not is_last_iteration:
                for idx_g, g in enumerate(self.gps):
                    r_norm = gps_whitened_error_norm(
                        x_curr[g.kf_idx], g.gps_xyz, g.lever_arm_b, g.inv_std
                    )
                    g.weight = float(1.0 / (1.0 + (r_norm / cauchy_scale) ** 2))
                    cache["gps_weight"][idx_g] = g.weight

        return x_curr


# --------------------------------------------------------------------------------------
# Pipeline helpers
# --------------------------------------------------------------------------------------
def _select_keyframes(
    n_imu: int, imu_hz: float, keyframe_hz: float, gps_imu_idx: np.ndarray
) -> np.ndarray:
    """IMU sample indices that become graph nodes.

    Regularly spaced keyframes at ``keyframe_hz``, plus the last sample, plus every sample
    that carries a GPS fix (so that each fix attaches to a node at exactly its own time).
    """
    kf_step = max(1, int(round(imu_hz / keyframe_hz)))
    kf_set = set(range(0, n_imu, kf_step))
    kf_set.add(n_imu - 1)
    kf_set.update(gps_imu_idx.tolist())
    return np.array(sorted(kf_set), dtype=int)


def _median_filter_gps(gps_pos: np.ndarray) -> np.ndarray:
    """Sliding median over neighbouring fixes, so outlier spikes do not seed the solver."""
    gps_smooth = gps_pos.copy()
    half = MEDIAN_WINDOW // 2
    if len(gps_pos) >= MEDIAN_WINDOW:
        for i in range(len(gps_pos)):
            lo, hi = max(0, i - half), min(len(gps_pos), i + half + 1)
            gps_smooth[i] = np.median(gps_pos[lo:hi], axis=0)
    return gps_smooth


def _initial_keyframe_states(
    dr_keyframes: np.ndarray, t_kf: np.ndarray, t_gps: np.ndarray, gps_pos: np.ndarray
) -> np.ndarray:
    """Initial guess for the optimiser.

    Attitude and biases come from IMU dead reckoning. Position is interpolated from the
    median-filtered GPS track and velocity is its time derivative, because dead-reckoned
    position drifts too far to be a useful starting point.
    """
    init_kf = dr_keyframes.copy()
    gps_smooth = _median_filter_gps(gps_pos)
    for axis in range(3):
        init_kf[:, axis] = np.interp(t_kf, t_gps, gps_smooth[:, axis])
    init_kf[:, VEL] = np.gradient(init_kf[:, POS], t_kf, axis=0)
    return init_kf


def _propagate_full_rate(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    kf_indices: np.ndarray,
    kf_states: np.ndarray,
) -> np.ndarray:
    """Fill in a state for every IMU sample by integrating forward from each keyframe estimate."""
    full = np.zeros((len(t_imu), STATE_DIM), dtype=float)
    for i in range(len(kf_indices) - 1):
        k0 = int(kf_indices[i])
        k1 = int(kf_indices[i + 1])
        full[k0] = kf_states[i]
        for k in range(k0, k1):
            dt = float(t_imu[k + 1] - t_imu[k])
            full[k + 1] = propagate_imu_step(full[k], imu_acc[k], imu_gyro[k], dt)
    full[-1] = kf_states[-1]
    return full


def _position_rmse(estimated_xyz: np.ndarray, true_xyz: np.ndarray) -> float:
    """Root-mean-square of the Euclidean position error [m]."""
    return float(np.sqrt(np.mean(np.sum((estimated_xyz - true_xyz) ** 2, axis=1))))


def plot_advanced_result(
    dataset_dir: Path,
    est_xyz: np.ndarray,
    plot_path: Path,
    fg_pos_rmse: float | None = None,
    dr_xyz: np.ndarray | None = None,
) -> None:
    """Plot 3D trajectory and 2D XY projection (True vs IMU DR vs GPS vs Factor Graph v1)."""
    meta = read_metadata(dataset_dir)
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")

    if dr_xyz is None:
        imu = read_table(dataset_dir / "imu.csv")
        init_state = initial_state_from_ground_truth(gt[0])
        dr_xyz = imu_dead_reckoning_3d(imu[:, 0], imu[:, 1:4], imu[:, 4:7], init_state)[:, POS]

    gt_xyz = gt[:, 1:4]
    gps_xyz = gps[:, 1:4]
    if fg_pos_rmse is None:
        fg_pos_rmse = _position_rmse(est_xyz, gt_xyz)

    # Keep view focused on True + GPS so huge IMU drift does not squash the plot
    ref_pts = np.vstack([gt_xyz, gps_xyz])
    mins = ref_pts.min(axis=0)
    maxs = ref_pts.max(axis=0)
    pad = np.maximum(0.15 * (maxs - mins), 2.0)

    def draw_series(ax, n_dims: int) -> None:
        """Draw the four trajectories using the first ``n_dims`` coordinates."""

        def coords(xyz: np.ndarray) -> list[np.ndarray]:
            return [xyz[:, d] for d in range(n_dims)]

        ax.plot(*coords(gt_xyz), "k-", linewidth=2, label="True")
        ax.plot(*coords(dr_xyz), "r--", linewidth=1.5, alpha=0.75, label="IMU")
        ax.scatter(*coords(gps_xyz), s=18, c="tab:blue", alpha=0.6, label="GPS")
        ax.plot(*coords(est_xyz), "g-", linewidth=2, label="Factor Graph (v1 3D)")
        ax.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
        ax.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13, 5.5))

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    draw_series(ax3d, n_dims=3)
    ax3d.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.set_title("3D Trajectory")
    ax3d.legend()

    ax2d = fig.add_subplot(1, 2, 2)
    draw_series(ax2d, n_dims=2)
    ax2d.set_xlabel("x [m]")
    ax2d.set_ylabel("y [m]")
    ax2d.set_title("Top-down XY Projection")
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.grid(True, alpha=0.3)
    ax2d.legend()

    fig.suptitle(
        f"v1 3D Factor-Graph INS/GPS ({meta.get('scenario_name', dataset_dir.name)}) | Pos RMSE = {fg_pos_rmse:.3f} m"
    )
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_advanced_fusion(
    dataset_dir: Path,
    output_csv: Path | None = None,
    plot_path: Path | None = None,
    keyframe_hz: float = 5.0,
    irls_iterations: int = IRLS_ITERATIONS,
    cauchy_scale: float = CAUCHY_SCALE,
) -> dict[str, float]:
    """Run v1 3D Factor-Graph INS/GPS fusion on an advanced CSV dataset.

    The noise levels of the factors are read from the dataset's metadata. ``keyframe_hz``,
    ``irls_iterations`` and ``cauchy_scale`` tune the graph and its robust GPS weighting.
    """
    meta = read_metadata(dataset_dir)
    imu = read_table(dataset_dir / "imu.csv")
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")

    t_imu = imu[:, 0]
    imu_acc = imu[:, 1:4]
    imu_gyro = imu[:, 4:7]

    # GPS fixes are time-stamped late by a known offset; undo it, then attach each fix to
    # the nearest IMU sample.
    time_offset_s = float(meta.get("gps_time_offset_s", 0.0))
    t_gps_corr = gps[:, 0] - time_offset_s
    gps_pos = gps[:, 1:4]
    gps_imu_idx = nearest_index(t_imu, t_gps_corr)

    imu_hz = float(meta.get("imu_hz", 100.0))
    kf_indices = _select_keyframes(len(t_imu), imu_hz, keyframe_hz, gps_imu_idx)
    imu_to_kf = {int(k): i for i, k in enumerate(kf_indices)}
    t_kf = t_imu[kf_indices]

    # Initial 15-dim state from ground-truth start (p, v, R) with zero initial bias guess
    init_state = initial_state_from_ground_truth(gt[0])
    dr_full = imu_dead_reckoning_3d(t_imu, imu_acc, imu_gyro, init_state)
    init_kf = _initial_keyframe_states(dr_full[kf_indices], t_kf, t_gps_corr, gps_pos)

    graph = AdvancedFactorGraph3D(len(kf_indices))
    graph.set_prior(init_state, std=PRIOR_STD)

    acc_std = float(meta.get("accel_noise_std", 0.08))
    gyro_std = float(meta.get("gyro_noise_std", 0.008))
    acc_rw = float(meta.get("accel_bias_rw_std", 0.005))
    gyro_rw = float(meta.get("gyro_bias_rw_std", 0.0005))
    for i in range(len(kf_indices) - 1):
        graph.add_imu_factor(
            preintegrate_imu_segment(
                t_imu,
                imu_acc,
                imu_gyro,
                k_start=int(kf_indices[i]),
                k_end=int(kf_indices[i + 1]),
                kf_i=i,
                kf_j=i + 1,
                acc_noise_std=acc_std,
                gyro_noise_std=gyro_std,
                acc_bias_rw=acc_rw,
                gyro_bias_rw=gyro_rw,
            )
        )

    lever_arm_b = np.asarray(meta.get("lever_arm_b", [0.0, 0.0, 0.0]), dtype=float)
    gps_std = np.maximum(np.asarray(meta.get("gps_noise_std", [1.0, 1.0, 1.8]), dtype=float), MIN_GPS_STD)
    for idx_k, xyz in zip(gps_imu_idx, gps_pos):
        graph.add_gps_factor(
            GpsFactor3D(
                kf_idx=imu_to_kf[int(idx_k)],
                gps_xyz=xyz,
                lever_arm_b=lever_arm_b,
                inv_std=1.0 / gps_std,
            )
        )

    est_kf = graph.solve(init_kf, irls_iterations=irls_iterations, cauchy_scale=cauchy_scale)
    est_full = _propagate_full_rate(t_imu, imu_acc, imu_gyro, kf_indices, est_kf)

    if output_csv is not None:
        write_table(
            output_csv,
            ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw"],
            np.column_stack([t_imu, est_full[:, POS], est_full[:, VEL], rotvec_to_rpy(est_full[:, ROT])]),
        )

    fg_pos_rmse = _position_rmse(est_full[:, POS], gt[:, 1:4])
    dr_pos_rmse = _position_rmse(dr_full[:, POS], gt[:, 1:4])

    if plot_path is not None:
        plot_advanced_result(
            dataset_dir,
            est_full[:, POS],
            plot_path,
            fg_pos_rmse=fg_pos_rmse,
            dr_xyz=dr_full[:, POS],
        )

    return {"imu_dr_pos_rmse_m": dr_pos_rmse, "factor_graph_pos_rmse_m": fg_pos_rmse}


def main() -> None:
    parser = argparse.ArgumentParser(description="v1 3D Factor-Graph INS/GPS fusion")
    parser.add_argument("dataset", type=Path, help="Path to advanced CSV dataset folder")
    parser.add_argument("--output", type=Path, default=None, help="Output estimated CSV path")
    parser.add_argument("--plot", type=Path, default=None, help="Optional output plot PNG path")
    parser.add_argument("--keyframe-hz", type=float, default=5.0)
    args = parser.parse_args()

    metrics = run_advanced_fusion(
        args.dataset,
        output_csv=args.output,
        plot_path=args.plot,
        keyframe_hz=args.keyframe_hz,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
