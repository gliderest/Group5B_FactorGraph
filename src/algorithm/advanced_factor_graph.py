"""v1 3D (6-DoF) Factor-Graph INS/GPS fusion with IMU preintegration and robust GPS."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

GRAVITY_ENU = np.array([0.0, 0.0, -9.81], dtype=float)
STATE_DIM = 15  # [p(3), v(3), rotvec(3), ba(3), bg(3)]


def _skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def _so3_exp(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3)."""
    return Rotation.from_rotvec(rotvec).as_matrix()


def _so3_log(rmat: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3)."""
    return Rotation.from_matrix(rmat).as_rotvec()


@dataclass
class PreintegratedImu:
    i: int
    j: int
    dt_ij: float
    delta_r: np.ndarray
    delta_v: np.ndarray
    delta_p: np.ndarray
    j_r_bg: np.ndarray
    j_v_ba: np.ndarray
    j_v_bg: np.ndarray
    j_p_ba: np.ndarray
    j_p_bg: np.ndarray
    inv_std: np.ndarray  # length 15: [p(3), v(3), r(3), ba(3), bg(3)]


@dataclass
class GpsFactor3D:
    kf_idx: int
    gps_xyz: np.ndarray
    lever_arm_b: np.ndarray
    inv_std: np.ndarray  # length 3
    weight: float = 1.0


def preintegrate_imu_segment(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    k_start: int,
    k_end: int,
    kf_i: int,
    kf_j: int,
    acc_noise_std: float,
    gyro_noise_std: float,
    acc_bias_rw: float,
    gyro_bias_rw: float,
) -> PreintegratedImu:
    """Preintegrate IMU measurements from k_start to k_end (with zero nominal bias)."""
    delta_r = np.eye(3, dtype=float)
    delta_v = np.zeros(3, dtype=float)
    delta_p = np.zeros(3, dtype=float)

    j_r_bg = np.zeros((3, 3), dtype=float)
    j_v_ba = np.zeros((3, 3), dtype=float)
    j_v_bg = np.zeros((3, 3), dtype=float)
    j_p_ba = np.zeros((3, 3), dtype=float)
    j_p_bg = np.zeros((3, 3), dtype=float)

    for k in range(k_start, k_end):
        dt = float(t_imu[k + 1] - t_imu[k])
        a = imu_acc[k]
        w = imu_gyro[k]

        d_r_step = _so3_exp(w * dt)
        jr_approx = np.eye(3) - 0.5 * _skew(w * dt)
        a_skew = _skew(a)

        j_p_ba = j_p_ba + j_v_ba * dt - 0.5 * delta_r * (dt**2)
        j_p_bg = j_p_bg + j_v_bg * dt - 0.5 * delta_r @ a_skew @ j_r_bg * (dt**2)
        j_v_ba = j_v_ba - delta_r * dt
        j_v_bg = j_v_bg - delta_r @ a_skew @ j_r_bg * dt
        j_r_bg = d_r_step.T @ j_r_bg - jr_approx * dt

        delta_p = delta_p + delta_v * dt + 0.5 * (delta_r @ a) * (dt**2)
        delta_v = delta_v + (delta_r @ a) * dt
        delta_r = delta_r @ d_r_step

    dt_ij = float(t_imu[k_end] - t_imu[k_start])
    dt_sqrt = np.sqrt(max(dt_ij, 1e-4))
    p_std = max(0.5 * acc_noise_std * dt_ij * dt_sqrt, 0.02)
    v_std = max(acc_noise_std * dt_sqrt, 0.02)
    r_std = max(gyro_noise_std * dt_sqrt, 0.005)
    ba_std = max(acc_bias_rw * dt_sqrt, 1e-3)
    bg_std = max(gyro_bias_rw * dt_sqrt, 1e-4)

    inv_std = 1.0 / np.concatenate(
        [
            np.full(3, p_std),
            np.full(3, v_std),
            np.full(3, r_std),
            np.full(3, ba_std),
            np.full(3, bg_std),
        ]
    )

    return PreintegratedImu(
        i=kf_i,
        j=kf_j,
        dt_ij=dt_ij,
        delta_r=delta_r,
        delta_v=delta_v,
        delta_p=delta_p,
        j_r_bg=j_r_bg,
        j_v_ba=j_v_ba,
        j_v_bg=j_v_bg,
        j_p_ba=j_p_ba,
        j_p_bg=j_p_bg,
        inv_std=inv_std,
    )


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

    def _residual(self, flat_states: np.ndarray) -> np.ndarray:
        X = flat_states.reshape(self.n_keyframes, STATE_DIM)
        res_parts: list[np.ndarray] = []

        if self.prior_target is not None and self.prior_inv_std is not None:
            xi = X[0]
            r_prior = _so3_log(_so3_exp(self.prior_target[6:9]).T @ _so3_exp(xi[6:9]))
            diff = np.concatenate(
                [
                    xi[0:3] - self.prior_target[0:3],
                    xi[3:6] - self.prior_target[3:6],
                    r_prior,
                    xi[9:12] - self.prior_target[9:12],
                    xi[12:15] - self.prior_target[12:15],
                ]
            )
            res_parts.append(diff * self.prior_inv_std)

        for f in self.imus:
            xi = X[f.i]
            xj = X[f.j]
            pi, vi, ri_vec, bai, bgi = xi[0:3], xi[3:6], xi[6:9], xi[9:12], xi[12:15]
            pj, vj, rj_vec, baj, bgj = xj[0:3], xj[3:6], xj[6:9], xj[9:12], xj[12:15]

            r_i = _so3_exp(ri_vec)
            r_j = _so3_exp(rj_vec)

            dr_corr = f.delta_r @ _so3_exp(f.j_r_bg @ bgi)
            dv_corr = f.delta_v + f.j_v_ba @ bai + f.j_v_bg @ bgi
            dp_corr = f.delta_p + f.j_p_ba @ bai + f.j_p_bg @ bgi

            dt = f.dt_ij
            err_p = r_i.T @ (pj - pi - vi * dt - 0.5 * GRAVITY_ENU * (dt**2)) - dp_corr
            err_v = r_i.T @ (vj - vi - GRAVITY_ENU * dt) - dv_corr
            err_r = _so3_log(dr_corr.T @ r_i.T @ r_j)
            err_ba = baj - bai
            err_bg = bgj - bgi

            err = np.concatenate([err_p, err_v, err_r, err_ba, err_bg])
            res_parts.append(err * f.inv_std)

        for g in self.gps:
            xk = X[g.kf_idx]
            r_k = _so3_exp(xk[6:9])
            pred_ant = xk[0:3] + r_k @ g.lever_arm_b
            res_parts.append(g.weight * (pred_ant - g.gps_xyz) * g.inv_std)

        return np.concatenate(res_parts)

    def _sparsity_pattern(self) -> lil_matrix:
        n_prior = STATE_DIM if self.prior_target is not None else 0
        n_res = n_prior + len(self.imus) * STATE_DIM + len(self.gps) * 3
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
            c0 = g.kf_idx * STATE_DIM
            S[row : row + 3, c0 : c0 + 9] = 1
            row += 3

        return S

    def solve(self, init_states: np.ndarray, max_nfev: int = 300) -> np.ndarray:
        """Solve sparse NLLS with IRLS Cauchy weighting on GPS factors for outlier rejection."""
        x_curr = init_states.copy()
        sparsity = self._sparsity_pattern()

        for irls_iter in range(3):
            result = least_squares(
                self._residual,
                x_curr.ravel(),
                jac_sparsity=sparsity,
                method="trf",
                loss="linear",
                ftol=1e-4,
                xtol=1e-4,
                max_nfev=max_nfev,
            )
            x_curr = result.x.reshape(self.n_keyframes, STATE_DIM)

            # Update GPS factor weights (Cauchy robust weight) based on 3D normalized residual
            if irls_iter < 2:
                for g in self.gps:
                    xk = x_curr[g.kf_idx]
                    pred_ant = xk[0:3] + _so3_exp(xk[6:9]) @ g.lever_arm_b
                    r_norm = float(np.linalg.norm((pred_ant - g.gps_xyz) * g.inv_std))
                    g.weight = float(1.0 / (1.0 + (r_norm / 3.0) ** 2))

        return x_curr


def imu_dead_reckoning_3d(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    init_state: np.ndarray,
) -> np.ndarray:
    """Open-loop 3D IMU mechanization from initial 15-dim state."""
    n = len(t_imu)
    states = np.zeros((n, STATE_DIM), dtype=float)
    states[0] = init_state
    for k in range(n - 1):
        dt = float(t_imu[k + 1] - t_imu[k])
        p, v, r_vec, ba, bg = (
            states[k, 0:3],
            states[k, 3:6],
            states[k, 6:9],
            states[k, 9:12],
            states[k, 12:15],
        )
        r_wb = _so3_exp(r_vec)
        a_w = r_wb @ (imu_acc[k] - ba) + GRAVITY_ENU
        r_next = r_wb @ _so3_exp((imu_gyro[k] - bg) * dt)

        states[k + 1, 0:3] = p + v * dt + 0.5 * a_w * (dt**2)
        states[k + 1, 3:6] = v + a_w * dt
        states[k + 1, 6:9] = _so3_log(r_next)
        states[k + 1, 9:12] = ba
        states[k + 1, 12:15] = bg
    return states


def _propagate_full_rate(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    kf_indices: np.ndarray,
    kf_states: np.ndarray,
) -> np.ndarray:
    """Propagate keyframe estimates across each IMU interval to full 100 Hz rate."""
    n = len(t_imu)
    full = np.zeros((n, STATE_DIM), dtype=float)
    for idx_i in range(len(kf_indices) - 1):
        k0 = int(kf_indices[idx_i])
        k1 = int(kf_indices[idx_i + 1])
        full[k0] = kf_states[idx_i]
        ba = kf_states[idx_i, 9:12]
        bg = kf_states[idx_i, 12:15]
        for k in range(k0, k1):
            dt = float(t_imu[k + 1] - t_imu[k])
            r_wb = _so3_exp(full[k, 6:9])
            a_w = r_wb @ (imu_acc[k] - ba) + GRAVITY_ENU
            r_next = r_wb @ _so3_exp((imu_gyro[k] - bg) * dt)
            full[k + 1, 0:3] = full[k, 0:3] + full[k, 3:6] * dt + 0.5 * a_w * (dt**2)
            full[k + 1, 3:6] = full[k, 3:6] + a_w * dt
            full[k + 1, 6:9] = _so3_log(r_next)
            full[k + 1, 9:12] = ba
            full[k + 1, 12:15] = bg
    full[-1] = kf_states[-1]
    return full


def run_advanced_fusion(
    dataset_dir: Path,
    output_csv: Path | None = None,
    keyframe_hz: float = 5.0,
) -> dict[str, float]:
    """Run v1 3D Factor-Graph INS/GPS fusion on an advanced CSV dataset."""
    meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    imu = np.loadtxt(dataset_dir / "imu.csv", delimiter=",", skiprows=1)
    gps = np.loadtxt(dataset_dir / "gps.csv", delimiter=",", skiprows=1)
    gt = np.loadtxt(dataset_dir / "ground_truth.csv", delimiter=",", skiprows=1)

    t_imu = imu[:, 0]
    imu_acc = imu[:, 1:4]
    imu_gyro = imu[:, 4:7]

    time_offset_s = float(meta.get("gps_time_offset_s", 0.0))
    t_gps_corr = gps[:, 0] - time_offset_s
    gps_pos = gps[:, 1:4]
    gps_imu_idx = np.argmin(np.abs(t_imu[:, None] - t_gps_corr[None, :]), axis=0)

    imu_hz = float(meta.get("imu_hz", 100.0))
    kf_step = max(1, int(round(imu_hz / keyframe_hz)))
    kf_set = set(range(0, len(t_imu), kf_step))
    kf_set.add(len(t_imu) - 1)
    kf_set.update(gps_imu_idx.tolist())
    kf_indices = np.array(sorted(kf_set), dtype=int)
    imu_to_kf = {int(k): i for i, k in enumerate(kf_indices)}

    # Initial 15-dim state from ground-truth start (p, v, R) with zero initial bias guess
    r0 = Rotation.from_euler("ZYX", [gt[0, 9], gt[0, 8], gt[0, 7]], degrees=False).as_rotvec()
    init_state = np.concatenate([gt[0, 1:4], gt[0, 4:7], r0, np.zeros(6)])

    dr_full = imu_dead_reckoning_3d(t_imu, imu_acc, imu_gyro, init_state)
    init_kf = dr_full[kf_indices].copy()
    t_kf = t_imu[kf_indices]
    # Median-filter GPS positions to avoid initializing on outlier spikes
    gps_smooth = gps_pos.copy()
    if len(gps_pos) >= 5:
        for i_g in range(len(gps_pos)):
            lo, hi = max(0, i_g - 2), min(len(gps_pos), i_g + 3)
            gps_smooth[i_g] = np.median(gps_pos[lo:hi], axis=0)
    for axis in range(3):
        init_kf[:, axis] = np.interp(t_kf, t_gps_corr, gps_smooth[:, axis])
    init_kf[:, 3:6] = np.gradient(init_kf[:, 0:3], t_kf, axis=0)

    graph = AdvancedFactorGraph3D(len(kf_indices))
    graph.set_prior(
        init_state,
        std=np.array(
            [0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 0.05, 0.05, 0.05]
        ),
    )

    acc_std = float(meta.get("accel_noise_std", 0.08))
    gyro_std = float(meta.get("gyro_noise_std", 0.008))
    acc_rw = float(meta.get("accel_bias_rw_std", 0.005))
    gyro_rw = float(meta.get("gyro_bias_rw_std", 0.0005))

    for i in range(len(kf_indices) - 1):
        factor = preintegrate_imu_segment(
            t_imu,
            imu_acc,
            imu_gyro,
            int(kf_indices[i]),
            int(kf_indices[i + 1]),
            i,
            i + 1,
            acc_std,
            gyro_std,
            acc_rw,
            gyro_rw,
        )
        graph.add_imu_factor(factor)

    lever_arm_b = np.asarray(meta.get("lever_arm_b", [0.0, 0.0, 0.0]), dtype=float)
    gps_std = np.asarray(meta.get("gps_noise_std", [1.0, 1.0, 1.8]), dtype=float)
    for idx_k, xyz in zip(gps_imu_idx, gps_pos):
        graph.add_gps_factor(
            GpsFactor3D(
                kf_idx=imu_to_kf[int(idx_k)],
                gps_xyz=xyz,
                lever_arm_b=lever_arm_b,
                inv_std=1.0 / gps_std,
            )
        )

    est_kf = graph.solve(init_kf)
    est_full = _propagate_full_rate(t_imu, imu_acc, imu_gyro, kf_indices, est_kf)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        euler_zyx = Rotation.from_rotvec(est_full[:, 6:9]).as_euler("ZYX", degrees=False)
        euler_rpy = euler_zyx[:, [2, 1, 0]]
        out_arr = np.column_stack([t_imu, est_full[:, 0:3], est_full[:, 3:6], euler_rpy])
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw"])
            writer.writerows(out_arr.tolist())

    fg_pos_rmse = float(np.sqrt(np.mean(np.sum((est_full[:, 0:3] - gt[:, 1:4]) ** 2, axis=1))))
    dr_pos_rmse = float(np.sqrt(np.mean(np.sum((dr_full[:, 0:3] - gt[:, 1:4]) ** 2, axis=1))))
    return {"imu_dr_pos_rmse_m": dr_pos_rmse, "factor_graph_pos_rmse_m": fg_pos_rmse}


def main() -> None:
    parser = argparse.ArgumentParser(description="v1 3D Factor-Graph INS/GPS fusion")
    parser.add_argument("dataset", type=Path, help="Path to advanced CSV dataset folder")
    parser.add_argument("--output", type=Path, default=None, help="Output estimated CSV path")
    parser.add_argument("--keyframe-hz", type=float, default=5.0)
    args = parser.parse_args()

    metrics = run_advanced_fusion(
        args.dataset, output_csv=args.output, keyframe_hz=args.keyframe_hz
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
