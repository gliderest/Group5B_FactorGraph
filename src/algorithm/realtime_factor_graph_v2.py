"""v2 Real-Time Sliding-Window Factor-Graph INS/GPS for Drone Stabilization."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.algorithm.advanced_factor_graph import (
    GRAVITY_ENU,
    STATE_DIM,
    AdvancedFactorGraph3D,
    GpsFactor3D,
    PreintegratedImu,
    _so3_exp,
    _so3_log,
    preintegrate_imu_segment,
)
from src.data_generator.advanced_generator import (
    _compute_attitude_and_omega,
    _custom_equation_trajectory_3d,
    _preset_trajectory_3d,
    _random_fourier_trajectory_3d,
    _simulate_bias_random_walk,
)


@dataclass
class _WindowNode:
    kf_id: int
    state: np.ndarray
    gps_xyz: np.ndarray | None = None
    gps_inv_std: np.ndarray | None = None
    lever_arm_b: np.ndarray | None = None


class SlidingWindowFactorGraphV2:
    """Fixed-lag (sliding-window) 3D Factor Graph for real-time drone estimation."""

    def __init__(
        self,
        init_state: np.ndarray,
        window_size: int = 16,
        acc_noise_std: float = 0.08,
        gyro_noise_std: float = 0.008,
        acc_bias_rw: float = 0.005,
        gyro_bias_rw: float = 0.0005,
    ) -> None:
        self.window_size = window_size
        self.acc_noise_std = acc_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.acc_bias_rw = acc_bias_rw
        self.gyro_bias_rw = gyro_bias_rw

        self.nodes: deque[_WindowNode] = deque(
            [_WindowNode(kf_id=0, state=init_state.copy())]
        )
        self.imus: deque[PreintegratedImu] = deque()
        self.prior_std = np.array(
            [0.35, 0.35, 0.35, 0.25, 0.25, 0.25, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.012, 0.012, 0.012]
        )
        self.solve_times_ms: list[float] = []
        self._sparsity_cache: dict[tuple[int, int], object] = {}

    @property
    def latest_state(self) -> np.ndarray:
        return self.nodes[-1].state

    def step_keyframe(
        self,
        t_seg: np.ndarray,
        acc_seg: np.ndarray,
        gyro_seg: np.ndarray,
        gps_xyz: np.ndarray | None = None,
        gps_std: np.ndarray | None = None,
        lever_arm_b: np.ndarray | None = None,
    ) -> np.ndarray:
        """Add one new IMU-preintegrated keyframe (+ optional GPS) and solve sliding window."""
        t_start = time.perf_counter()
        prev_state = self.nodes[-1].state.copy()
        ba, bg = prev_state[9:12], prev_state[12:15]

        # Preintegrate new segment
        seg_factor = preintegrate_imu_segment(
            t_seg,
            acc_seg,
            gyro_seg,
            0,
            len(t_seg) - 1,
            0,
            1,
            self.acc_noise_std,
            self.gyro_noise_std,
            self.acc_bias_rw,
            self.gyro_bias_rw,
        )

        # Forward-propagate initial guess for new keyframe using current bias estimate
        r_prev = _so3_exp(prev_state[6:9])
        dr_corr = seg_factor.delta_r @ _so3_exp(seg_factor.j_r_bg @ bg)
        dv_corr = seg_factor.delta_v + seg_factor.j_v_ba @ ba + seg_factor.j_v_bg @ bg
        dp_corr = seg_factor.delta_p + seg_factor.j_p_ba @ ba + seg_factor.j_p_bg @ bg

        dt = seg_factor.dt_ij
        p_new = prev_state[0:3] + prev_state[3:6] * dt + 0.5 * GRAVITY_ENU * (dt**2) + r_prev @ dp_corr
        v_new = prev_state[3:6] + GRAVITY_ENU * dt + r_prev @ dv_corr
        r_new = _so3_log(r_prev @ dr_corr)
        x_new = np.concatenate([p_new, v_new, r_new, ba, bg])

        new_id = self.nodes[-1].kf_id + 1
        node = _WindowNode(
            kf_id=new_id,
            state=x_new,
            gps_xyz=None if gps_xyz is None else gps_xyz.copy(),
            gps_inv_std=None if gps_std is None else 1.0 / gps_std,
            lever_arm_b=np.zeros(3) if lever_arm_b is None else lever_arm_b.copy(),
        )
        self.nodes.append(node)
        self.imus.append(seg_factor)

        # Marginalize oldest node when exceeding window_size
        while len(self.nodes) > self.window_size:
            self.nodes.popleft()
            self.imus.popleft()

        # Build local factor graph over the sliding window
        n_win = len(self.nodes)
        graph = AdvancedFactorGraph3D(n_win)
        graph.set_prior(self.nodes[0].state, self.prior_std)

        for idx, imu_f in enumerate(self.imus):
            graph.add_imu_factor(
                PreintegratedImu(
                    i=idx,
                    j=idx + 1,
                    dt_ij=imu_f.dt_ij,
                    delta_r=imu_f.delta_r,
                    delta_v=imu_f.delta_v,
                    delta_p=imu_f.delta_p,
                    j_r_bg=imu_f.j_r_bg,
                    j_v_ba=imu_f.j_v_ba,
                    j_v_bg=imu_f.j_v_bg,
                    j_p_ba=imu_f.j_p_ba,
                    j_p_bg=imu_f.j_p_bg,
                    inv_std=imu_f.inv_std,
                )
            )

        for idx, n in enumerate(self.nodes):
            if n.gps_xyz is not None and n.gps_inv_std is not None and n.lever_arm_b is not None:
                pred_ant = n.state[0:3] + _so3_exp(n.state[6:9]) @ n.lever_arm_b
                r_norm = float(np.linalg.norm((pred_ant - n.gps_xyz) * n.gps_inv_std))
                w = float(min(1.0, 4.5 / max(r_norm, 1e-6)))
                graph.add_gps_factor(
                    GpsFactor3D(
                        kf_idx=idx,
                        gps_xyz=n.gps_xyz,
                        lever_arm_b=n.lever_arm_b,
                        inv_std=n.gps_inv_std,
                        weight=w,
                    )
                )

        init_win = np.stack([n.state for n in self.nodes], axis=0)
        cache = graph._build_cache()
        sparsity = graph._sparsity_pattern().tocsr()
        res = least_squares(
            lambda x: graph._residual_vec(x, cache),
            init_win.ravel(),
            jac_sparsity=sparsity,
            method="trf",
            loss="linear",
            ftol=1e-4,
            xtol=1e-4,
            max_nfev=120,
        )
        solved_win = res.x.reshape(n_win, STATE_DIM)
        for idx, n in enumerate(self.nodes):
            n.state = solved_win[idx]

        self.solve_times_ms.append((time.perf_counter() - t_start) * 1000.0)
        return self.nodes[-1].state.copy()


def _propagate_imu_step(
    state: np.ndarray, acc_meas: np.ndarray, gyro_meas: np.ndarray, dt: float
) -> np.ndarray:
    """Propagate 15-dim state by one 100 Hz IMU tick."""
    ba, bg = state[9:12], state[12:15]
    r_wb = _so3_exp(state[6:9])
    a_w = r_wb @ (acc_meas - ba) + GRAVITY_ENU
    r_next = r_wb @ _so3_exp((gyro_meas - bg) * dt)
    out = state.copy()
    out[0:3] = state[0:3] + state[3:6] * dt + 0.5 * a_w * (dt**2)
    out[3:6] = state[3:6] + a_w * dt
    out[6:9] = _so3_log(r_next)
    return out


def simulate_closed_loop_drone(
    mode: str = "preset",
    preset_name: str = "spiral_3d",
    x_expr: str = "25*cos(0.2*t)",
    y_expr: str = "25*sin(0.2*t)",
    z_expr: str = "10 + 0.3*t",
    duration_s: float = 25.0,
    seed: int = 42,
    gps_outages: list[list[float]] | None = None,
    gps_outlier_prob: float = 0.06,
    window_size: int = 16,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Compare closed-loop drone flight stability: Raw GPS+IMU vs Real-Time FG v2."""
    if gps_outages is None:
        gps_outages = [[8.0, 13.0]]

    rng = np.random.default_rng(seed)
    imu_hz, gps_hz, kf_hz = 100.0, 2.0, 2.0
    dt = 1.0 / imu_hz
    n_steps = int(round(duration_s * imu_hz)) + 1
    t = np.linspace(0.0, duration_s, n_steps)

    if mode == "preset":
        p_ref, v_ref, a_ref, _ = _preset_trajectory_3d(t, preset_name)
    elif mode == "random_fourier":
        p_ref, v_ref, a_ref, _ = _random_fourier_trajectory_3d(t, seed)
    else:
        p_ref, v_ref, a_ref, _ = _custom_equation_trajectory_3d(t, x_expr, y_expr, z_expr)

    _, r_ref_all, omega_ref_all = _compute_attitude_and_omega(t, v_ref, a_ref)

    # Pre-generate shared sensor noise, bias drift, wind disturbance, and GPS faults
    acc_noise_std, gyro_noise_std = 0.08, 0.008
    acc_bias_rw, gyro_bias_rw = 0.005, 0.0005
    b_a = _simulate_bias_random_walk(rng, n_steps, dt, 0.15, acc_bias_rw)
    b_g = _simulate_bias_random_walk(rng, n_steps, dt, 0.01, gyro_bias_rw)
    acc_noise = rng.normal(0.0, acc_noise_std, size=(n_steps, 3))
    gyro_noise = rng.normal(0.0, gyro_noise_std, size=(n_steps, 3))
    wind_w = rng.normal(0.0, 0.35, size=(n_steps, 3))

    gps_std = np.array([1.0, 1.0, 1.8])
    gps_step = int(round(imu_hz / gps_hz))
    kf_step = int(round(imu_hz / kf_hz))
    lever_arm_b = np.array([0.25, -0.10, 0.15])

    # Pre-generate GPS validity, noise, and outliers per step
    gps_valid = np.zeros(n_steps, dtype=bool)
    gps_noise_arr = rng.normal(0.0, gps_std, size=(n_steps, 3))
    for k in range(0, n_steps, gps_step):
        in_outage = any(float(s) <= t[k] <= float(e) for s, e in gps_outages)
        if not in_outage:
            gps_valid[k] = True
            if rng.random() < gps_outlier_prob:
                gps_noise_arr[k] += rng.normal(0.0, 18.0, size=3)

    kp, kd = 2.5, 2.2

    def _run_flight(use_fg: bool) -> tuple[np.ndarray, list[float]]:
        p_true = p_ref[0].copy()
        v_true = v_ref[0].copy()
        p_hist = np.zeros((n_steps, 3), dtype=float)
        p_hist[0] = p_true

        r0 = Rotation.from_matrix(r_ref_all[0]).as_rotvec()
        est_state = np.concatenate([p_true, v_true, r0, np.zeros(6)])
        fg = (
            SlidingWindowFactorGraphV2(
                est_state,
                window_size=window_size,
                acc_noise_std=acc_noise_std,
                gyro_noise_std=gyro_noise_std,
                acc_bias_rw=acc_bias_rw,
                gyro_bias_rw=gyro_bias_rw,
            )
            if use_fg
            else None
        )

        imu_acc_buf = np.zeros((n_steps, 3), dtype=float)
        imu_gyro_buf = np.zeros((n_steps, 3), dtype=float)
        last_kf = 0

        for k in range(n_steps - 1):
            # 1. Controller computes desired world acceleration from current estimate
            a_cmd_w = a_ref[k] + kp * (p_ref[k] - est_state[0:3]) + kd * (v_ref[k] - est_state[3:6])
            a_actual_w = a_cmd_w + wind_w[k]

            # 2. Simulate IMU measurement on actual drone body
            r_wb = r_ref_all[k]
            f_b_true = r_wb.T @ (a_actual_w - GRAVITY_ENU)
            imu_acc_buf[k] = f_b_true + b_a[k] + acc_noise[k]
            imu_gyro_buf[k] = omega_ref_all[k] + b_g[k] + gyro_noise[k]

            # 3. Step actual drone physics
            p_true = p_true + v_true * dt + 0.5 * a_actual_w * (dt**2)
            v_true = v_true + a_actual_w * dt
            p_hist[k + 1] = p_true

            # 4. Propagate estimator at 100 Hz
            est_state = _propagate_imu_step(est_state, imu_acc_buf[k], imu_gyro_buf[k], dt)

            # 5. GPS observation at k+1 (if available)
            gps_meas = None
            if gps_valid[k + 1]:
                gps_meas = p_true + r_ref_all[k + 1] @ lever_arm_b + gps_noise_arr[k + 1]

            if use_fg and fg is not None:
                if (k + 1 - last_kf) >= kf_step or gps_meas is not None:
                    est_state = fg.step_keyframe(
                        t[last_kf : k + 2],
                        imu_acc_buf[last_kf : k + 2],
                        imu_gyro_buf[last_kf : k + 2],
                        gps_xyz=gps_meas,
                        gps_std=gps_std,
                        lever_arm_b=lever_arm_b,
                    )
                    last_kf = k + 1
            elif gps_meas is not None:
                # Without Factor Graph: direct noisy GPS position reset (vulnerable to outliers & drift)
                est_state[0:3] = gps_meas

        return p_hist, (fg.solve_times_ms if fg is not None else [])

    p_no_fg, _ = _run_flight(use_fg=False)
    p_fg_v2, solve_ms = _run_flight(use_fg=True)

    # Collect GPS measurements for visualization
    gps_pts_list = []
    for k in range(0, n_steps, gps_step):
        if gps_valid[k]:
            gps_pts_list.append(p_ref[k] + r_ref_all[k] @ lever_arm_b + gps_noise_arr[k])
    p_gps = np.array(gps_pts_list, dtype=float) if gps_pts_list else np.zeros((0, 3))

    rmse_no_fg = float(np.sqrt(np.mean(np.sum((p_no_fg - p_ref) ** 2, axis=1))))
    max_no_fg = float(np.max(np.linalg.norm(p_no_fg - p_ref, axis=1)))
    rmse_fg_v2 = float(np.sqrt(np.mean(np.sum((p_fg_v2 - p_ref) ** 2, axis=1))))
    max_fg_v2 = float(np.max(np.linalg.norm(p_fg_v2 - p_ref, axis=1)))
    mean_solve_ms = float(np.mean(solve_ms)) if solve_ms else 0.0

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "v2_closed_loop.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "ref_x", "ref_y", "ref_z", "nofg_x", "nofg_y", "nofg_z", "fgv2_x", "fgv2_y", "fgv2_z"])
            writer.writerows(np.column_stack([t, p_ref, p_no_fg, p_fg_v2]).tolist())

    return {
        "t": t,
        "p_ref": p_ref,
        "p_no_fg": p_no_fg,
        "p_fg_v2": p_fg_v2,
        "p_gps": p_gps,
        "metrics": {
            "tracking_rmse_no_fg_m": rmse_no_fg,
            "tracking_max_no_fg_m": max_no_fg,
            "tracking_rmse_fg_v2_m": rmse_fg_v2,
            "tracking_max_fg_v2_m": max_fg_v2,
            "mean_solve_time_ms": mean_solve_ms,
        },
    }


def simulate_closed_loop_drone_stream(
    mode: str = "preset",
    preset_name: str = "spiral_3d",
    x_expr: str = "25*cos(0.2*t)",
    y_expr: str = "25*sin(0.2*t)",
    z_expr: str = "10 + 0.3*t",
    duration_s: float = 25.0,
    seed: int = 42,
    gps_outages: list[list[float]] | None = None,
    gps_outlier_prob: float = 0.06,
    window_size: int = 16,
    emit_stride: int = 5,
    output_dir: Path | None = None,
):
    """Generator that steps both No-FG and FG-v2 flights in lockstep and yields chunks."""
    if gps_outages is None:
        gps_outages = [[8.0, 13.0]]

    rng = np.random.default_rng(seed)
    imu_hz, gps_hz, kf_hz = 100.0, 2.0, 2.0
    dt = 1.0 / imu_hz
    n_steps = int(round(duration_s * imu_hz)) + 1
    t = np.linspace(0.0, duration_s, n_steps)

    if mode == "preset":
        p_ref, v_ref, a_ref, _ = _preset_trajectory_3d(t, preset_name)
    elif mode == "random_fourier":
        p_ref, v_ref, a_ref, _ = _random_fourier_trajectory_3d(t, seed)
    else:
        p_ref, v_ref, a_ref, _ = _custom_equation_trajectory_3d(t, x_expr, y_expr, z_expr)

    _, r_ref_all, omega_ref_all = _compute_attitude_and_omega(t, v_ref, a_ref)

    acc_noise_std, gyro_noise_std = 0.08, 0.008
    acc_bias_rw, gyro_bias_rw = 0.005, 0.0005
    b_a = _simulate_bias_random_walk(rng, n_steps, dt, 0.15, acc_bias_rw)
    b_g = _simulate_bias_random_walk(rng, n_steps, dt, 0.01, gyro_bias_rw)
    acc_noise = rng.normal(0.0, acc_noise_std, size=(n_steps, 3))
    gyro_noise = rng.normal(0.0, gyro_noise_std, size=(n_steps, 3))
    wind_w = rng.normal(0.0, 0.35, size=(n_steps, 3))

    gps_std = np.array([1.0, 1.0, 1.8])
    gps_step = int(round(imu_hz / gps_hz))
    kf_step = int(round(imu_hz / kf_hz))
    lever_arm_b = np.array([0.25, -0.10, 0.15])

    gps_valid = np.zeros(n_steps, dtype=bool)
    gps_noise_arr = rng.normal(0.0, gps_std, size=(n_steps, 3))
    for k in range(0, n_steps, gps_step):
        in_outage = any(float(s) <= t[k] <= float(e) for s, e in gps_outages)
        if not in_outage:
            gps_valid[k] = True
            if rng.random() < gps_outlier_prob:
                gps_noise_arr[k] += rng.normal(0.0, 18.0, size=3)

    kp, kd = 2.5, 2.2
    r0 = Rotation.from_matrix(r_ref_all[0]).as_rotvec()

    p_true_no = p_ref[0].copy()
    v_true_no = v_ref[0].copy()
    est_no = np.concatenate([p_true_no, v_true_no, r0, np.zeros(6)])
    p_hist_no = np.zeros((n_steps, 3), dtype=float)
    p_hist_no[0] = p_true_no

    p_true_fg = p_ref[0].copy()
    v_true_fg = v_ref[0].copy()
    est_fg = np.concatenate([p_true_fg, v_true_fg, r0, np.zeros(6)])
    p_hist_fg = np.zeros((n_steps, 3), dtype=float)
    p_hist_fg[0] = p_true_fg
    fg = SlidingWindowFactorGraphV2(
        est_fg,
        window_size=window_size,
        acc_noise_std=acc_noise_std,
        gyro_noise_std=gyro_noise_std,
        acc_bias_rw=acc_bias_rw,
        gyro_bias_rw=gyro_bias_rw,
    )
    imu_acc_fg = np.zeros((n_steps, 3), dtype=float)
    imu_gyro_fg = np.zeros((n_steps, 3), dtype=float)
    last_kf = 0

    sq_err_no = 0.0
    sq_err_fg = 0.0
    max_err_no = 0.0
    max_err_fg = 0.0
    count_pts = 1

    buf_t: list[float] = [round(float(t[0]), 3)]
    buf_ref: list[np.ndarray] = [p_ref[0]]
    buf_no: list[np.ndarray] = [p_true_no.copy()]
    buf_fg: list[np.ndarray] = [p_true_fg.copy()]
    buf_gps: list[np.ndarray] = []
    if gps_valid[0]:
        buf_gps.append(p_true_fg + r_ref_all[0] @ lever_arm_b + gps_noise_arr[0])

    def _pack_pts(arr_list: list[np.ndarray]) -> dict[str, list[float]]:
        if not arr_list:
            return {"x": [], "y": [], "z": []}
        a = np.asarray(arr_list, dtype=float)
        return {
            "x": a[:, 0].round(3).tolist(),
            "y": a[:, 1].round(3).tolist(),
            "z": a[:, 2].round(3).tolist(),
        }
    for k in range(n_steps - 1):
        r_wb = r_ref_all[k]

        # --- Step No-FG ---
        a_cmd_no = a_ref[k] + kp * (p_ref[k] - est_no[0:3]) + kd * (v_ref[k] - est_no[3:6])
        a_act_no = a_cmd_no + wind_w[k]
        acc_m_no = r_wb.T @ (a_act_no - GRAVITY_ENU) + b_a[k] + acc_noise[k]
        gyro_m_no = omega_ref_all[k] + b_g[k] + gyro_noise[k]
        p_true_no = p_true_no + v_true_no * dt + 0.5 * a_act_no * (dt**2)
        v_true_no = v_true_no + a_act_no * dt
        p_hist_no[k + 1] = p_true_no
        est_no = _propagate_imu_step(est_no, acc_m_no, gyro_m_no, dt)
        if gps_valid[k + 1]:
            est_no[0:3] = p_true_no + r_ref_all[k + 1] @ lever_arm_b + gps_noise_arr[k + 1]

        # --- Step FG-v2 ---
        a_cmd_fg = a_ref[k] + kp * (p_ref[k] - est_fg[0:3]) + kd * (v_ref[k] - est_fg[3:6])
        a_act_fg = a_cmd_fg + wind_w[k]
        imu_acc_fg[k] = r_wb.T @ (a_act_fg - GRAVITY_ENU) + b_a[k] + acc_noise[k]
        imu_gyro_fg[k] = omega_ref_all[k] + b_g[k] + gyro_noise[k]
        p_true_fg = p_true_fg + v_true_fg * dt + 0.5 * a_act_fg * (dt**2)
        v_true_fg = v_true_fg + a_act_fg * dt
        p_hist_fg[k + 1] = p_true_fg
        est_fg = _propagate_imu_step(est_fg, imu_acc_fg[k], imu_gyro_fg[k], dt)

        gps_meas_fg = None
        if gps_valid[k + 1]:
            gps_meas_fg = p_true_fg + r_ref_all[k + 1] @ lever_arm_b + gps_noise_arr[k + 1]
            buf_gps.append(gps_meas_fg.copy())

        if (k + 1 - last_kf) >= kf_step or gps_meas_fg is not None:
            est_fg = fg.step_keyframe(
                t[last_kf : k + 2],
                imu_acc_fg[last_kf : k + 2],
                imu_gyro_fg[last_kf : k + 2],
                gps_xyz=gps_meas_fg,
                gps_std=gps_std,
                lever_arm_b=lever_arm_b,
            )
            last_kf = k + 1

        e_no = float(np.linalg.norm(p_true_no - p_ref[k + 1]))
        e_fg = float(np.linalg.norm(p_true_fg - p_ref[k + 1]))
        sq_err_no += e_no * e_no
        sq_err_fg += e_fg * e_fg
        if e_no > max_err_no:
            max_err_no = e_no
        if e_fg > max_err_fg:
            max_err_fg = e_fg
        count_pts += 1

        if (k + 1) % emit_stride == 0 or (k + 1) == (n_steps - 1):
            buf_t.append(round(float(t[k + 1]), 3))
            buf_ref.append(p_ref[k + 1])
            buf_no.append(p_true_no.copy())
            buf_fg.append(p_true_fg.copy())

            in_outage_now = any(float(s) <= t[k + 1] <= float(e) for s, e in gps_outages)
            mean_solve_ms = float(np.mean(fg.solve_times_ms)) if fg.solve_times_ms else 0.0
            yield {
                "type": "chunk",
                "t": buf_t,
                "ref": _pack_pts(buf_ref),
                "nofg": _pack_pts(buf_no),
                "fgv2": _pack_pts(buf_fg),
                "gps": _pack_pts(buf_gps),
                "in_outage": in_outage_now,
                "metrics": {
                    "t_now": float(t[k + 1]),
                    "duration_s": float(duration_s),
                    "tracking_rmse_no_fg_m": float(np.sqrt(sq_err_no / count_pts)),
                    "tracking_max_no_fg_m": max_err_no,
                    "tracking_rmse_fg_v2_m": float(np.sqrt(sq_err_fg / count_pts)),
                    "tracking_max_fg_v2_m": max_err_fg,
                    "mean_solve_time_ms": mean_solve_ms,
                },
            }
            buf_t, buf_ref, buf_no, buf_fg, buf_gps = [], [], [], [], []
        elif (k + 1) % 1 == 0:
            pass

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "v2_closed_loop.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "ref_x", "ref_y", "ref_z", "nofg_x", "nofg_y", "nofg_z", "fgv2_x", "fgv2_y", "fgv2_z"])
            writer.writerows(np.column_stack([t, p_ref, p_hist_no, p_hist_fg]).tolist())

    mean_solve_ms = float(np.mean(fg.solve_times_ms)) if fg.solve_times_ms else 0.0
    yield {
        "type": "done",
        "metrics": {
            "t_now": float(duration_s),
            "duration_s": float(duration_s),
            "tracking_rmse_no_fg_m": float(np.sqrt(sq_err_no / count_pts)),
            "tracking_max_no_fg_m": max_err_no,
            "tracking_rmse_fg_v2_m": float(np.sqrt(sq_err_fg / count_pts)),
            "tracking_max_fg_v2_m": max_err_fg,
            "mean_solve_time_ms": mean_solve_ms,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Real-Time Factor-Graph Drone Stabilization")
    parser.add_argument("--mode", choices=["preset", "random_fourier", "custom_equation"], default="preset")
    parser.add_argument("--preset", choices=["spiral_3d", "figure8_3d"], default="spiral_3d")
    parser.add_argument("--duration", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v2_demo"))
    args = parser.parse_args()

    res = simulate_closed_loop_drone(
        mode=args.mode,
        preset_name=args.preset,
        duration_s=args.duration,
        seed=args.seed,
        window_size=args.window_size,
        output_dir=args.output_dir,
    )
    print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
