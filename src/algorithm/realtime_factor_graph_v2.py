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
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve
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
            [0.35, 0.35, 0.35, 0.06, 0.06, 0.06, 0.015, 0.015, 0.015, 0.15, 0.15, 0.15, 0.012, 0.012, 0.012]
        )
        self.solve_times_ms: list[float] = []
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self.anchor = init_state.copy()
        self.commands = deque()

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
        command_dv: np.ndarray | None = None,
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

        self.commands.append(command_dv)
        # Transfer a fixed approximate prior only when the window slides.
        while len(self.nodes) > self.window_size:
            self.nodes.popleft()
            self.imus.popleft()
            self.commands.popleft()
            self.anchor = self.nodes[0].state.copy()

        # Build local factor graph over the sliding window
        n_win = len(self.nodes)
        graph = AdvancedFactorGraph3D(n_win)
        std = self.prior_std.copy()
        if self.nodes[0].kf_id == 0:
            # Simulator starts with known pose and velocity, unknown biases.
            std[:9] = [0.01] * 6 + [0.001] * 3
        graph.set_prior(self.anchor, std)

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
                w = 1.0 / (1.0 + (r_norm / 4.5) ** 4)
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
        # The controller supplies commanded acceleration, never actual wind.
        # White gusts accumulate as sqrt(N) * dt in delta velocity.
        edges = np.array([i for i, dv in enumerate(self.commands) if dv is not None], dtype=int)
        targets = np.array([self.commands[i] for i in edges])
        sigma = np.array([0.35 * np.sqrt(self.imus[i].dt_ij / 100) for i in edges])

        def residual(x):
            base = graph._residual_vec(x, cache)
            if not edges.size:
                return base
            v = x.reshape(-1, STATE_DIM)[:, 3:6]
            return np.r_[base, ((v[edges+1] - v[edges] - targets) / sigma[:, None]).ravel()]

        # Adjacent nodes have opposite parity. Each residual depends on at
        # most one node of each parity, so 30 perturbations cover any window.
        pattern = graph._sparsity_pattern()
        start = pattern.shape[0]
        pattern.resize((start + 3 * len(edges), init_win.size))
        for j, i in enumerate(edges):
            for offset in (i, i+1):
                c = offset * STATE_DIM + 3
                pattern[start+3*j:start+3*j+3, c:c+3] = 1
        rows, cols = pattern.nonzero()
        width = 2 * STATE_DIM
        x = init_win.ravel()
        for _ in range(3):
            r = residual(x)
            diff = np.empty((width, len(r)))
            for c in range(width):
                trial = x.copy()
                trial[c::width] += 1e-6
                diff[c] = (residual(trial) - r) / 1e-6
            jac = csr_matrix((diff[cols % width, rows], (rows, cols)), shape=pattern.shape)
            step = spsolve(jac.T @ jac + 1e-5 * eye(x.size), -jac.T @ r)
            if np.linalg.norm(step) < 1e-6:
                break
            for scale in (1., .5, .25, .125):
                candidate = x + scale * step
                if np.linalg.norm(residual(candidate)) < np.linalg.norm(r):
                    x = candidate
                    break
            else:
                break
        solved_win = x.reshape(n_win, STATE_DIM)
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
    """Consume the same simulation as the web stream, keeping full precision."""
    events = simulate_closed_loop_drone_stream(
        mode, preset_name, x_expr, y_expr, z_expr, duration_s, seed,
        gps_outages, gps_outlier_prob, window_size, output_dir=output_dir,
    )
    while True:
        try:
            next(events)
        except StopIteration as done:
            return done.value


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
    """Generator that steps both IMU-only and FG-v2 flights in lockstep and yields chunks."""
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
    command_dv = np.zeros(3)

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

        # IMU-only feedback. Keep nofg keys for existing web and CSV consumers.
        a_cmd_no = a_ref[k] + kp * (p_ref[k] - est_no[0:3]) + kd * (v_ref[k] - est_no[3:6])
        a_act_no = a_cmd_no + wind_w[k]
        acc_m_no = r_wb.T @ (a_act_no - GRAVITY_ENU) + b_a[k] + acc_noise[k]
        gyro_m_no = omega_ref_all[k] + b_g[k] + gyro_noise[k]
        p_true_no = p_true_no + v_true_no * dt + 0.5 * a_act_no * (dt**2)
        v_true_no = v_true_no + a_act_no * dt
        p_hist_no[k + 1] = p_true_no
        est_no = _propagate_imu_step(est_no, acc_m_no, gyro_m_no, dt)

        # --- Step FG-v2 ---
        a_cmd_fg = a_ref[k] + kp * (p_ref[k] - est_fg[0:3]) + kd * (v_ref[k] - est_fg[3:6])
        command_dv += a_cmd_fg * dt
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
                command_dv=command_dv,
            )
            command_dv = np.zeros(3)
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

    gps = p_hist_fg[gps_valid] + r_ref_all[gps_valid] @ lever_arm_b + gps_noise_arr[gps_valid]
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(output_dir / "v2_gps.csv", np.column_stack([t[gps_valid], gps]),
                   delimiter=",", header="t,x,y,z", comments="")
        with (output_dir / "v2_closed_loop.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "ref_x", "ref_y", "ref_z", "nofg_x", "nofg_y", "nofg_z", "fgv2_x", "fgv2_y", "fgv2_z"])
            writer.writerows(np.column_stack([t, p_ref, p_hist_no, p_hist_fg]).tolist())

    mean_solve_ms = float(np.mean(fg.solve_times_ms)) if fg.solve_times_ms else 0.0
    final = {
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


    yield final
    return dict(t=t, p_ref=p_ref, p_no_fg=p_hist_no, p_fg_v2=p_hist_fg,
                p_gps=gps, metrics=final["metrics"])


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
