"""v2 Real-Time Sliding-Window Factor-Graph INS/GPS for Drone Stabilization.

Two parts:

1. ``SlidingWindowFactorGraphV2``: a fixed-lag estimator. It keeps only the most recent
   ``window_size`` keyframes, adds one keyframe per call, and re-solves that small graph
   with a few Gauss-Newton iterations, fast enough to run inside a control loop.
2. ``simulate_closed_loop_drone_stream``: a closed-loop simulation in which two identical
   drones follow the same reference trajectory through the same wind and sensor errors.
   One controller flies on IMU dead reckoning only, the other on the v2 estimate, so the
   difference between the two flights shows what the estimator buys.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, eye, lil_matrix
from scipy.sparse.linalg import spsolve

if __package__ in (None, ""):  # run as `python src/algorithm/realtime_factor_graph_v2.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.algorithm.advanced_factor_graph import (
    MIN_GPS_STD,
    AdvancedFactorGraph3D,
    GpsFactor3D,
    gps_whitened_error_norm,
)
from src.algorithm.imu_preintegration import PreintegratedImu, preintegrate_imu_segment
from src.common.dataset_io import write_table
from src.common.ins3d import GRAVITY_ENU, POS, STATE_DIM, VEL, propagate_imu_step
from src.common.rotations import so3_log
from src.data_generator.advanced_generator import (
    compute_attitude_and_omega,
    reference_trajectory_3d,
    simulate_bias_random_walk,
)

# ---- Simulated sensors, environment and controller ------------------------------------
IMU_HZ, GPS_HZ, KEYFRAME_HZ = 100.0, 2.0, 2.0
ACC_NOISE_STD, GYRO_NOISE_STD = 0.08, 0.008  # white noise [m/s^2], [rad/s]
ACC_BIAS_RW, GYRO_BIAS_RW = 0.005, 0.0005  # bias random walk
ACC_BIAS_INIT_STD, GYRO_BIAS_INIT_STD = 0.15, 0.01  # turn-on bias
WIND_ACCEL_STD = 0.35  # white wind-gust acceleration per IMU tick [m/s^2]
GPS_STD = np.array([1.0, 1.0, 1.8])  # per-axis GPS noise [m]
GPS_OUTLIER_STD = 18.0  # extra error of an outlier fix [m]
LEVER_ARM_B = np.array([0.25, -0.10, 0.15])  # GPS antenna position in the body frame [m]
KP, KD = 2.5, 2.2  # PD gains of the position controller

# ---- Estimator tuning -------------------------------------------------------------------
# Prior on the oldest keyframe of the window, 3 axes per block: p, v, rotation, ba, bg.
WINDOW_PRIOR_STD = np.repeat([0.35, 0.06, 0.015, 0.15, 0.012], 3)
# While the window still starts at keyframe 0, pose and velocity are known almost exactly.
KNOWN_START_STD = [0.01] * 6 + [0.001] * 3
GPS_GATE_SCALE = 4.5  # whitened GPS error (in sigmas) at which the weight drops to 1/2

GN_MAX_ITERATIONS = 3
GN_FD_STEP = 1e-6  # finite-difference step of the numeric Jacobian
GN_DAMPING = 1e-5  # Levenberg-style damping added to J^T J
GN_MIN_STEP_NORM = 1e-6  # stop iterating when the update is smaller than this
GN_BACKTRACK_SCALES = (1.0, 0.5, 0.25, 0.125)
# Smallest wind sigma the command factors accept, so a wind-free run keeps a finite weight.
MIN_WIND_ACCEL_STD = 0.0035


@dataclass(frozen=True)
class NoiseSettings:
    """Standard deviation of every simulated error source; 0 switches a source off.

    The estimator weights its factors with the same values, so it is always tuned to the
    sensors it is given.
    """

    accel_noise_std: float = ACC_NOISE_STD  # accelerometer white noise [m/s^2]
    gyro_noise_std: float = GYRO_NOISE_STD  # gyroscope white noise [rad/s]
    accel_bias_init_std: float = ACC_BIAS_INIT_STD  # accelerometer turn-on bias [m/s^2]
    accel_bias_rw_std: float = ACC_BIAS_RW  # accelerometer bias random walk
    gyro_bias_init_std: float = GYRO_BIAS_INIT_STD  # gyroscope turn-on bias [rad/s]
    gyro_bias_rw_std: float = GYRO_BIAS_RW  # gyroscope bias random walk
    wind_accel_std: float = WIND_ACCEL_STD  # wind-gust acceleration per IMU tick [m/s^2]
    gps_noise_std: np.ndarray = field(default_factory=GPS_STD.copy)  # per-axis GPS noise [m]
    gps_outlier_std: float = GPS_OUTLIER_STD  # extra error of an outlier fix [m]


@dataclass
class _WindowNode:
    kf_id: int
    state: np.ndarray
    gps_xyz: np.ndarray | None = None
    gps_inv_std: np.ndarray | None = None
    lever_arm_b: np.ndarray | None = None


def _numeric_jacobian(
    residual: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    r: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> csr_matrix:
    """Sparse forward-difference Jacobian of ``residual`` at ``x`` (where ``residual(x) == r``).

    A naive Jacobian needs one residual evaluation per variable. Here 30 are enough for any
    window length: every residual row depends on at most two ADJACENT keyframes, and
    adjacent keyframes have opposite parity. Perturbing component c of all even keyframes
    at once (or of all odd ones) therefore changes each row through one variable only, so
    the finite difference of that row is exactly the derivative with respect to it.

    ``trial[c::30]`` selects component ``c % 15`` of every second keyframe, starting from
    keyframe ``c // 15``; entry (row, col) of the Jacobian is read from run ``col % 30``.
    ``rows`` and ``cols`` list the structurally non-zero entries of the Jacobian.
    """
    width = 2 * STATE_DIM
    diff = np.empty((width, len(r)))
    for c in range(width):
        trial = x.copy()
        trial[c::width] += GN_FD_STEP
        diff[c] = (residual(trial) - r) / GN_FD_STEP
    return csr_matrix((diff[cols % width, rows], (rows, cols)), shape=(len(r), len(x)))


def _gauss_newton(
    residual: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    pattern: lil_matrix,
    max_iterations: int = GN_MAX_ITERATIONS,
) -> np.ndarray:
    """Minimise ``|residual(x)|^2`` with at most ``max_iterations`` damped Gauss-Newton steps.

    Each iteration solves (J^T J + damping I) step = -J^T r and then tries the full step,
    halving it up to three times until the residual norm decreases. The loop stops early
    when the step is negligible or when no tried step length improves the solution.
    """
    rows, cols = pattern.nonzero()
    x = x0
    for _ in range(max_iterations):
        r = residual(x)
        jac = _numeric_jacobian(residual, x, r, rows, cols)
        step = spsolve(jac.T @ jac + GN_DAMPING * eye(x.size), -jac.T @ r)
        if np.linalg.norm(step) < GN_MIN_STEP_NORM:
            break
        for scale in GN_BACKTRACK_SCALES:
            candidate = x + scale * step
            if np.linalg.norm(residual(candidate)) < np.linalg.norm(r):
                x = candidate
                break
        else:
            break
    return x


class SlidingWindowFactorGraphV2:
    """Fixed-lag (sliding-window) 3D Factor Graph for real-time drone estimation."""

    def __init__(
        self,
        init_state: np.ndarray,
        window_size: int = 16,
        acc_noise_std: float = ACC_NOISE_STD,
        gyro_noise_std: float = GYRO_NOISE_STD,
        acc_bias_rw: float = ACC_BIAS_RW,
        gyro_bias_rw: float = GYRO_BIAS_RW,
        wind_accel_std: float = WIND_ACCEL_STD,
        gps_gate_scale: float = GPS_GATE_SCALE,
        max_iterations: int = GN_MAX_ITERATIONS,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        if gps_gate_scale <= 0:
            raise ValueError("gps_gate_scale must be > 0")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.window_size = window_size
        self.wind_accel_std = max(wind_accel_std, MIN_WIND_ACCEL_STD)
        self.gps_gate_scale = gps_gate_scale
        self.max_iterations = max_iterations
        self.acc_noise_std = acc_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.acc_bias_rw = acc_bias_rw
        self.gyro_bias_rw = gyro_bias_rw
        self.prior_std = WINDOW_PRIOR_STD.copy()

        # Keyframes in the window, and for each pair of neighbours the IMU factor and the
        # commanded velocity change between them (imus[i] and commands[i] link nodes i, i+1).
        self.nodes: deque[_WindowNode] = deque([_WindowNode(kf_id=0, state=init_state.copy())])
        self.imus: deque[PreintegratedImu] = deque()
        self.commands: deque[np.ndarray | None] = deque()
        # State the prior pulls the oldest keyframe towards.
        self.anchor = init_state.copy()
        self.solve_times_ms: list[float] = []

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
        """Add one new IMU-preintegrated keyframe (+ optional GPS) and solve sliding window.

        ``t_seg``, ``acc_seg`` and ``gyro_seg`` hold the IMU samples since the previous
        keyframe (the last row only provides the end time). ``command_dv`` is the velocity
        change the controller commanded over the segment. Returns the new latest state.
        """
        t_start = time.perf_counter()

        segment = preintegrate_imu_segment(
            t_seg,
            acc_seg,
            gyro_seg,
            k_start=0,
            k_end=len(t_seg) - 1,
            kf_i=0,
            kf_j=1,
            acc_noise_std=self.acc_noise_std,
            gyro_noise_std=self.gyro_noise_std,
            acc_bias_rw=self.acc_bias_rw,
            gyro_bias_rw=self.gyro_bias_rw,
        )
        # Initial guess for the new keyframe: propagate the latest state through the segment.
        previous = self.nodes[-1]
        self.nodes.append(
            _WindowNode(
                kf_id=previous.kf_id + 1,
                state=segment.predict(previous.state.copy()),
                gps_xyz=None if gps_xyz is None else gps_xyz.copy(),
                gps_inv_std=None if gps_std is None else 1.0 / gps_std,
                lever_arm_b=np.zeros(3) if lever_arm_b is None else lever_arm_b.copy(),
            )
        )
        self.imus.append(segment)
        self.commands.append(command_dv)
        self._drop_old_keyframes()

        graph = self._build_window_graph()
        residual, pattern = self._add_command_factors(graph)
        init_win = np.stack([n.state for n in self.nodes], axis=0)
        solved_win = _gauss_newton(
            residual, init_win.ravel(), pattern, self.max_iterations
        ).reshape(init_win.shape)
        for node, state in zip(self.nodes, solved_win):
            node.state = state

        self.solve_times_ms.append((time.perf_counter() - t_start) * 1000.0)
        return self.nodes[-1].state.copy()

    def _drop_old_keyframes(self) -> None:
        """Slide the window; the new oldest keyframe's current estimate becomes the anchor."""
        # Transfer a fixed approximate prior only when the window slides.
        while len(self.nodes) > self.window_size:
            self.nodes.popleft()
            self.imus.popleft()
            self.commands.popleft()
            self.anchor = self.nodes[0].state.copy()

    def _build_window_graph(self) -> AdvancedFactorGraph3D:
        """Local factor graph over the window: prior on the oldest node, IMU and GPS factors."""
        graph = AdvancedFactorGraph3D(len(self.nodes))

        std = self.prior_std.copy()
        if self.nodes[0].kf_id == 0:
            # Simulator starts with known pose and velocity, unknown biases.
            std[: len(KNOWN_START_STD)] = KNOWN_START_STD
        graph.set_prior(self.anchor, std)

        for idx, imu_factor in enumerate(self.imus):
            graph.add_imu_factor(replace(imu_factor, i=idx, j=idx + 1))

        for idx, n in enumerate(self.nodes):
            if n.gps_xyz is not None and n.gps_inv_std is not None and n.lever_arm_b is not None:
                # Robust gate: a fix far from the current estimate gets almost no weight.
                r_norm = gps_whitened_error_norm(n.state, n.gps_xyz, n.lever_arm_b, n.gps_inv_std)
                graph.add_gps_factor(
                    GpsFactor3D(
                        kf_idx=idx,
                        gps_xyz=n.gps_xyz,
                        lever_arm_b=n.lever_arm_b,
                        inv_std=n.gps_inv_std,
                        weight=1.0 / (1.0 + (r_norm / self.gps_gate_scale) ** 4),
                    )
                )
        return graph

    def _add_command_factors(
        self, graph: AdvancedFactorGraph3D
    ) -> tuple[Callable[[np.ndarray], np.ndarray], lil_matrix]:
        """Extend the graph's residual and sparsity pattern with control-command factors.

        The controller supplies commanded acceleration, never actual wind. Between two
        keyframes the velocity must therefore change by the commanded amount, up to the
        accumulated wind gusts:

            e = (v_{i+1} - v_i - command_dv_i) / sigma_i

        White gusts accumulate as sqrt(N) * dt in delta velocity, which for N = dt_ij * IMU_HZ
        samples gives sigma_i = wind_accel_std * sqrt(dt_ij / IMU_HZ).
        """
        cache = graph.build_cache()
        edges = np.array([i for i, dv in enumerate(self.commands) if dv is not None], dtype=int)
        targets = np.array([self.commands[i] for i in edges])
        sigma = np.array(
            [self.wind_accel_std * np.sqrt(self.imus[i].dt_ij / IMU_HZ) for i in edges]
        )

        def residual(x: np.ndarray) -> np.ndarray:
            base = graph.residual(x, cache)
            if not edges.size:
                return base
            v = x.reshape(-1, STATE_DIM)[:, VEL]
            command_err = (v[edges + 1] - v[edges] - targets) / sigma[:, None]
            return np.concatenate([base, command_err.ravel()])

        # Three extra rows per command factor, touching the velocity of both keyframes.
        pattern = graph.sparsity_pattern()
        first_row = pattern.shape[0]
        pattern.resize((first_row + 3 * len(edges), len(self.nodes) * STATE_DIM))
        for j, i in enumerate(edges):
            row = first_row + 3 * j
            for node_idx in (i, i + 1):
                col = node_idx * STATE_DIM + VEL.start
                pattern[row : row + 3, col : col + 3] = 1
        return residual, pattern


# --------------------------------------------------------------------------------------
# Closed-loop simulation
# --------------------------------------------------------------------------------------
class _Reference(NamedTuple):
    """Trajectory the drones are asked to follow, sampled at the IMU rate."""

    pos: np.ndarray  # (N, 3)
    vel: np.ndarray  # (N, 3)
    acc: np.ndarray  # (N, 3)
    r_wb: np.ndarray  # (N, 3, 3) reference attitude, body -> world
    omega_b: np.ndarray  # (N, 3) reference body angular velocity


class _Disturbances(NamedTuple):
    """Random errors, drawn once so that both drones experience exactly the same ones."""

    acc_bias: np.ndarray  # (N, 3)
    gyro_bias: np.ndarray  # (N, 3)
    acc_noise: np.ndarray  # (N, 3)
    gyro_noise: np.ndarray  # (N, 3)
    wind: np.ndarray  # (N, 3) wind-gust acceleration
    gps_noise: np.ndarray  # (N, 3) GPS error, including outliers
    gps_valid: np.ndarray  # (N,) True where a GPS fix is available


@dataclass
class _Drone:
    """One simulated drone: its true motion, the estimate its controller uses, and statistics."""

    pos: np.ndarray  # true position
    vel: np.ndarray  # true velocity
    estimate: np.ndarray  # 15-dim state the controller believes
    path: np.ndarray  # (N, 3) true position at every step
    sq_err_sum: float = 0.0  # sum of squared distances to the reference
    max_err: float = 0.0  # largest distance to the reference

    def tracking_rmse(self, n_points: int) -> float:
        return float(np.sqrt(self.sq_err_sum / n_points))


def _in_outage(time_s: float, gps_outages: list[list[float]]) -> bool:
    return any(float(start) <= time_s <= float(end) for start, end in gps_outages)


def _draw_disturbances(
    rng: np.random.Generator,
    t: np.ndarray,
    gps_outages: list[list[float]],
    gps_outlier_prob: float,
    noise: NoiseSettings,
) -> _Disturbances:
    """Draw every random quantity of a run. The order of the draws defines the run."""
    n_steps = len(t)
    dt = 1.0 / IMU_HZ
    acc_bias = simulate_bias_random_walk(
        rng, n_steps, dt, noise.accel_bias_init_std, noise.accel_bias_rw_std
    )
    gyro_bias = simulate_bias_random_walk(
        rng, n_steps, dt, noise.gyro_bias_init_std, noise.gyro_bias_rw_std
    )
    acc_noise = rng.normal(0.0, noise.accel_noise_std, size=(n_steps, 3))
    gyro_noise = rng.normal(0.0, noise.gyro_noise_std, size=(n_steps, 3))
    wind = rng.normal(0.0, noise.wind_accel_std, size=(n_steps, 3))

    gps_step = int(round(IMU_HZ / GPS_HZ))
    gps_valid = np.zeros(n_steps, dtype=bool)
    gps_noise = rng.normal(0.0, noise.gps_noise_std, size=(n_steps, 3))
    for k in range(0, n_steps, gps_step):
        if not _in_outage(t[k], gps_outages):
            gps_valid[k] = True
            if rng.random() < gps_outlier_prob:
                gps_noise[k] += rng.normal(0.0, noise.gps_outlier_std, size=3)
    return _Disturbances(acc_bias, gyro_bias, acc_noise, gyro_noise, wind, gps_noise, gps_valid)


def _fly_one_tick(
    drone: _Drone, k: int, ref: _Reference, dist: _Disturbances, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance one drone from step k to k + 1; returns ``(a_cmd, acc_meas, gyro_meas)``.

    The PD controller computes an acceleration command from the drone's own state
    ESTIMATE. The true drone accelerates by that command plus wind. The IMU measures the
    true motion with bias and noise, and the estimate is propagated with that measurement.
    """
    a_cmd = (
        ref.acc[k]
        + KP * (ref.pos[k] - drone.estimate[POS])
        + KD * (ref.vel[k] - drone.estimate[VEL])
    )
    a_act = a_cmd + dist.wind[k]
    acc_meas = ref.r_wb[k].T @ (a_act - GRAVITY_ENU) + dist.acc_bias[k] + dist.acc_noise[k]
    gyro_meas = ref.omega_b[k] + dist.gyro_bias[k] + dist.gyro_noise[k]

    drone.pos = drone.pos + drone.vel * dt + 0.5 * a_act * (dt**2)
    drone.vel = drone.vel + a_act * dt
    drone.path[k + 1] = drone.pos
    drone.estimate = propagate_imu_step(drone.estimate, acc_meas, gyro_meas, dt)

    err = float(np.linalg.norm(drone.pos - ref.pos[k + 1]))
    drone.sq_err_sum += err * err
    if err > drone.max_err:
        drone.max_err = err
    return a_cmd, acc_meas, gyro_meas


def pack_xyz(points, decimals: int = 3) -> dict[str, list[float]]:
    """Split 3D points into JSON-friendly x/y/z lists, rounded (to millimetres by default)."""
    if len(points) == 0:
        return {"x": [], "y": [], "z": []}
    a = np.asarray(points, dtype=float)
    return {
        "x": a[:, 0].round(decimals).tolist(),
        "y": a[:, 1].round(decimals).tolist(),
        "z": a[:, 2].round(decimals).tolist(),
    }


def pack_series(times, points, decimals: int = 3) -> dict[str, list[float]]:
    """A sampled 3-axis signal as JSON-friendly ``t``/``x``/``y``/``z`` lists."""
    t = np.asarray(times, dtype=float).round(3).tolist()
    return {"t": t, **pack_xyz(points, decimals)}


def _drone_state(drone: _Drone) -> dict[str, list[float]]:
    """A drone's current true position [m] and velocity [m/s], rounded for display."""
    return {"pos": drone.pos.round(3).tolist(), "vel": drone.vel.round(3).tolist()}


class _ChunkBuffer:
    """Samples collected since the last streamed chunk."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.t: list[float] = []
        self.ref: list[np.ndarray] = []
        self.nofg: list[np.ndarray] = []
        self.fgv2: list[np.ndarray] = []
        self.gps: list[np.ndarray] = []
        self.gps_t: list[float] = []
        self.imu_t: list[float] = []
        self.acc: list[np.ndarray] = []
        self.gyro: list[np.ndarray] = []

    def add_gps(self, time_s: float, fix: np.ndarray) -> None:
        self.gps_t.append(round(float(time_s), 3))
        self.gps.append(fix)

    def add_imu(self, time_s: float, acc: np.ndarray, gyro: np.ndarray) -> None:
        self.imu_t.append(float(time_s))
        self.acc.append(acc)
        self.gyro.append(gyro)

    def add_sample(self, time_s: float, ref: np.ndarray, nofg: np.ndarray, fgv2: np.ndarray) -> None:
        self.t.append(round(float(time_s), 3))
        self.ref.append(ref)
        self.nofg.append(nofg.copy())
        self.fgv2.append(fgv2.copy())

    def flush(self) -> dict[str, object]:
        """Return the buffered samples in the chunk format and start a new, empty buffer."""
        packed = {
            "t": self.t,
            "ref": pack_xyz(self.ref),
            "nofg": pack_xyz(self.nofg),
            "fgv2": pack_xyz(self.fgv2),
            "gps": pack_xyz(self.gps),
            # Raw sensor waveforms: every IMU sample of the fused drone, and the GPS fix times.
            "signals": {
                "acc": pack_series(self.imu_t, self.acc),
                "gyro": pack_series(self.imu_t, self.gyro, decimals=4),
                "gps_t": self.gps_t,
            },
        }
        self.clear()
        return packed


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
    noise: NoiseSettings | None = None,
    keyframe_hz: float = KEYFRAME_HZ,
    gps_gate_scale: float = GPS_GATE_SCALE,
    gn_max_iterations: int = GN_MAX_ITERATIONS,
) -> dict[str, object]:
    """Consume the same simulation as the web stream, keeping full precision."""
    events = simulate_closed_loop_drone_stream(
        mode, preset_name, x_expr, y_expr, z_expr, duration_s, seed,
        gps_outages, gps_outlier_prob, window_size, output_dir=output_dir,
        noise=noise, keyframe_hz=keyframe_hz, gps_gate_scale=gps_gate_scale,
        gn_max_iterations=gn_max_iterations,
    )
    # Drain the generator; its return value travels in the StopIteration exception.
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
    noise: NoiseSettings | None = None,
    keyframe_hz: float = KEYFRAME_HZ,
    gps_gate_scale: float = GPS_GATE_SCALE,
    gn_max_iterations: int = GN_MAX_ITERATIONS,
) -> Iterator[dict[str, object]]:
    """Generator that steps both IMU-only and FG-v2 flights in lockstep and yields chunks.

    Yields ``{"type": "chunk", ...}`` events every ``emit_stride`` IMU ticks (positions
    rounded for plotting, the latest position and velocity of both drones under ``state``,
    the fused drone's raw IMU samples and GPS fix times under ``signals``, running metrics),
    then one ``{"type": "done", ...}`` event, and
    finally returns the full-precision trajectories as the generator's return value.

    ``noise`` sets the simulated error sources (and the sigmas the estimator assumes);
    ``window_size``, ``keyframe_hz``, ``gps_gate_scale`` and ``gn_max_iterations`` tune the
    sliding-window factor graph.
    """
    if gps_outages is None:
        gps_outages = [[8.0, 13.0]]
    if noise is None:
        noise = NoiseSettings()
    if keyframe_hz <= 0:
        raise ValueError("keyframe_hz must be > 0")

    rng = np.random.default_rng(seed)
    dt = 1.0 / IMU_HZ
    n_steps = int(round(duration_s * IMU_HZ)) + 1
    t = np.linspace(0.0, duration_s, n_steps)

    # Any mode other than the two named ones is treated as a custom equation.
    trajectory_mode = mode if mode in ("preset", "random_fourier") else "custom_equation"
    p_ref, v_ref, a_ref, _ = reference_trajectory_3d(
        trajectory_mode, t, preset_name, seed, x_expr, y_expr, z_expr
    )
    _, r_ref, omega_ref = compute_attitude_and_omega(t, v_ref, a_ref)
    ref = _Reference(p_ref, v_ref, a_ref, r_ref, omega_ref)
    dist = _draw_disturbances(rng, t, gps_outages, gps_outlier_prob, noise)

    def gps_fix(k: int, true_pos: np.ndarray) -> np.ndarray:
        """GPS measurement at step k: antenna position plus noise."""
        return true_pos + ref.r_wb[k] @ LEVER_ARM_B + dist.gps_noise[k]

    # Both drones start on the reference with a perfect estimate and zero bias guess.
    def new_drone() -> _Drone:
        path = np.zeros((n_steps, 3), dtype=float)
        path[0] = ref.pos[0]
        estimate = np.concatenate([ref.pos[0], ref.vel[0], so3_log(ref.r_wb[0]), np.zeros(6)])
        return _Drone(pos=ref.pos[0].copy(), vel=ref.vel[0].copy(), estimate=estimate, path=path)

    # Keep the "nofg" keys in the output for existing web and CSV consumers: they hold the
    # IMU-only flight.
    imu_only = new_drone()
    fused = new_drone()
    estimator = SlidingWindowFactorGraphV2(
        fused.estimate,
        window_size=window_size,
        acc_noise_std=noise.accel_noise_std,
        gyro_noise_std=noise.gyro_noise_std,
        acc_bias_rw=noise.accel_bias_rw_std,
        gyro_bias_rw=noise.gyro_bias_rw_std,
        wind_accel_std=noise.wind_accel_std,
        gps_gate_scale=gps_gate_scale,
        max_iterations=gn_max_iterations,
    )
    gps_factor_std = np.maximum(noise.gps_noise_std, MIN_GPS_STD)
    # IMU samples of the fused drone, kept so each keyframe can preintegrate its segment.
    imu_acc_log = np.zeros((n_steps, 3), dtype=float)
    imu_gyro_log = np.zeros((n_steps, 3), dtype=float)
    kf_step = max(1, int(round(IMU_HZ / keyframe_hz)))
    last_kf = 0
    command_dv = np.zeros(3)  # commanded velocity change since the last keyframe
    n_points = 1  # trajectory points included in the tracking statistics

    def metrics(t_now: float) -> dict[str, float]:
        solve_times = estimator.solve_times_ms
        return {
            "t_now": float(t_now),
            "duration_s": float(duration_s),
            "tracking_rmse_no_fg_m": imu_only.tracking_rmse(n_points),
            "tracking_max_no_fg_m": imu_only.max_err,
            "tracking_rmse_fg_v2_m": fused.tracking_rmse(n_points),
            "tracking_max_fg_v2_m": fused.max_err,
            "mean_solve_time_ms": float(np.mean(solve_times)) if solve_times else 0.0,
        }

    buffer = _ChunkBuffer()
    buffer.add_sample(t[0], ref.pos[0], imu_only.pos, fused.pos)
    if dist.gps_valid[0]:
        buffer.add_gps(t[0], gps_fix(0, fused.pos))

    for k in range(n_steps - 1):
        _fly_one_tick(imu_only, k, ref, dist, dt)

        a_cmd, imu_acc_log[k], imu_gyro_log[k] = _fly_one_tick(fused, k, ref, dist, dt)
        command_dv += a_cmd * dt
        buffer.add_imu(t[k], imu_acc_log[k], imu_gyro_log[k])

        gps_meas = None
        if dist.gps_valid[k + 1]:
            gps_meas = gps_fix(k + 1, fused.pos)
            buffer.add_gps(t[k + 1], gps_meas.copy())

        # New keyframe at the keyframe rate, and whenever a GPS fix arrives.
        if (k + 1 - last_kf) >= kf_step or gps_meas is not None:
            fused.estimate = estimator.step_keyframe(
                t[last_kf : k + 2],
                imu_acc_log[last_kf : k + 2],
                imu_gyro_log[last_kf : k + 2],
                gps_xyz=gps_meas,
                gps_std=gps_factor_std,
                lever_arm_b=LEVER_ARM_B,
                command_dv=command_dv,
            )
            command_dv = np.zeros(3)
            last_kf = k + 1

        n_points += 1

        if (k + 1) % emit_stride == 0 or (k + 1) == (n_steps - 1):
            buffer.add_sample(t[k + 1], ref.pos[k + 1], imu_only.pos, fused.pos)
            yield {
                "type": "chunk",
                **buffer.flush(),
                "in_outage": _in_outage(t[k + 1], gps_outages),
                "state": {"nofg": _drone_state(imu_only), "fgv2": _drone_state(fused)},
                "metrics": metrics(t[k + 1]),
            }

    gps = fused.path[dist.gps_valid] + ref.r_wb[dist.gps_valid] @ LEVER_ARM_B + dist.gps_noise[dist.gps_valid]
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(output_dir / "v2_gps.csv", np.column_stack([t[dist.gps_valid], gps]),
                   delimiter=",", header="t,x,y,z", comments="")
        write_table(
            output_dir / "v2_closed_loop.csv",
            ["t", "ref_x", "ref_y", "ref_z", "nofg_x", "nofg_y", "nofg_z", "fgv2_x", "fgv2_y", "fgv2_z"],
            np.column_stack([t, ref.pos, imu_only.path, fused.path]),
        )

    final = {"type": "done", "metrics": metrics(duration_s)}
    yield final
    return dict(t=t, p_ref=ref.pos, p_no_fg=imu_only.path, p_fg_v2=fused.path,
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
