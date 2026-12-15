"""Planar (2D) strapdown INS: state layout, motion model, and IMU dead reckoning.

The state is ``[px, py, vx, vy, theta]``: position and velocity in the world frame and the
heading angle. The IMU measures body-frame acceleration ``a_b`` and yaw rate ``omega``.
"""

from __future__ import annotations

import numpy as np

from src.common.rotations import wrap_angle

STATE_DIM = 5  # [px, py, vx, vy, theta]
THETA = 4  # index of the heading angle inside a state


def predict_next_state(
    state: np.ndarray, acc_b: np.ndarray, omega: float, dt: float
) -> np.ndarray:
    """Propagate one state by one IMU sample.

        a_w        = R(theta) a_b                (body -> world rotation)
        p_next     = p + v dt + 1/2 a_w dt^2
        v_next     = v + a_w dt
        theta_next = theta + omega dt            (NOT wrapped to [-pi, pi) here)
    """
    px, py, vx, vy, theta = state
    c, s = np.cos(theta), np.sin(theta)
    ax_w = c * acc_b[0] - s * acc_b[1]
    ay_w = s * acc_b[0] + c * acc_b[1]
    return np.array(
        [
            px + vx * dt + 0.5 * ax_w * (dt**2),
            py + vy * dt + 0.5 * ay_w * (dt**2),
            vx + ax_w * dt,
            vy + ay_w * dt,
            theta + omega * dt,
        ]
    )


def imu_dead_reckoning(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    init_state: np.ndarray,
) -> np.ndarray:
    """Integrate the IMU open-loop from ``init_state``; returns one state per IMU sample (N, 5)."""
    n = len(t_imu)
    states = np.zeros((n, STATE_DIM), dtype=float)
    states[0] = init_state
    for k in range(n - 1):
        dt = float(t_imu[k + 1] - t_imu[k])
        states[k + 1] = predict_next_state(states[k], imu_acc[k], imu_gyro[k], dt)
        states[k + 1, THETA] = wrap_angle(states[k + 1, THETA])
    return states
