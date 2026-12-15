"""3D strapdown INS: state layout, gravity, and IMU mechanization (open-loop integration).

The navigation state is a flat vector of 15 numbers:

    index   0:3     3:6     6:9             9:12            12:15
    field   p       v       phi             b_a             b_g
            position velocity rotation vector accel bias     gyro bias

Position and velocity are expressed in the ENU world frame. ``Exp(phi) = R_wb`` rotates
body-frame vectors into the world frame. The slices below name each block so that code can
write ``state[POS]`` instead of ``state[0:3]``.
"""

from __future__ import annotations

import numpy as np

from src.common.rotations import rpy_to_rotvec, so3_exp, so3_log

GRAVITY_ENU = np.array([0.0, 0.0, -9.81], dtype=float)  # m/s^2, world frame (z up)

STATE_DIM = 15
POS = slice(0, 3)
VEL = slice(3, 6)
ROT = slice(6, 9)
BIAS_ACC = slice(9, 12)
BIAS_GYRO = slice(12, 15)


def initial_state_from_ground_truth(gt_row: np.ndarray) -> np.ndarray:
    """Build the 15-dim start state from one ``ground_truth.csv`` row of a 3D dataset.

    The row layout is ``t, x, y, z, vx, vy, vz, roll, pitch, yaw, ...``. Position, velocity
    and attitude are taken from the row; both biases start at zero (they are unknown).
    """
    rotvec = rpy_to_rotvec(roll=gt_row[7], pitch=gt_row[8], yaw=gt_row[9])
    return np.concatenate([gt_row[1:4], gt_row[4:7], rotvec, np.zeros(6)])


def propagate_imu_step(
    state: np.ndarray, acc_meas: np.ndarray, gyro_meas: np.ndarray, dt: float
) -> np.ndarray:
    """Advance the state by one IMU sample (biases are kept constant).

        a_w    = R_wb (acc_meas - b_a) + g
        p_next = p + v dt + 1/2 a_w dt^2
        v_next = v + a_w dt
        R_next = R_wb Exp((gyro_meas - b_g) dt)
    """
    r_wb = so3_exp(state[ROT])
    a_w = r_wb @ (acc_meas - state[BIAS_ACC]) + GRAVITY_ENU
    r_next = r_wb @ so3_exp((gyro_meas - state[BIAS_GYRO]) * dt)

    out = state.copy()
    out[POS] = state[POS] + state[VEL] * dt + 0.5 * a_w * (dt**2)
    out[VEL] = state[VEL] + a_w * dt
    out[ROT] = so3_log(r_next)
    return out


def imu_dead_reckoning_3d(
    t_imu: np.ndarray,
    imu_acc: np.ndarray,
    imu_gyro: np.ndarray,
    init_state: np.ndarray,
) -> np.ndarray:
    """Integrate the IMU open-loop from ``init_state``; returns one state per IMU sample (N, 15)."""
    n = len(t_imu)
    states = np.zeros((n, STATE_DIM), dtype=float)
    states[0] = init_state
    for k in range(n - 1):
        dt = float(t_imu[k + 1] - t_imu[k])
        states[k + 1] = propagate_imu_step(states[k], imu_acc[k], imu_gyro[k], dt)
    return states
