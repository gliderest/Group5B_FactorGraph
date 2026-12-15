"""IMU preintegration between two keyframes (Forster et al., "On-Manifold Preintegration").

Instead of one graph node per IMU sample, all samples between keyframes i and j are folded
into a single relative-motion measurement that does not depend on the state at i:

    delta_R = prod_k Exp(w_k dt)                      rotation   i -> j
    delta_v = sum_k  delta_R_k a_k dt                 velocity change in the frame of i
    delta_p = sum_k  (delta_v_k dt + 1/2 delta_R_k a_k dt^2)

The sums use the raw measurements (zero bias). Jacobians with respect to the accelerometer
bias b_a and gyroscope bias b_g allow a first-order correction when the bias estimate
changes, so the samples never have to be integrated again:

    delta_R(b_g)      ~= delta_R Exp(J_r_bg b_g)
    delta_v(b_a, b_g) ~= delta_v + J_v_ba b_a + J_v_bg b_g
    delta_p(b_a, b_g) ~= delta_p + J_p_ba b_a + J_p_bg b_g
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.common.ins3d import BIAS_ACC, BIAS_GYRO, GRAVITY_ENU, POS, ROT, VEL
from src.common.rotations import skew, so3_exp, so3_log


@dataclass
class PreintegratedImu:
    """Relative motion measured by the IMU between keyframes ``i`` and ``j``."""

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

    def bias_corrected(
        self, ba: np.ndarray, bg: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(delta_r, delta_v, delta_p)`` corrected to first order for biases ba, bg."""
        delta_r = self.delta_r @ so3_exp(self.j_r_bg @ bg)
        delta_v = self.delta_v + self.j_v_ba @ ba + self.j_v_bg @ bg
        delta_p = self.delta_p + self.j_p_ba @ ba + self.j_p_bg @ bg
        return delta_r, delta_v, delta_p

    def predict(self, state_i: np.ndarray) -> np.ndarray:
        """Predict the 15-dim state at keyframe j from the state at keyframe i.

            p_j = p_i + v_i dt + 1/2 g dt^2 + R_i delta_p
            v_j = v_i + g dt + R_i delta_v
            R_j = R_i delta_R                    (biases are carried over unchanged)
        """
        ba, bg = state_i[BIAS_ACC], state_i[BIAS_GYRO]
        delta_r, delta_v, delta_p = self.bias_corrected(ba, bg)
        r_i = so3_exp(state_i[ROT])
        dt = self.dt_ij
        p_j = state_i[POS] + state_i[VEL] * dt + 0.5 * GRAVITY_ENU * (dt**2) + r_i @ delta_p
        v_j = state_i[VEL] + GRAVITY_ENU * dt + r_i @ delta_v
        r_j = so3_log(r_i @ delta_r)
        return np.concatenate([p_j, v_j, r_j, ba, bg])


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
    """Preintegrate IMU samples ``k_start .. k_end - 1`` (with zero nominal bias).

    ``kf_i`` and ``kf_j`` are the graph indices of the two keyframes the factor connects.
    The noise parameters set the weight (inverse standard deviation) of the factor.
    """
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

        d_r_step = so3_exp(w * dt)
        jr_approx = np.eye(3) - 0.5 * skew(w * dt)  # right Jacobian of SO(3), first order
        a_skew = skew(a)

        # Every update below uses the values from before this sample, so the order matters:
        # position terms first, then velocity, then rotation.
        j_p_ba = j_p_ba + j_v_ba * dt - 0.5 * delta_r * (dt**2)
        j_p_bg = j_p_bg + j_v_bg * dt - 0.5 * delta_r @ a_skew @ j_r_bg * (dt**2)
        j_v_ba = j_v_ba - delta_r * dt
        j_v_bg = j_v_bg - delta_r @ a_skew @ j_r_bg * dt
        j_r_bg = d_r_step.T @ j_r_bg - jr_approx * dt

        delta_p = delta_p + delta_v * dt + 0.5 * (delta_r @ a) * (dt**2)
        delta_v = delta_v + (delta_r @ a) * dt
        delta_r = delta_r @ d_r_step

    # Measurement noise grows with the length of the segment; the floors keep very short
    # segments from getting an unreasonably large weight.
    dt_ij = float(t_imu[k_end] - t_imu[k_start])
    dt_sqrt = np.sqrt(max(dt_ij, 1e-4))
    p_std = max(0.5 * acc_noise_std * dt_ij * dt_sqrt, 2e-3)
    v_std = max(acc_noise_std * dt_sqrt, 5e-3)
    r_std = max(gyro_noise_std * dt_sqrt, 1e-3)
    ba_std = max(acc_bias_rw * dt_sqrt, 1e-3)
    bg_std = max(gyro_bias_rw * dt_sqrt, 1e-4)
    inv_std = 1.0 / np.repeat([p_std, v_std, r_std, ba_std, bg_std], 3)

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
