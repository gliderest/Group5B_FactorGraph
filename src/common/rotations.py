"""Angle and SO(3) rotation helpers shared by the generators, algorithms and evaluators.

Conventions used across the project:
- A rotation is stored either as a 3x3 matrix ``R_wb`` (body -> world) or as a rotation
  vector ``phi`` with ``R = Exp(phi)`` (axis * angle, in radians).
- Euler angles are intrinsic Z-Y-X (yaw, then pitch, then roll); CSV files store them in the
  order ``roll, pitch, yaw``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v]x, so that ``skew(v) @ u == np.cross(v, u)``."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def so3_exp(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3): rotation vector (3,) to rotation matrix (3, 3)."""
    return Rotation.from_rotvec(rotvec).as_matrix()


def so3_log(rmat: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3): rotation matrix (3, 3) to rotation vector (3,)."""
    return Rotation.from_matrix(rmat).as_rotvec()


def batch_so3_exp(rotvecs: np.ndarray) -> np.ndarray:
    """Vectorised Rodrigues formula: rotation vectors (N, 3) -> rotation matrices (N, 3, 3).

    R = I + sin(theta) K + (1 - cos(theta)) K^2, with theta = |phi| and K = [phi / theta]x.
    For theta < 1e-8 the first-order form R = I + [phi]x is used instead.
    """
    theta = np.linalg.norm(rotvecs, axis=1, keepdims=True)
    small = theta[:, 0] < 1e-8
    safe_theta = np.where(small[:, None], 1.0, theta)
    k = rotvecs / safe_theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)
    K = np.stack(
        [
            np.stack([z, -kz, ky], axis=1),
            np.stack([kz, z, -kx], axis=1),
            np.stack([-ky, kx, z], axis=1),
        ],
        axis=1,
    )
    sin_t = np.sin(theta)[:, :, None]
    one_minus_cos = (1.0 - np.cos(theta))[:, :, None]
    I = np.eye(3, dtype=float)[None, :, :]
    R = I + sin_t * K + one_minus_cos * (K @ K)
    if np.any(small):
        R[small] = I[0] + K[small] * theta[small, :, None]
    return R


def batch_so3_log(R: np.ndarray) -> np.ndarray:
    """Vectorised logarithm map: rotation matrices (N, 3, 3) -> rotation vectors (N, 3).

    phi = theta / sin(theta) * vee((R - R^T) / 2), with cos(theta) = (trace(R) - 1) / 2.
    For theta < 1e-6 the factor theta / sin(theta) is taken as 1.
    """
    trace = np.trace(R, axis1=1, axis2=2)
    cos_t = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_t)
    vee = 0.5 * np.stack(
        [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]],
        axis=1,
    )
    small = theta < 1e-6
    scale = np.ones_like(theta)
    nz = ~small
    scale[nz] = theta[nz] / np.sin(theta[nz])
    return vee * scale[:, None]


def rpy_to_rotvec(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (given as roll, pitch, yaw) to a rotation vector (3,)."""
    return Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=False).as_rotvec()


def rotvec_to_rpy(rotvecs: np.ndarray) -> np.ndarray:
    """Convert rotation vectors (N, 3) to ZYX Euler angles in columns ``roll, pitch, yaw``."""
    euler_zyx = Rotation.from_rotvec(rotvecs).as_euler("ZYX", degrees=False)
    return euler_zyx[:, [2, 1, 0]]
