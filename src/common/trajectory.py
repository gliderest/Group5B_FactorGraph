"""Building blocks for ground-truth trajectories, shared by the 2D and 3D data generators.

Each helper describes the motion along ONE axis and returns position, velocity and
acceleration sampled at the times ``t``, so the three are always mutually consistent.
"""

from __future__ import annotations

import numpy as np
import sympy as sp


def fourier_base_frequency(t: np.ndarray) -> float:
    """Angular frequency [rad/s] of one full period over the time span of ``t``."""
    return 2.0 * np.pi / max(float(t[-1] - t[0]), 1.0)


def fourier_axis(
    t: np.ndarray,
    rng: np.random.Generator,
    base_w: float,
    n_harmonics: int,
    amp_range: tuple[float, float],
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Random smooth motion along one axis as a sum of ``n_harmonics`` sinusoids.

        pos(t) = offset + sum_k  A_k sin(w_k t + phase_k),   k = 1..n_harmonics

    with A_k ~ U(amp_range) / k, phase_k ~ U(0, 2 pi) and w_k = k * base_w * U(0.8, 1.3).
    Velocity and acceleration are the exact derivatives. Returns ``(pos, vel, acc, text)``
    where ``text`` is a human-readable formula (without the offset).

    Three random numbers are drawn per harmonic, in the order amplitude, phase, frequency.
    """
    pos = np.full_like(t, offset)
    vel = np.zeros_like(t)
    acc = np.zeros_like(t)
    terms = []
    for k in range(1, n_harmonics + 1):
        amp = rng.uniform(*amp_range) / k
        phase = rng.uniform(0.0, 2.0 * np.pi)
        w = k * base_w * rng.uniform(0.8, 1.3)
        pos += amp * np.sin(w * t + phase)
        vel += amp * w * np.cos(w * t + phase)
        acc += -amp * (w**2) * np.sin(w * t + phase)
        terms.append(f"{amp:.2f}*sin({w:.3f}*t+{phase:.2f})")
    return pos, vel, acc, " + ".join(terms)


def expression_axis(expr: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a user expression such as ``"25*sin(0.2*t)"`` and its first two derivatives.

    Returns ``(pos, vel, acc)`` sampled at ``t``.

    NOTE (known limitation, kept on purpose so that existing datasets stay reproducible):
    ``sympify`` creates a plain symbol ``t`` while the derivative is taken with respect to a
    *real* symbol ``t``. SymPy treats the two as different symbols, so both derivatives
    evaluate to 0 and the returned velocity and acceleration are all zeros. Position is
    correct. Fixing this changes every ``custom_equation`` dataset.
    """
    sym_t = sp.Symbol("t", real=True)
    position = sp.sympify(expr)
    velocity = sp.diff(position, sym_t)
    acceleration = sp.diff(velocity, sym_t)

    def sample(symbolic: sp.Expr) -> np.ndarray:
        values = sp.lambdify(sym_t, symbolic, modules="numpy")(t)
        # A constant expression evaluates to a scalar: broadcast it to one value per sample.
        return np.broadcast_to(np.asarray(values, dtype=float), t.shape).copy()

    return sample(position), sample(velocity), sample(acceleration)
