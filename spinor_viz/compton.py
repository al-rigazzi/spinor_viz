"""
Compton scattering ``e(p) + γ(k) → e(p') + γ(k')`` and its hyperbolic triangle.

Directions of timelike momenta are points of hyperbolic space and null
directions are points at infinity. The electron and the two photon directions
span a triangle of area ``π - θ``, with ``θ`` the scattering angle in the rest
frame of the electron, and the spin-summed square of the amplitude is

    ¼ Σ|M|² = 2 e⁴ B,      B = 2 cosh d - sin²(area),

with ``d = ln(p·k / p·k')``. This is the Klein-Nishina formula. Four-vectors are
arrays ``(E, Px, Py, Pz)``, metric ``(+,-,-,-)``.
"""

from typing import Optional, Tuple

import numpy as np

from spinor_viz.momentum import slash

_ONE = np.eye(4)
_METRIC = np.array([1.0, -1.0, -1.0, -1.0])


def minkowski(a: np.ndarray, b: np.ndarray) -> float:
    """Return the product ``a·b`` with metric ``(+,-,-,-)``."""
    return float(np.sum(_METRIC * np.asarray(a) * np.asarray(b)))


def _slash(a: np.ndarray) -> np.ndarray:
    return slash(a[0], a[1:])


def _gammas() -> list:
    """Return γ⁰, γ¹, γ², γ³ in the chiral basis used by ``slash``."""
    time = slash(1.0, np.zeros(3))
    return [time] + [time - slash(1.0, e) for e in np.eye(3)]


def compton_momenta(
    omega: float,
    theta: float,
    mass: float = 1.0,
    velocity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return ``(p, k, p', k')``.

    ``omega`` and ``theta`` are the photon energy and the scattering angle in
    the rest frame of the initial electron. Everything is then boosted to give
    that electron the three-vector ``velocity`` (length below 1).
    """
    if omega <= 0 or mass <= 0:
        raise ValueError("Photon energy and mass must be positive")
    omega_out = omega / (1 + omega / mass * (1 - np.cos(theta)))
    p = np.array([mass, 0.0, 0.0, 0.0])
    k = omega * np.array([1.0, 1.0, 0.0, 0.0])
    k_out = omega_out * np.array([1.0, np.cos(theta), np.sin(theta), 0.0])
    momenta = (p, k, p + k - k_out, k_out)
    if velocity is None:
        return momenta
    v = np.asarray(velocity, dtype=float)
    if v @ v >= 1:
        raise ValueError("Velocity must be below the speed of light")
    gamma = 1 / np.sqrt(1 - v @ v)
    boost = np.eye(4)
    boost[0, 0] = gamma
    boost[0, 1:] = boost[1:, 0] = gamma * v
    boost[1:, 1:] += gamma**2 / (1 + gamma) * np.outer(v, v)
    return tuple(boost @ x for x in momenta)


def compton_triangle(
    p: np.ndarray, k: np.ndarray, k_out: np.ndarray
) -> Tuple[float, float]:
    """
    Return ``(d, area)`` for an electron and the two photon directions.

    ``d`` is the logarithm of the ratio of photon energies seen by the electron
    and ``area`` that of the hyperbolic triangle with vertices ``p``, ``k``, ``k'``.
    """
    pk, pk_out = minkowski(p, k), minkowski(p, k_out)
    half = minkowski(p, p) * minkowski(k, k_out) / (2 * pk * pk_out)  # sin²(θ/2)
    return np.log(pk / pk_out), np.pi - 2 * np.arcsin(np.sqrt(np.clip(half, 0, 1)))


def compton_geometric(d: float, area: float) -> float:
    """Return ``B = 2 cosh d - sin²(area)``."""
    return 2 * np.cosh(d) - np.sin(area) ** 2


def compton_helicity(d: float, area: float) -> Tuple[float, float]:
    """Return the parts of ``B`` that keep and that flip the photon helicity."""
    s, c, h = np.sin(area / 2) ** 2, np.cos(area / 2) ** 2, 2 * np.sinh(d / 2) ** 2
    return 2 * s * (s + h), 2 * c * (c + h)


def _squared(vertex: np.ndarray, p: np.ndarray, p_out: np.ndarray) -> float:
    """Return ``Tr[(p̸'+m) M (p̸+m) M̄]``."""
    mass = np.sqrt(minkowski(p, p))
    time = slash(1.0, np.zeros(3))
    adjoint = time @ vertex.conj().T @ time
    left, right = _slash(p_out) + mass * _ONE, _slash(p) + mass * _ONE
    return np.trace(left @ vertex @ right @ adjoint).real


def compton_trace(
    p: np.ndarray, k: np.ndarray, p_out: np.ndarray, k_out: np.ndarray
) -> float:
    """Return ``B`` from the Dirac matrices: both diagrams, all spins summed."""
    mass2 = minkowski(p, p)
    numerators = _slash(p) + _slash(k), _slash(p) - _slash(k_out)
    denominators = 2 * minkowski(p, k), -2 * minkowski(p, k_out)
    s_line, u_line = (
        (q + np.sqrt(mass2) * _ONE) / d for q, d in zip(numerators, denominators)
    )
    gammas, total = _gammas(), 0.0
    for a in range(4):
        for b in range(4):
            vertex = gammas[b] @ s_line @ gammas[a] + gammas[a] @ u_line @ gammas[b]
            total += _METRIC[a] * _METRIC[b] * _squared(vertex, p, p_out)
    return total / 8


def compton_line_parts(
    omega: float, theta: float, mass: float = 1.0
) -> Tuple[float, float, float]:
    """
    Return ``B`` with the full internal lines, with ``Π₊`` only and ``Π₋`` only.

    The parts do not add up to the full result: amplitudes add, squares do not.
    They also depend on the gauge, here photon polarizations orthogonal to the
    momentum of the initial electron.
    """
    p, k, p_out, k_out = compton_momenta(omega, theta, mass)
    gammas = _gammas()
    # Linear polarizations: across the scattering plane and in it
    across = -gammas[3]
    ins = across, -gammas[2]
    outs = across, np.sin(theta) * gammas[1] - np.cos(theta) * gammas[2]
    lines = []
    for q, q2 in (
        (_slash(p) + _slash(k), mass**2 + 2 * minkowski(p, k)),
        (_slash(p) - _slash(k_out), mass**2 - 2 * minkowski(p, k_out)),
    ):
        w = np.sqrt(complex(q2))
        plus = (_ONE + q / w) / 2 / (w - mass)
        minus = -(_ONE - q / w) / 2 / (w + mass)
        lines.append(((q + mass * _ONE) / (q2 - mass**2), plus, minus))
    return tuple(
        sum(
            _squared(out @ s @ into + into @ u @ out, p, p_out)
            for into in ins
            for out in outs
        )
        / 8
        for s, u in zip(*lines)
    )
