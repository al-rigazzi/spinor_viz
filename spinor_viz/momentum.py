"""
Four-momenta as pairs of null vectors, and the poles of the Dirac propagator.

A spinor ``ξ`` gives the null momentum ``k = ½ ξ†σξ`` with energy ``½ ξ†ξ``.
Two spinors, the columns of a 2×2 matrix ``Q``, give any momentum with ``E ≥ 0``:

    E·1 + P·σ = Q diag(1, s) Q†,      p² = E² - |P|² = s |det Q|²

with ``s = +1`` (sum of two null momenta) when ``p`` is timelike and ``s = -1``
(difference) when it is spacelike. ``Q → QU`` with ``U`` in SU(2) or SU(1,1)
changes the two null momenta and leaves ``p`` alone.
"""

from typing import Optional, Tuple

import numpy as np

from spinor_viz.core import Spinor, pauli

_TOL = 1e-12


def _momentum(energy: float, momentum: np.ndarray) -> Tuple[float, np.ndarray]:
    """Validate a four-momentum and return it as ``(float, 3-vector)``."""
    p = np.asarray(momentum, dtype=float).flatten()
    if len(p) != 3:
        raise ValueError("Momentum must be a 3-element vector")
    if energy < 0:
        raise ValueError("Energy must be non-negative; reverse the momentum instead")
    if energy < _TOL and np.linalg.norm(p) < _TOL:
        raise ValueError("The zero momentum has no direction")
    return float(energy), p


def _frame(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(n, e1, e2)``, right-handed, with ``n`` along ``p`` (z if zero)."""
    size = np.linalg.norm(p)
    n = p / size if size > _TOL else np.array([0.0, 0.0, 1.0])
    theta, phi = np.arccos(np.clip(n[2], -1, 1)), np.arctan2(n[1], n[0])
    e1 = np.array(
        [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)]
    )
    return n, e1, np.cross(n, e1)


def _sign(energy: float, p: np.ndarray, sign: Optional[int]) -> int:
    """Return +1 for a sum of null momenta and -1 for a difference."""
    size = np.linalg.norm(p)
    if abs(energy - size) <= _TOL * max(energy, size):
        natural = 0
    else:
        natural = 1 if energy > size else -1
    if sign is None:
        return natural or 1
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    if natural and sign != natural:
        raise ValueError("sign can only be chosen for a lightlike momentum")
    return sign


def invariant_mass_squared(energy: float, momentum: np.ndarray) -> float:
    """Return ``p² = E² - |P|²``."""
    energy, p = _momentum(energy, momentum)
    return energy**2 - p @ p


def momentum_matrix(energy: float, momentum: np.ndarray) -> np.ndarray:
    """Return the Hermitian matrix ``E·1 + P·σ``, whose determinant is ``p²``."""
    energy, p = _momentum(energy, momentum)
    return energy * pauli(0) + sum(p[k - 1] * pauli(k) for k in (1, 2, 3))


def null_momentum(spinor: np.ndarray) -> np.ndarray:
    """Return ``½ ξ†σξ``. Its length ``½ ξ†ξ`` is the energy."""
    xi = np.asarray(spinor, dtype=complex).flatten()
    if len(xi) != 2:
        raise ValueError("Spinor must be a 2-element vector")
    return np.array([np.vdot(xi, pauli(k) @ xi).real / 2 for k in (1, 2, 3)])


def little_group(sign: int, parameter: float, azimuth: float = 0.0) -> np.ndarray:
    """
    Return an element of SU(2) (``sign=+1``) or SU(1,1) (``sign=-1``).

    ``parameter`` is an angle in the first case and a rapidity in the second.
    """
    if sign == 1:
        c, s = np.cos(parameter / 2), np.sin(parameter / 2)
    elif sign == -1:
        c, s = np.cosh(parameter / 2), np.sinh(parameter / 2)
    else:
        raise ValueError("sign must be +1 or -1")
    phase = np.exp(1j * azimuth)
    return np.array([[c, -sign * s * phase.conjugate()], [s * phase, c]])


def split_momentum(
    energy: float,
    momentum: np.ndarray,
    parameter: float = 0.0,
    azimuth: float = 0.0,
    sign: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Split a four-momentum into two null momenta.

    Parameters
    ----------
    energy : float
        Energy, non-negative.
    momentum : np.ndarray
        Three-momentum.
    parameter, azimuth : float
        Which of the possible splittings to return, see :func:`little_group`.
        At ``parameter=0`` both null momenta lie along the momentum.
    sign : int, optional
        Only for a lightlike momentum, which is a limit of both cases: +1
        (default) for the limit from timelike momenta, -1 from spacelike ones.

    Returns
    -------
    Q : np.ndarray
        2×2 matrix whose columns are the two spinors.
    sign : int
        +1 if the momentum is the sum of the two null momenta, -1 if it is the
        first minus the second.
    """
    energy, p = _momentum(energy, momentum)
    s = _sign(energy, p, sign)
    size = np.linalg.norm(p)
    n = _frame(p)[0]
    theta, phi = np.arccos(np.clip(n[2], -1, 1)), np.arctan2(n[1], n[0])
    up = Spinor.from_angles(theta, phi).components
    down = np.array([-up[1].conjugate(), up[0].conjugate()])
    Q = np.column_stack(
        [np.sqrt(energy + size) * up, np.sqrt(abs(energy - size)) * down]
    )
    return Q @ little_group(s, parameter, azimuth), s


def splitting_surface(
    energy: float,
    momentum: np.ndarray,
    parameter: np.ndarray,
    azimuth: np.ndarray,
    sign: Optional[int] = None,
) -> np.ndarray:
    """
    Return the tips of the first null momentum for all given parameters.

    They lie on a quadric of revolution with foci at 0 and at the momentum: an
    ellipsoid (timelike), one sheet of a hyperboloid (spacelike), a segment or
    a ray (lightlike). The shape is that of ``parameter`` and ``azimuth``
    broadcast together, plus a last axis of length 3.
    """
    energy, p = _momentum(energy, momentum)
    s = _sign(energy, p, sign)
    n, e1, e2 = _frame(p)
    t, a = np.broadcast_arrays(
        np.asarray(parameter, dtype=float), np.asarray(azimuth, dtype=float)
    )
    along, across = (np.cos(t), np.sin(t)) if s == 1 else (np.cosh(t), np.sinh(t))
    width = np.sqrt(abs(energy**2 - p @ p))
    return (
        p / 2
        + (energy / 2 * along)[..., None] * n
        + (width / 2 * across)[..., None]
        * (np.cos(a)[..., None] * e1 + np.sin(a)[..., None] * e2)
    )


def spin_axis(Q: np.ndarray) -> np.ndarray:
    """
    Return the spin axis selected by a splitting of a timelike momentum.

    It is the four-vector ``S = (k₁ - k₂) / √p²``, with ``S² = -1`` and
    ``S·p = 0``. In the rest frame it is a unit three-vector.
    """
    Q = np.asarray(Q, dtype=complex)
    w = abs(np.linalg.det(Q))
    if w < _TOL:
        raise ValueError("A lightlike momentum has no rest frame")
    k1, k2 = null_momentum(Q[:, 0]), null_momentum(Q[:, 1])
    return np.append(np.linalg.norm(k1) - np.linalg.norm(k2), k1 - k2) / w


def slash(energy: float, momentum: np.ndarray) -> np.ndarray:
    """Return ``γ·p`` in the chiral basis, metric ``(+,-,-,-)``."""
    energy, p = _momentum(energy, momentum)
    plus = momentum_matrix(energy, p)
    minus = 2 * energy * pauli(0) - plus
    zero = np.zeros((2, 2))
    return np.block([[zero, minus], [plus, zero]])


def pole_weights(p_squared: np.ndarray, mass: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the coefficients of the two projectors in the Dirac propagator.

    With ``w = √p²`` and ``Π± = ½(1 ± γ·p/w)``,

        (γ·p - m)⁻¹ = Π₊ / (w - m) - Π₋ / (w + m).

    For spacelike momenta ``w = i√(-p²)``. The first coefficient is infinite at
    ``p² = m²``; no ``iε`` is included. The projectors diverge at ``p² = 0``.
    """
    w = np.sqrt(np.asarray(p_squared, dtype=complex))
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(w == mass, np.inf, 1 / (w - mass))
        second = np.where(w == -mass, np.inf, -1 / (w + mass))
    return first, second
