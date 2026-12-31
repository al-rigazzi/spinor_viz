"""
Pairs of spin-1/2: singlet, triplet and entanglement as a transporter.

A pure state of two spins is a 2x2 matrix of amplitudes ``C[i, j]``, the first
spin labelling rows and the second columns. Its singlet amplitude ``s`` and
triplet vector ``V`` combine into one matrix,

    G = s + V·σ,      det G = s² - V·V,      |det G| = concurrence,

which says what the first measurement does to the second spin: if the first is
found along the unit spinor ``ξ``, the second is left in ``-G ξᶜ / √2``, with
``ξᶜ`` the conjugate spinor, which points the opposite way.

- Singlet: ``G = 1``. The second arrow is the reversed first one.
- Fully entangled: ``G`` is in SU(2) up to a phase, a transporter.
- Partly entangled: ``G`` is a rotation and a boost.
- Not entangled: ``G`` has rank one and forgets ``ξ``.

The probabilities of the second measurement are then read from the areas of the
dihedral faces between two planes: the one normal to the second arrow, and the
one normal to the measurement axis.

States are 2x2 arrays or 4-vectors ``(↑↑, ↑↓, ↓↑, ↓↓)``, normalized on input.
"""

from typing import Tuple

import numpy as np

from spinor_viz.core import normalize, pauli
from spinor_viz.geometry import dihedral_geometry
from spinor_viz.transport import SpinorLike, _unit, charge_conjugate

_TOL = 1e-12
_EPSILON = np.array([[0, 1], [-1, 0]], dtype=complex)


def _amplitudes(state: np.ndarray) -> np.ndarray:
    """Return the state as a normalized 2x2 matrix."""
    c = np.asarray(state, dtype=complex)
    if c.size != 4:
        raise ValueError("A pair state has four amplitudes")
    norm = np.linalg.norm(c)
    if norm < _TOL:
        raise ValueError("The zero state cannot be normalized")
    return c.reshape(2, 2) / norm


def product_pair(first: SpinorLike, second: SpinorLike) -> np.ndarray:
    """Return the state of two separate spins, each with its own spinor."""
    return np.outer(_unit(first), _unit(second))


def pair_from_matrix(g: np.ndarray) -> np.ndarray:
    """
    Return the pair state whose matrix is proportional to ``g``.

    For ``g`` in SU(2) this is the singlet with ``g`` applied to the second
    spin. The identity gives the singlet ``(↑↓ - ↓↑)/√2``.
    """
    return _amplitudes(_EPSILON @ np.asarray(g, dtype=complex).T)


def pair_matrix(state: np.ndarray) -> np.ndarray:
    """Return ``G = s + V·σ``. It inverts :func:`pair_from_matrix` up to scale."""
    return np.sqrt(2) * (_EPSILON.T @ _amplitudes(state)).T


def pair_components(state: np.ndarray) -> Tuple[complex, np.ndarray]:
    """
    Return the singlet amplitude ``s`` and the triplet vector ``V``.

    They satisfy ``|s|² + |V|² = 1``. For two separate spinors ``ξ, ζ`` they
    are ``ξᵀεζ/√2`` and ``ξᵀεσζ/√2``. Exchanging the spins flips the sign of
    ``s`` and keeps ``V``.
    """
    g = pair_matrix(state)
    return complex(np.trace(g) / 2), np.array([np.trace(pauli(k) @ g) / 2 for k in (1, 2, 3)])


def concurrence(state: np.ndarray) -> float:
    """Return ``|s² - V·V|``: 0 for two separate spins, 1 for full entanglement."""
    return float(abs(np.linalg.det(pair_matrix(state))))


def pair_rapidity(state: np.ndarray) -> float:
    """
    Return the rapidity ``η ≥ 0`` of the boost in the pair's matrix.

    It is 0 for a fully entangled pair and infinite for a product, with
    ``concurrence = 1 / cosh η``.
    """
    large, small = np.linalg.svd(pair_matrix(state), compute_uv=False)
    return float(np.log(large / small)) if small > _TOL else np.inf


def pair_rotation(state: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """
    Return the SU(2) element of a fully entangled pair, with ``Re tr g ≥ 0``.

    A global phase of the state drops out, and so does the sign of ``g``. In
    the phase where ``s`` is real, ``g = Re(s) + i Im(V)·σ``.
    """
    g = pair_matrix(state)
    det = np.linalg.det(g)
    if abs(det) < 1 - tol:
        raise ValueError("Only a fully entangled pair is a pure rotation")
    g = g / np.sqrt(det)
    return -g if np.trace(g).real < 0 else g


def axis_spinors(axis: np.ndarray) -> np.ndarray:
    """Return the SU(2) matrix whose columns point along ``axis`` and ``-axis``."""
    x, y, z = normalize(np.asarray(axis, dtype=float))
    half = np.arctan2(np.hypot(x, y), z) / 2
    phase = np.exp(1j * np.arctan2(y, x))
    return np.array([
        [np.cos(half), -np.sin(half) / phase],
        [np.sin(half) * phase, np.cos(half)],
    ])


def measure_first(state: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Measure the first spin along ``axis``.

    Returns
    -------
    probabilities : np.ndarray
        Chances of the outcomes + and -.
    spinors : np.ndarray
        Row ``k`` is the unit spinor in which outcome ``k`` leaves the second
        spin. It is zero when that outcome cannot happen.
    """
    g = pair_matrix(state)
    left = np.array([-g @ charge_conjugate(xi) for xi in axis_spinors(axis).T]) / np.sqrt(2)
    size = np.linalg.norm(left, axis=1)
    possible = size > _TOL
    return size**2, np.where(possible, 1, 0)[:, None] * left / np.where(possible, size, 1)[:, None]


def spin_direction(s: SpinorLike) -> np.ndarray:
    """Return the unit vector along which a spinor points."""
    s = _unit(s)
    return np.array([np.vdot(s, pauli(k) @ s).real for k in (1, 2, 3)])


def face_weights(s: SpinorLike, axis: np.ndarray) -> np.ndarray:
    """
    Return the areas of the two dihedral faces, as shares of their sum.

    The faces stand between the plane normal to ``axis`` and the plane normal
    to the spin. Their shares are the chances of + and - along ``axis``.
    """
    geometry = dihedral_geometry(axis_spinors(axis).conj().T @ _unit(s))
    areas = np.array([geometry.up.radius, geometry.down.radius]) ** 2
    return areas / areas.sum()


def joint_from_faces(state: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """
    Return the four joint probabilities, read from face areas.

    Entry ``[i, j]`` is for outcome ``i`` of the first spin along ``first`` and
    ``j`` of the second along ``second``, with 0 for + and 1 for -.
    """
    result = np.zeros((2, 2))
    for i, (chance, spinor) in enumerate(zip(*measure_first(state, first))):
        if chance > _TOL:
            result[i] = chance * face_weights(spinor, second)
    return result


def joint_probabilities(state: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the same table from the amplitudes, with the usual Born rule."""
    a, b = axis_spinors(first), axis_spinors(second)
    return np.abs(a.conj().T @ _amplitudes(state) @ b.conj()) ** 2


def correlation(joint: np.ndarray) -> float:
    """Return the mean product of the two outcomes ``±1``."""
    joint = np.asarray(joint)
    return float(joint[0, 0] + joint[1, 1] - joint[0, 1] - joint[1, 0])
