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

A random ray gives the same probabilities. It runs parallel to an axis and is
equally likely to pass anywhere through the disc of a sphere, so the chance of
hitting a hemisphere is its share of that disc. For a fully entangled pair both
spins can read their results from one landing point, carried by the transporter
from one sphere to the other.

The polarization of light is the same triplet without ``V·z``, for light that
travels along z. What is left is a single spinor, one amplitude per handedness,
and its sphere is the Poincaré sphere.

States are 2x2 arrays or 4-vectors ``(↑↑, ↑↓, ↓↑, ↓↓)``, normalized on input.
"""

from typing import Optional, Tuple, Union

import numpy as np

from spinor_viz.core import normalize, pauli
from spinor_viz.geometry import dihedral_geometry
from spinor_viz.transport import SpinorLike, _unit, charge_conjugate

_TOL = 1e-12
_EPSILON = np.array([[0, 1], [-1, 0]], dtype=complex)

Random = Optional[Union[int, np.random.Generator]]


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


def light_pair(s: SpinorLike) -> np.ndarray:
    """
    Return the pair state with the polarization ``s`` of light along z.

    The components of ``s`` are the amplitudes of the two handednesses, with
    the spin along and against the travel. Its direction is the point on the
    Poincaré sphere. The triplet vector ``V`` of the pair is the electric
    field, ``[c₊ (x + iy) + c₋ (x - iy)]/√2``, turning as ``Re(V exp(-iωt))``.
    The concurrence of the pair is the distance of the point from the axis of
    the Poincaré sphere, and the hyperbolic tangent of its rapidity is the
    height of the point.
    """
    along, against = _unit(s)
    return np.array([along, 0, 0, -against])


def triplet_points(state: np.ndarray) -> np.ndarray:
    """
    Return the two arrows, as rows, of the two spins that make up a triplet.

    A triplet is the symmetric sum ``ξζ + ζξ`` of two spinors, and the arrows
    are those of ``ξ`` and ``ζ``, in no particular order. They are the
    Majorana points of a spin 1. With the phase chosen so that ``V·V ≥ 0``,
    ``Re V`` and ``Im V`` are the half-axes of an ellipse. Its normal halves
    the angle between the arrows, and its foci lie below their tips if the
    longer half-axis is 1.

    States with a singlet part raise a ``ValueError``.
    """
    s, v = pair_components(state)
    if abs(s) > 1e-9:
        raise ValueError("A pair with a singlet part is not a symmetric sum of two spins")
    square = v @ v
    v = v * np.exp(-0.5j * np.angle(square))
    long, short = v.real, v.imag
    center, side = np.cross(long, short), np.sqrt(abs(square)) * long
    return np.array([center + side, center - side]) / (long @ long)


def exchange_amplitude(
    first: SpinorLike,
    second: SpinorLike,
    first_out: SpinorLike,
    second_out: SpinorLike,
    same_chirality: bool,
) -> complex:
    """
    Return the spin part of the exchange of one photon between two particles.

    It is the product of the two currents, ``o₁†σᵘi₁`` and ``o₂†σᵤi₂``, summed
    over the four components of the field. ``i`` is the unit spinor that
    arrives and ``o`` the one that leaves. For a left-handed particle the three
    space components of its current have the other sign. The sum only compares
    spinors, in two pairs:

    - same chirality: ``2 (i₁ᵀεi₂)(o₁ᵀεo₂)*``, the singlet part of the two that
      arrive, times that of the two that leave,
    - opposite chirality: ``2 (o₁†i₂)(o₂†i₁)``, each particle hands its spinor
      to the other.
    """
    i1, i2, o1, o2 = (_unit(s) for s in (first, second, first_out, second_out))
    if same_chirality:
        return complex(2 * (i1 @ _EPSILON @ i2) * np.conj(o1 @ _EPSILON @ o2))
    return complex(2 * np.vdot(o1, i2) * np.vdot(o2, i1))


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


def ray_points(axis: np.ndarray, count: int, rng: Random = None) -> np.ndarray:
    """
    Return where random rays parallel to ``axis`` land on the unit sphere.

    The rays come from the side of ``axis``. Seen from there, they are spread
    evenly over the disc of the sphere. The share that lands in the hemisphere
    around a unit vector at the angle ``θ`` from ``axis`` tends to
    ``(1 + cos θ)/2``, the Born rule.

    Parameters
    ----------
    axis : np.ndarray
        Direction from which the rays come.
    count : int
        Number of rays.
    rng : int or np.random.Generator, optional
        Seed or generator.

    Returns
    -------
    np.ndarray
        Unit vectors, shape (count, 3).
    """
    rng = np.random.default_rng(rng)
    square, turn = rng.random(count), rng.uniform(0, 2 * np.pi, count)
    disc = np.sqrt(square) * np.array([np.cos(turn), np.sin(turn)])
    axis = normalize(np.asarray(axis, dtype=float))
    across = normalize(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))
    frame = np.array([across, np.cross(axis, across), axis])
    return np.array([*disc, np.sqrt(1 - square)]).T @ frame


def carry_points(state: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Carry points from the sphere of the first spin to that of the second.

    Each point is reversed and then turned by the transporter of a fully
    entangled pair. This is also how the arrow of the first result becomes the
    arrow of the second spin. Other pairs raise a ``ValueError``.
    """
    g = pair_rotation(state)
    turn = [[np.trace(pauli(i) @ g @ pauli(j) @ g.conj().T).real / 2 for j in (1, 2, 3)]
            for i in (1, 2, 3)]
    return -np.asarray(points, dtype=float) @ np.transpose(turn)


def joint_from_rays(
    state: np.ndarray, first: np.ndarray, second: np.ndarray, count: int = 100_000, rng: Random = None
) -> np.ndarray:
    """
    Estimate the four joint probabilities of a fully entangled pair with rays.

    Each ray comes along ``first`` from either side, with equal chance, and the
    side is the first result. The second result is the hemisphere, around
    ``second`` or opposite to it, that holds the carried landing point. The
    landing points are spread around ``first``, so they depend on the axis of
    the first measurement; Bell's theorem does not allow them to be independent
    of both axes.

    The table is laid out as in :func:`joint_from_faces`.
    """
    rng = np.random.default_rng(rng)
    plus = rng.random(count) < 0.5
    points = np.where(plus, 1, -1)[:, None] * ray_points(first, count, rng)
    other = carry_points(state, points) @ np.asarray(second, dtype=float) > 0
    return np.array([[np.mean(a & b) for b in (other, ~other)] for a in (plus, ~plus)])
