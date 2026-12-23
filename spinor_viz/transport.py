"""
Endpoint transport for two-component spinors.

Two unit spinors with their phases retained determine a unique SU(2) element
carrying one to the other. This module provides that transporter, the U(1)
family left over when only the rays are known, and the in-phase (Pancharatnam)
lift whose failure to close is the geometric phase.

Every function accepts a :class:`~spinor_viz.core.Spinor` or a 2-element array.
Inputs are normalized first, so only direction and phase matter.
"""

from typing import Sequence, Tuple, Union

import numpy as np

from spinor_viz.core import Spinor, pauli

SpinorLike = Union[Spinor, np.ndarray]

_TOL = 1e-12


def _unit(s: SpinorLike) -> np.ndarray:
    """Return the spinor as a normalized complex 2-vector."""
    if isinstance(s, Spinor):
        s = s.components
    s = np.asarray(s, dtype=complex).flatten()
    if len(s) != 2:
        raise ValueError("Spinor must be a 2-element vector")
    norm = np.linalg.norm(s)
    if norm < _TOL:
        raise ValueError("The zero spinor has no direction or phase")
    return s / norm


def charge_conjugate(s: SpinorLike) -> np.ndarray:
    """
    Return the conjugate spinor ``i σ_y s*``.

    It is orthogonal to ``s`` and has the same norm, so ``(s, s^c)`` is a basis.
    """
    if isinstance(s, Spinor):
        s = s.components
    s = np.asarray(s, dtype=complex).flatten()
    if len(s) != 2:
        raise ValueError("Spinor must be a 2-element vector")
    return np.array([np.conj(s[1]), -np.conj(s[0])])


def transporter(start: SpinorLike, end: SpinorLike) -> np.ndarray:
    """
    Return the unique ``g`` in SU(2) with ``g @ start == end``.

    The global phases of both spinors matter: ``transporter(s, -s)`` is minus
    the identity, although ``s`` and ``-s`` share a Bloch vector.
    """
    a, b = _unit(start), _unit(end)
    return (
        np.outer(b, a.conj())
        + np.outer(charge_conjugate(b), charge_conjugate(a).conj())
    )


def su2_axis_angle(g: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Return ``(axis, angle)`` with ``g = exp(-i angle axis·σ / 2)``.

    ``angle`` lies in [0, 2π], so ``g`` and ``-g`` are distinguished. For
    ``g = ±1`` the axis is undefined and the zero vector is returned.
    """
    g = np.asarray(g, dtype=complex)
    c0 = np.real(np.trace(g)) / 2
    c = np.array([np.imag(np.trace(pauli(k) @ g)) / 2 for k in (1, 2, 3)])
    sin_half = np.linalg.norm(c)
    angle = float(2 * np.arctan2(sin_half, c0))
    if sin_half < _TOL:
        return np.zeros(3), angle
    return -c / sin_half, angle


def in_phase(reference: SpinorLike, s: SpinorLike) -> np.ndarray:
    """
    Rephase ``s`` so that its overlap with ``reference`` is real and positive.

    This is the Pancharatnam condition. It is undefined for orthogonal spinors.
    """
    ref, s = _unit(reference), _unit(s)
    overlap = np.vdot(ref, s)
    if abs(overlap) < _TOL:
        raise ValueError("Orthogonal spinors have no relative phase")
    return s * np.conj(overlap) / abs(overlap)


def geodesic_transporter(start: SpinorLike, end: SpinorLike) -> np.ndarray:
    """
    Return the transporter between the two *rays* along the short great circle.

    The phase of ``end`` is ignored: it is replaced by its in-phase version.
    """
    return transporter(start, in_phase(start, end))


def ray_transporter(start: SpinorLike, end: SpinorLike, beta: float) -> np.ndarray:
    """
    Return the member ``g_0 exp(i β a·σ)`` of the family joining two rays.

    ``a`` is the Bloch vector of ``start`` and ``β = 0`` is the geodesic one.
    Every rotation plane in the family contains the chord between the two
    Bloch vectors.
    """
    a = _unit(start)
    a_sigma = 2 * np.outer(a, a.conj()) - pauli(0)
    twist = np.cos(beta) * pauli(0) + 1j * np.sin(beta) * a_sigma
    return geodesic_transporter(start, end) @ twist


def pencil_tilt(bloch_angle: float, beta: float) -> float:
    """
    Tilt of the rotation plane of :func:`ray_transporter`, in [0, π/2].

    Measured from the great-circle plane of the two Bloch vectors:
    ``tan δ = |tan β| / sin(Θ/2)`` for a Bloch angle ``0 < Θ < π``.
    """
    if not 0 < bloch_angle < np.pi:
        raise ValueError("bloch_angle must lie strictly between 0 and π")
    return float(np.arctan2(
        abs(np.sin(beta)), np.sin(bloch_angle / 2) * abs(np.cos(beta))
    ))


def pencil_angle(bloch_angle: float, beta: float) -> float:
    """
    Rotation angle of :func:`ray_transporter`, in [0, 2π].

    ``cos(Θ_β/2) = cos(Θ/2) cos β`` for a Bloch angle ``Θ``.
    """
    return float(2 * np.arccos(np.cos(bloch_angle / 2) * np.cos(beta)))


def midpoint(start: SpinorLike, end: SpinorLike) -> np.ndarray:
    """
    Return the normalized sum of two unit spinors.

    ``transporter(start, midpoint)`` squares to ``transporter(start, end)``.
    Undefined when ``end == -start``.
    """
    total = _unit(start) + _unit(end)
    if np.linalg.norm(total) < _TOL:
        raise ValueError("Opposite spinors have no midpoint")
    return total / np.linalg.norm(total)


def horizontal_lift(rays: Sequence[SpinorLike]) -> np.ndarray:
    """
    Rephase a chain so that each spinor is in phase with the previous one.

    The first spinor keeps its phase. To go round a closed loop, repeat the
    first ray at the end: the last spinor returned is then
    ``exp(i lift_phase(...))`` times the first.

    Returns
    -------
    np.ndarray
        Array of shape (N, 2).
    """
    if len(rays) == 0:
        raise ValueError("At least one spinor is required")
    lifted = [_unit(rays[0])]
    for ray in rays[1:]:
        lifted.append(in_phase(lifted[-1], ray))
    return np.array(lifted)


def overlap_product(loop: Sequence[SpinorLike]) -> complex:
    """
    Return the cyclic (Bargmann) product ``∏ <ψ_k|ψ_{k+1}>``.

    ``loop`` lists each ray once; the closing overlap is added automatically.
    The result does not depend on the phase of any individual spinor.
    """
    if len(loop) == 0:
        raise ValueError("At least one spinor is required")
    states = [_unit(s) for s in loop]
    product = 1.0 + 0.0j
    for k, state in enumerate(states):
        product *= np.vdot(state, states[(k + 1) % len(states)])
    return complex(product)


def lift_phase(loop: Sequence[SpinorLike]) -> float:
    """
    Phase gained by the in-phase lift around a closed loop, in (-π, π].

    ``loop`` lists each ray once. For a loop enclosing the oriented solid angle
    Ω (positive when counterclockwise seen from outside) the phase tends to
    ``-Ω/2`` mod 2π as the sampling is refined. It is minus the argument of
    :func:`overlap_product`.
    """
    if len(loop) == 0:
        raise ValueError("At least one spinor is required")
    lifted = horizontal_lift(list(loop) + [loop[0]])
    return float(np.angle(np.vdot(lifted[0], lifted[-1])))
