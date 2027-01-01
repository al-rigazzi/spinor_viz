"""
Dirac spinors as pairs of light rays.

A Dirac spinor ``Ψ = (ξ, χ)`` has a left-handed and a right-handed part, in the
chiral basis of :func:`spinor_viz.momentum.slash`. With ``χ = ζᶜ``, the pair
``(ξ, ζ)`` is a spin frame, except that its determinant ``q`` need not be 1. The
classical quantities of the Dirac theory can be read from it:

    S + iP = 2q,      j = l + n,      j₅ = n - l,

where ``l`` and ``n`` are the two light rays of the frame. They form a wedge, and
``j`` and ``j₅`` are its diagonals. The antisymmetric tensor ``M`` keeps both
rays in place: ``M l = P l`` and ``M n = -P n``, and its dual does the same with
``S``. Hence ``M`` is a screw that boosts at the rate ``P`` and turns at the
rate ``S``.

If ``q = 0`` the two rays coincide, or one is missing, and the wedge is closed.

At rest, the mass turns the left-handed part with the angle ``2mt``. An electron
keeps its pole and turns its flag. A Majorana spinor ``(ξ, -ξᶜ)`` keeps its flag
and turns its pole. What stays is the spin.

The components are ordinary numbers here, as for the wave function of a single
particle. Spinor fields that anticommute obey other rules.
"""

from typing import NamedTuple

import numpy as np

from spinor_viz.core import pauli
from spinor_viz.lorentz import lorentz_matrix, spin_frame
from spinor_viz.momentum import null_momentum
from spinor_viz.transport import SpinorLike, charge_conjugate


class DiracBilinears(NamedTuple):
    """The classical quantities of a Dirac spinor, with metric ``(+,-,-,-)``."""

    scalar: float
    """``S = Ψ̄Ψ``"""
    pseudoscalar: float
    """``P = Ψ̄ iγ⁵ Ψ``"""
    vector: np.ndarray
    """``j^μ = Ψ̄ γ^μ Ψ``, the current. Its time component is ``Ψ†Ψ``."""
    axial: np.ndarray
    """``j₅^μ = Ψ̄ γ^μ γ⁵ Ψ``"""
    tensor: np.ndarray
    """``M^{μν} = Ψ̄ (i/2)[γ^μ, γ^ν] Ψ``"""
    dual: np.ndarray
    """``½ ε^{μνρσ} M_{ρσ}`` with ``ε^{0123} = 1``"""


def _dirac(psi: np.ndarray) -> np.ndarray:
    """Return the spinor as a complex 4-vector."""
    psi = np.asarray(psi, dtype=complex).flatten()
    if len(psi) != 4:
        raise ValueError("A Dirac spinor has 4 components")
    return psi


def _bracket(x: np.ndarray, y: np.ndarray) -> complex:
    """Return the determinant of the matrix with columns ``x, y``."""
    return x[0] * y[1] - x[1] * y[0]


def dirac_frame(psi: np.ndarray) -> np.ndarray:
    """
    Return the 2×2 matrix with columns ``ξ, ζ`` of a Dirac spinor ``(ξ, ζᶜ)``.

    Its determinant is ``(S + iP) / 2``. It is not divided out, because it
    belongs to the spinor.
    """
    psi = _dirac(psi)
    return np.column_stack([psi[:2], -charge_conjugate(psi[2:])])


def dirac_spinor(frame: np.ndarray) -> np.ndarray:
    """Return the Dirac spinor ``(ξ, ζᶜ)`` of a 2×2 matrix with columns ``ξ, ζ``."""
    f = np.asarray(frame, dtype=complex)
    if f.shape != (2, 2):
        raise ValueError("The frame is a 2x2 matrix with two spinors as columns")
    return np.concatenate([f[:, 0], charge_conjugate(f[:, 1])])


def dirac_matrix(g: np.ndarray) -> np.ndarray:
    """
    Return the 4×4 matrix with which ``g`` acts on Dirac spinors.

    The vectors ``j`` and ``j₅`` then move by
    :func:`spinor_viz.lorentz.lorentz_matrix` of the same ``g``. The determinant
    of ``g`` is divided out.
    """
    g = spin_frame(g)
    zero = np.zeros((2, 2))
    return np.block([[np.linalg.inv(g).conj().T, zero], [zero, g]])


def dirac_bilinears(psi: np.ndarray) -> DiracBilinears:
    """Return ``S``, ``P``, ``j``, ``j₅``, ``M`` and the dual of ``M`` from the frame."""
    psi = _dirac(psi)
    xi, zeta = dirac_frame(psi).T
    bracket = _bracket(xi, zeta)
    # Light moves along the spin of the right-handed part, and against that of the left
    l, n = (
        np.append(np.vdot(s, s).real, 2 * null_momentum(s))
        for s in (charge_conjugate(xi), psi[2:])
    )
    # The six components of M and its dual are the real and imaginary parts of one vector
    z = 2 * np.array([_bracket(pauli(k) @ xi, zeta) for k in (1, 2, 3)])
    m = np.zeros((4, 4), dtype=complex)
    m[0, 1:] = -1j * z
    m[2, 3], m[3, 1], m[1, 2] = z
    m = m - m.T
    return DiracBilinears(
        float(2 * bracket.real), float(2 * bracket.imag), l + n, n - l, m.real, -m.imag
    )


def lounesto_class(psi: np.ndarray, tol: float = 1e-9) -> int:
    """
    Return the class of a Dirac spinor, from 1 to 6, after Lounesto.

    The wedge is open in classes 1 to 3: ``S`` and ``P`` are both nonzero (1),
    only ``S`` is (2), or only ``P`` is (3). It is closed in classes 4 to 6:
    ``j₅`` and ``M`` are both nonzero (4), only ``M`` is (5), as for a Majorana
    spinor, or only ``j₅`` is (6), as for a spinor with one chirality.

    Parameters
    ----------
    psi : np.ndarray
        The four components.
    tol : float
        A quantity smaller than ``tol Ψ†Ψ`` counts as zero.
    """
    b = dirac_bilinears(psi)
    size = b.vector[0]
    if size == 0:
        raise ValueError("The zero spinor has no class")
    s, p, axial, tensor = (
        np.abs(x).max() > tol * size for x in (b.scalar, b.pseudoscalar, b.axial, b.tensor)
    )
    if s or p:
        return 1 if s and p else 2 if s else 3
    return 4 if axial and tensor else 5 if tensor else 6


def spinor_triad(s: SpinorLike) -> np.ndarray:
    """
    Return the flag, the side and the pole of a 2-spinor, as rows of unit vectors.

    The pole is the direction of the spinor, and the flag is perpendicular to it.
    A phase ``e^{ia}`` leaves the pole in place and turns the flag by ``-2a``
    around it. The side is the cross product of the pole and the flag. For spin
    up, the three are the axes x, y and z.
    """
    conjugate = charge_conjugate(s)
    # The frame (s, -sᶜ), up to a sign that rotations do not see
    return lorentz_matrix(np.column_stack([charge_conjugate(conjugate), conjugate]))[1:, 1:].T


def rest_motion(psi: np.ndarray, angle: float) -> np.ndarray:
    """
    Return what a Dirac spinor at rest becomes while ``2mt`` grows by ``angle``.

    This solves ``i dξ/dt = m χ`` and ``i dχ/dt = m ξ``. The magnetic part of
    the tensor of :func:`dirac_bilinears` stays the same. It is the spin, also
    for antiparticle solutions and for Majorana spinors.
    """
    psi = _dirac(psi)
    return np.cos(angle / 2) * psi - 1j * np.sin(angle / 2) * np.roll(psi, 2)
