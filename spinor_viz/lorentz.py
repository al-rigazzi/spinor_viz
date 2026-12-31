"""
Spin frames and Lorentz transformations.

A rotation is fixed by one spinor at each end, because it carries the conjugate
spinor along. A Lorentz transformation does not, so each end needs two spinors.
They are the columns ``o, ι`` of a 2×2 matrix ``F`` with determinant 1, a spin
frame. Exactly one ``g`` in SL(2,C) carries both spinors of one frame to those
of another:

    g = F' F⁻¹.

It acts on four-momenta by ``E·1 + P·σ → g (E·1 + P·σ) g†``. This is a Lorentz
transformation, the same for ``g`` and ``-g``. The null momentum of a spinor
``ξ`` becomes that of ``gξ``, so ``g`` also moves the directions of light rays,
which are the points of a sphere. It leaves two of them in place, or a single
one if it is a null rotation.

For a rotation, the frame of a unit spinor ``ξ`` is ``(ξ, -ξᶜ)``, and ``g`` is
the transporter of :mod:`spinor_viz.transport`. The two spinors of
:func:`spinor_viz.momentum.split_momentum` give the frame of a massive particle.

If only the light rays of ``o`` and ``ι`` are given, and not their sizes and
phases, one complex number ``w`` stays free. The transformations that keep both
rays are the screws

    D_w = cosh(w/2) + sinh(w/2) K,      K o = o,  K ι = -ι,

and ``g D_w`` are all those that carry the rays of one frame to the rays of the
other. The real part of ``w`` is a boost along the first ray. The imaginary part
is a turn around it, by ``-Im w`` in the right-handed sense.
"""

from typing import Tuple

import numpy as np

from spinor_viz.core import pauli
from spinor_viz.pairs import spin_direction

_TOL = 1e-12
_ROUNDING = 64 * np.finfo(float).eps
_SIGMA = np.array([pauli(k) for k in range(4)])


def spin_frame(spinors: np.ndarray) -> np.ndarray:
    """
    Return the spin frame of two spinors.

    Both spinors are divided by the same number, so that the determinant
    becomes 1. This keeps their directions and the ratio of their sizes. The
    frame of an invertible matrix ``g`` is ``g`` as an element of SL(2,C).

    Parameters
    ----------
    spinors : np.ndarray
        2×2 matrix with the two spinors as columns.

    Raises
    ------
    ValueError
        If the two spinors have the same direction.
    """
    f = np.asarray(spinors, dtype=complex)
    if f.shape != (2, 2):
        raise ValueError("A spin frame is a 2x2 matrix with two spinors as columns")
    det = np.linalg.det(f)
    if abs(det) <= _TOL * np.linalg.norm(f) ** 2:
        raise ValueError("Two spinors with the same direction are not a frame")
    return f / np.sqrt(det)


def frame_transporter(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """
    Return the unique ``g`` in SL(2,C) that carries one spin frame to another.

    Both frames are normalized first, see :func:`spin_frame`.
    """
    return spin_frame(end) @ np.linalg.inv(spin_frame(start))


def lorentz_matrix(g: np.ndarray) -> np.ndarray:
    """
    Return the real 4×4 matrix with which ``g`` acts on ``(E, Px, Py, Pz)``.

    ``g`` may be any invertible 2×2 matrix. Its determinant is divided out.
    For a spin frame, the columns are the four axes ``t, x, y, z`` of the
    observer that it describes. The light rays of the frame are ``t ± z``.
    """
    g = spin_frame(g)
    return np.einsum("mij,jk,nkl,il->mn", _SIGMA, g, _SIGMA, g.conj()).real / 2


def lorentz_screw(g: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    Return the boost, the turn and the light rays that stay in place.

    Parameters
    ----------
    g : np.ndarray
        Any invertible 2×2 matrix. Its determinant is divided out.

    Returns
    -------
    rapidity : float
        ``η ≥ 0``. The energy of light along the first ray grows by ``exp(η)``,
        and along the second ray it shrinks by the same factor.
    angle : float
        Rotation around the first ray, in (-π, π], or in [0, π] if ``η = 0``.
    rays : np.ndarray
        The directions of the two rays, one per row. They are opposite for a
        rotation and equal for a null rotation, which has ``η = 0`` and no
        angle. For ``g = ±1`` every ray stays in place, and the rows are zero.
    """
    g = spin_frame(g)
    if min(np.abs(g - np.eye(2)).max(), np.abs(g + np.eye(2)).max()) < _TOL:
        return 0.0, 0.0, np.zeros((2, 3))
    # Without its trace, g has eigenvalues ±sinh(w/2) and determinant -sinh²(w/2)
    rest = g - np.trace(g) / 2 * np.eye(2)
    columns = np.linalg.norm(rest, axis=0)
    if abs(np.linalg.det(rest)) <= _ROUNDING * np.linalg.norm(g) ** 2 * columns.max():
        ray = spin_direction(rest[:, np.argmax(columns)])
        return 0.0, 0.0, np.array([ray, ray])
    values, spinors = np.linalg.eig(g)
    w = np.log(values[0] / values[1])
    if abs(w.real) < min(1e-9, 1e-2 * abs(w.imag)):
        # A pure rotation, except for rounding
        w = 1j * w.imag
    if w.real < 0 or (w.real == 0 and w.imag > 0):
        w, spinors = -w, spinors[:, ::-1]
    angle = -w.imag if w.imag < np.pi else np.pi
    return abs(w.real), angle, np.array([spin_direction(s) for s in spinors.T])


def screw_generator(frame: np.ndarray) -> np.ndarray:
    """
    Return the matrix ``K`` with ``K o = o`` and ``K ι = -ι``.

    It depends only on the two light rays of the frame and on their order. It
    grows without limit as the two rays come together.
    """
    f = spin_frame(frame)
    return f @ pauli(3) @ np.linalg.inv(f)


def screw_matrix(frame: np.ndarray, w: complex) -> np.ndarray:
    """
    Return the screw ``D_w = cosh(w/2) + sinh(w/2) K`` of a frame.

    It is a boost of rapidity ``Re w`` along the first ray and a turn by
    ``-Im w`` around it, and it keeps both rays. ``D_v D_w = D_{v+w}``, and
    ``w + 2πi`` gives ``-D_w``, which is the same Lorentz transformation.
    """
    return np.cosh(w / 2) * pauli(0) + np.sinh(w / 2) * screw_generator(frame)


def screw_trace(start: np.ndarray, end: np.ndarray) -> Tuple[complex, complex]:
    """
    Return ``A, B`` of the angle law of the transformations between two frames.

    With ``g`` the transporter and ``D_w`` the screws of the first frame,

        ½ tr(g D_w) = A cosh(w/2) + B sinh(w/2) = cosh((η - iα)/2),

    up to a sign, where ``η`` and ``α`` are the boost and the turn of ``g D_w``.
    """
    g = frame_transporter(start, end)
    return complex(np.trace(g) / 2), complex(np.trace(g @ screw_generator(start)) / 2)


def lorentz_generator(tensor: np.ndarray) -> np.ndarray:
    """
    Return the 2×2 matrix of a real antisymmetric tensor.

    An antisymmetric tensor ``T^{μν}`` is a Lorentz transformation applied little
    by little. The result ``a`` has no trace, and ``lorentz_matrix(expm(a))`` is
    the exponential of ``T^μ_ν``. For the field tensor of an electric field ``E``
    and a magnetic field ``B``, it is ``½ (E + iB)·σ``. For a particle of charge
    ``q`` and mass ``m``, ``expm(a q τ / m)`` moves its momentum by a time ``τ``.
    """
    t = np.asarray(tensor)
    if t.shape != (4, 4) or np.any(np.imag(t)) or not np.allclose(t, -t.T):
        raise ValueError("A real antisymmetric 4x4 tensor is needed")
    t = np.real(t).astype(float)
    vector = t[1:, 0] - 1j * np.array([t[2, 3], t[3, 1], t[1, 2]])
    return np.einsum("k,kij->ij", vector, _SIGMA[1:]) / 2
