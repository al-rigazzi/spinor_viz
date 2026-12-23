"""
The Euclidean Dirac propagator in three dimensions as a sum over paths.

A path is a chain of ``N`` steps with directions ``n₁ … n_N``. Its amplitude is
the product of the spin projectors ``|n⟩⟨n|`` along it, whose phase is half the
area its direction encloses on the sphere. Summed over all directions with steps
of three times ``L/N``, the chains give ``exp(-i L p·σ)`` for large ``N``, and

    1/(m + i p·σ) = ∫ dL exp(-m L) exp(-i L p·σ).

The construction is Jacobson's (J. Phys. A 17, 2433, 1984; described in
arXiv:2408.15070). The form with the phase alone is close to Polyakov's (Mod.
Phys. Lett. A 3, 325, 1988).
"""

from itertools import product
from typing import Tuple

import numpy as np

from spinor_viz.core import pauli

# Over the sphere, |n⟩⟨n| averages to 1/2 but n |n⟩⟨n| only to σ/6: the projectors
# dilute the displacement by three, and longer steps make up for it
REACH = 3.0


def direction_spinors(directions: np.ndarray) -> np.ndarray:
    """Return unit spinors, shape ``(N, 2)``, pointing along unit vectors ``(N, 3)``."""
    n = np.atleast_2d(np.asarray(directions, dtype=float))
    theta = np.arccos(np.clip(n[:, 2], -1, 1))
    phi = np.arctan2(n[:, 1], n[:, 0])
    return np.column_stack([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])


def enclosed_area(directions: np.ndarray) -> float:
    """
    Return the signed area enclosed on the unit sphere, modulo ``4π``.

    Successive directions, and the last and the first, are joined by great arcs.
    """
    n = np.asarray(directions, dtype=float)
    a, b, c = n[0], n[1:-1], n[2:]
    triple = np.cross(b, c) @ a
    return float(np.sum(2 * np.arctan2(triple, 1 + b @ a + np.sum(b * c, 1) + c @ a)))


def sphere_directions(rows: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Return directions covering the sphere and their weights, which add up to 1."""
    z, w = np.polynomial.legendre.leggauss(rows)
    phi = np.pi * np.arange(2 * rows) / rows
    z, phi = (x.ravel() for x in np.meshgrid(z, phi, indexing="ij"))
    r = np.sqrt(1 - z**2)
    directions = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    return directions, np.repeat(w / 2, 2 * rows) / (2 * rows)


def _momentum_sigma(p: np.ndarray) -> np.ndarray:
    return sum(x * pauli(i + 1) for i, x in enumerate(np.asarray(p, dtype=float)))


def path_limit(p: np.ndarray, length: float) -> np.ndarray:
    """Return ``exp(-i L p·σ)``, the exact sum over paths of length ``L``."""
    q = np.linalg.norm(p)
    return np.cos(length * q) * pauli(0) - 1j * length * np.sinc(
        length * q / np.pi
    ) * _momentum_sigma(p)


def euclidean_propagator(p: np.ndarray, mass: float) -> np.ndarray:
    """Return ``1/(m + i p·σ)``."""
    return np.linalg.inv(mass * pauli(0) + 1j * _momentum_sigma(p))


def _step(p: np.ndarray, size: float, rows: int) -> np.ndarray:
    n, w = sphere_directions(rows)
    k = direction_spinors(n)
    return np.einsum("a,ai,aj->ij", 2 * w * np.exp(-1j * size * (n @ p)), k, k.conj())


def path_sum(
    p: np.ndarray, length: float, steps: int, reach: float = REACH, rows: int = 24
) -> np.ndarray:
    """Return the sum over paths of a given length, with spinor transport."""
    return np.linalg.matrix_power(_step(p, reach * length / steps, rows), steps)


def path_sum_rotations(
    p: np.ndarray, length: float, steps: int, rows: int = 24
) -> np.ndarray:
    """
    Return the same sum keeping only the phase of each overlap ``⟨n'|n⟩``.

    Each path then contributes a pure rotation. The factor 3/2 per step makes up
    for the average size of the overlaps, which is 2/3.
    """
    n, w = sphere_directions(rows)
    k = direction_spinors(n)
    overlap = k.conj() @ k.T
    size = np.abs(overlap)
    phase = np.where(size > 1e-9, overlap / np.maximum(size, 1e-9), 0)
    weight = (w * np.exp(-1j * REACH * length / steps * (n @ p)))[:, None]
    chain = weight * k.conj()
    for _ in range(steps - 1):
        chain = 1.5 * weight * (phase @ chain)
    return 2 * k.T @ chain


def enumerate_paths(
    p: np.ndarray, length: float, steps: int
) -> Tuple[np.ndarray, int, float]:
    """
    Add up, one by one, all ``6^N`` paths along the axes.

    Returns the sum, the number of paths, and the size of the sum relative to
    that of all contributions with their phases lined up.
    """
    if not 1 <= steps <= 8:
        raise ValueError("The number of steps must be between 1 and 8")
    axes = np.vstack([np.eye(3), -np.eye(3)])
    k = direction_spinors(axes)
    overlap = k.conj() @ k.T
    paths = np.array(list(product(range(6), repeat=steps)), dtype=np.int8)
    amplitude = np.ones(len(paths), dtype=complex)
    for later, earlier in zip(paths.T[:-1], paths.T[1:]):
        amplitude *= overlap[later, earlier]
    end = axes[paths].sum(axis=1) * REACH * length / steps
    amplitude *= np.exp(-1j * end @ p) / 3**steps
    ends = np.zeros((6, 6), dtype=complex)
    np.add.at(ends, (paths[:, 0], paths[:, -1]), amplitude)
    total = k.T @ ends @ k.conj()
    return total, len(paths), np.linalg.norm(total) / np.abs(amplitude).sum()


def propagator_from_paths(p: np.ndarray, mass: float, step: float) -> np.ndarray:
    """Return the sum over paths of all lengths, weighted by ``exp(-m L)``."""
    chain = np.exp(-mass * step) * _step(p, REACH * step, 24)
    return step * np.linalg.inv(pauli(0) - chain)


def path_pole(mass: float, step: float) -> float:
    """
    Return the ``κ`` at which the sum over paths has its pole, ``p² = -κ²``.

    It tends to ``mass`` as the step goes to zero.
    """
    z, w = np.polynomial.legendre.leggauss(40)

    def excess(kappa: float) -> float:
        grown = np.sum(w / 2 * (1 + z) * np.exp(REACH * step * kappa * z))
        return grown - np.exp(mass * step)

    low, high = 0.0, 2 * mass
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if excess(middle) < 0 else (low, middle)
    return (low + high) / 2
