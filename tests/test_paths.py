"""
Tests for spinor_viz.paths module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.core import pauli
from spinor_viz.paths import (
    direction_spinors,
    enclosed_area,
    enumerate_paths,
    euclidean_propagator,
    path_limit,
    path_pole,
    path_sum,
    path_sum_rotations,
    propagator_from_paths,
    sphere_directions,
)

P = np.array([0.5, -0.3, 0.7])


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_direction_spinors_point_along_directions():
    n, w = sphere_directions(6)
    k = direction_spinors(n)
    assert_allclose(np.sum(w), 1)
    for i in range(3):
        assert_allclose(np.einsum("ai,ij,aj->a", k.conj(), pauli(i + 1), k), n[:, i], atol=1e-12)
    assert_allclose(2 * np.einsum("a,ai,aj->ij", w, k, k.conj()), np.eye(2), atol=1e-12)
    # The origin of the factor 3
    third = 2 * np.einsum("a,a,ai,aj->ij", w, n[:, 2], k, k.conj())
    assert_allclose(third, pauli(3) / 3, atol=1e-12)


def test_phase_is_half_the_area():
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = rng.normal(size=(6, 3))
        n /= np.linalg.norm(n, axis=1)[:, None]
        # Amplitude of the chain, last step on the left
        k = direction_spinors(n)[::-1]
        z = np.prod(np.sum(k.conj() * np.roll(k, -1, axis=0), axis=1))
        assert_allclose(z / abs(z), np.exp(-0.5j * enclosed_area(n)), atol=1e-10)


def test_octant_area():
    assert_allclose(enclosed_area(np.eye(3)), np.pi / 2)
    assert_allclose(enclosed_area(np.eye(3)[::-1]), -np.pi / 2)


def test_limit_integrates_to_the_propagator():
    x, w = np.polynomial.legendre.leggauss(80)
    total = sum(20 * b * np.exp(-20 * (a + 1)) * path_limit(P, 20 * (a + 1)) for a, b in zip(x, w))
    assert_allclose(total, euclidean_propagator(P, 1.0), atol=1e-10)


@pytest.mark.parametrize("method", [path_sum, path_sum_rotations])
def test_sums_converge(method):
    exact = path_limit(P, 1.0)
    errors = [error(method(P, 1.0, n), exact) for n in (8, 16, 32)]
    assert errors[-1] < 0.03
    assert all(b < 0.6 * a for a, b in zip(errors, errors[1:]))


def test_unit_steps_do_not_converge():
    assert error(path_sum(P, 1.0, 256, reach=1.0), path_limit(P, 1.0)) > 0.5


def test_enumeration():
    exact = path_limit(P, 1.0)
    results = [enumerate_paths(P, 1.0, n) for n in (2, 4, 6)]
    assert [r[1] for r in results] == [36, 1296, 46656]
    errors = [error(r[0], exact) for r in results]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.15
    assert results[0][2] > results[1][2] > results[2][2]
    with pytest.raises(ValueError):
        enumerate_paths(P, 1.0, 9)


def test_propagator_and_pole():
    exact = euclidean_propagator(P, 1.0)
    errors = [error(propagator_from_paths(P, 1.0, e), exact) for e in (0.1, 0.05, 0.025)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.05
    poles = [path_pole(1.0, e) for e in (0.2, 0.05, 0.01, 0.001)]
    assert_allclose(poles[-1], 1, atol=2e-3)
    assert np.all(np.diff(poles) > 0)
    # The pole is one of the matrix sum: continue p to i kappa along z
    z, w = np.polynomial.legendre.leggauss(40)
    up = np.sum(w / 2 * (1 + z) * np.exp(3 * 0.05 * poles[1] * z)) * np.exp(-0.05)
    assert_allclose(up, 1)
