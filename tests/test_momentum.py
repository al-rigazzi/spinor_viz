"""
Tests for spinor_viz.momentum module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.momentum import (
    invariant_mass_squared,
    little_group,
    momentum_matrix,
    null_momentum,
    pole_weights,
    slash,
    spin_axis,
    split_momentum,
    splitting_surface,
)

RNG = np.random.default_rng(7)
MOMENTA = [(RNG.uniform(0, 3), RNG.normal(size=3)) for _ in range(30)]
MOMENTA += [(0.0, np.array([0.0, 0.0, 1.0])), (2.0, np.zeros(3))]
MOMENTA += [(1.5, np.array([0.0, 0.0, -1.0])), (0.4, np.array([0.0, 0.0, -1.0]))]


@pytest.mark.parametrize("energy, p", MOMENTA)
def test_split_reproduces_the_momentum(energy, p):
    for t, a in RNG.uniform(0, 3, size=(5, 2)):
        Q, s = split_momentum(energy, p, t, a)
        p2 = invariant_mass_squared(energy, p)
        assert s == np.sign(p2)
        assert_allclose(
            Q @ np.diag([1, s]) @ Q.conj().T, momentum_matrix(energy, p), atol=1e-12
        )
        assert_allclose(s * abs(np.linalg.det(Q)) ** 2, p2, atol=1e-12)
        k1, k2 = null_momentum(Q[:, 0]), null_momentum(Q[:, 1])
        assert_allclose(k1 + s * k2, p, atol=1e-12)
        assert_allclose(
            np.linalg.norm(k1) + s * np.linalg.norm(k2), energy, atol=1e-12
        )


@pytest.mark.parametrize("energy, p", MOMENTA)
def test_surface_is_swept_by_the_little_group(energy, p):
    for t, a in RNG.uniform(0, 3, size=(5, 2)):
        Q, s = split_momentum(energy, p, t, a)
        tip = splitting_surface(energy, p, t, a)
        assert_allclose(tip, null_momentum(Q[:, 0]), atol=1e-12)
        # Foci at 0 and p
        distances = np.linalg.norm(tip), np.linalg.norm(tip - p)
        assert_allclose(distances[0] + s * distances[1], energy, atol=1e-12)


def test_little_group_preserves_the_metric():
    for s in (1, -1):
        U = little_group(s, 1.3, 0.4)
        assert_allclose(U @ np.diag([1, s]) @ U.conj().T, np.diag([1, s]), atol=1e-14)
        assert_allclose(np.linalg.det(U), 1)


def test_lightlike_momentum_is_two_different_limits():
    p = np.array([0.0, 0.6, 0.8])
    t = np.linspace(0, 3, 7)
    segment = splitting_surface(1.0, p, t, 0.3, sign=1)
    ray = splitting_surface(1.0, p, t, 0.3, sign=-1)
    for tips in (segment, ray):
        assert_allclose(np.cross(tips, p), 0, atol=1e-14)
    assert np.all(segment @ p <= 1 + 1e-12) and np.all(segment @ p >= -1e-12)
    assert np.all(ray @ p >= 1 - 1e-12)
    # Each is the limit from its own side
    for s, tips in ((1, segment), (-1, ray)):
        near = splitting_surface(1.0 + s * 1e-10, p, t, 0.3)
        assert_allclose(near, tips, atol=1e-3)
    with pytest.raises(ValueError):
        split_momentum(2.0, p, sign=-1)


@pytest.mark.parametrize("energy, p", MOMENTA)
def test_pole_decomposition_of_the_propagator(energy, p):
    mass = 0.7
    p2 = invariant_mass_squared(energy, p)
    w = np.sqrt(complex(p2))
    one, ps = np.eye(4), slash(energy, p)
    assert_allclose(ps @ ps, p2 * one, atol=1e-12)
    first, second = pole_weights(p2, mass)
    decomposed = first * (one + ps / w) / 2 + second * (one - ps / w) / 2
    assert_allclose(decomposed @ (ps - mass * one), one, atol=1e-9)


def test_pole_weights():
    first, second = pole_weights(np.array([0.49, 0.0, -1.0]), 0.7)
    assert np.isinf(first[0]) and np.isfinite(second[0])
    assert_allclose([first[1], second[1]], -1 / 0.7)
    assert_allclose(abs(first[2]), abs(second[2]))


def test_invalid_momenta():
    for energy, p in ((-1, [0, 0, 1]), (0, [0, 0, 0]), (1, [0, 1])):
        with pytest.raises(ValueError):
            split_momentum(energy, p)


@pytest.mark.parametrize("energy", [1.6, 1.0, 0.5, 0.0])
def test_plots_run(energy):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spinor_viz import plot_pole_weights, plot_splitting_3d, plot_splitting_section

    plot_splitting_section(energy)
    plot_splitting_3d(energy, parameter=1.0, azimuth=0.5)
    ax = plot_pole_weights(1.0, p_squared=energy**2 - 1)
    ax.figure.canvas.draw()
    plt.close("all")


@pytest.mark.parametrize("energy, p", [x for x in MOMENTA if x[0] > np.linalg.norm(x[1])])
def test_splitting_is_a_spin_axis(energy, p):
    gamma5 = np.diag([-1, -1, 1, 1])
    w = np.sqrt(energy**2 - p @ p)
    for t, a in RNG.uniform(0, 3, size=(3, 2)):
        Q, _ = split_momentum(energy, p, t, a)
        S = spin_axis(Q)
        assert_allclose(S[0] ** 2 - S[1:] @ S[1:], -1, atol=1e-10)
        assert_allclose(S[0] * energy - S[1:] @ p, 0, atol=1e-10)
        if np.linalg.norm(p) > 0:  # the parameter is the rest-frame angle to p
            along = S[1:] @ p / np.linalg.norm(p)
            assert_allclose(along * w / energy, np.cos(t), atol=1e-10)
        # Spin up and down: right-handed parts ξ and ζ
        s_slash = slash(abs(S[0]), np.sign(S[0] or 1) * S[1:]) * np.sign(S[0] or 1)
        u = np.vstack([w * np.linalg.inv(Q).conj().T, Q])
        assert_allclose(slash(energy, p) @ u, w * u, atol=1e-10)
        assert_allclose(gamma5 @ s_slash @ u, u @ np.diag([1, -1]), atol=1e-10)
        ubar = u.conj().T @ slash(1.0, np.zeros(3))
        assert_allclose(u @ ubar, slash(energy, p) + w * np.eye(4), atol=1e-10)
