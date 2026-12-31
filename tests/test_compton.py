"""
Tests for spinor_viz.compton module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.compton import (
    compton_geometric,
    compton_helicity,
    compton_line_parts,
    compton_momenta,
    compton_trace,
    compton_triangle,
    minkowski,
)

RNG = np.random.default_rng(11)
CASES = []
for _ in range(40):
    direction = RNG.normal(size=3)
    velocity = direction / np.linalg.norm(direction) * RNG.uniform(0, 0.9)
    CASES.append(
        (RNG.uniform(0.05, 6), RNG.uniform(0.05, 3.1), RNG.uniform(0.3, 2), velocity)
    )


@pytest.mark.parametrize("omega, theta, mass, velocity", CASES)
def test_trace_is_geometric_in_any_frame(omega, theta, mass, velocity):
    p, k, p_out, k_out = compton_momenta(omega, theta, mass, velocity)
    assert_allclose(p + k, p_out + k_out, atol=1e-12)
    for x, m in ((p, mass), (p_out, mass), (k, 0), (k_out, 0)):
        assert_allclose(minkowski(x, x), m**2, atol=1e-10)

    d, area = compton_triangle(p, k, k_out)
    ratio = 1 + omega / mass * (1 - np.cos(theta))
    assert_allclose([d, area], [np.log(ratio), np.pi - theta], atol=1e-8)
    assert_allclose(compton_trace(p, k, p_out, k_out), compton_geometric(d, area))
    # Klein-Nishina
    assert_allclose(
        compton_geometric(d, area), ratio + 1 / ratio - np.sin(theta) ** 2
    )
    # The outgoing electron spans a triangle of the same area
    assert_allclose(compton_triangle(p_out, k, k_out)[1], area, atol=1e-8)


def test_the_cases_include_spacelike_lines():
    signs = [
        np.sign(m**2 - 2 * minkowski(p, k_out))
        for omega, theta, m, v in CASES
        for p, _, _, k_out in [compton_momenta(omega, theta, m, v)]
    ]
    assert {-1, 1} <= set(signs)


def _helicity_parts(omega, theta):
    """Sum over spins for circular polarizations, from the Dirac matrices."""
    from spinor_viz.compton import _gammas, _slash, _squared

    p, k, p_out, k_out = compton_momenta(omega, theta)
    g, one = _gammas(), np.eye(4)
    s = (_slash(p) + _slash(k) + one) / (2 * minkowski(p, k))
    u = (_slash(p) - _slash(k_out) + one) / (-2 * minkowski(p, k_out))
    parts = []
    for h in (1, -1):
        into = -(g[2] + 1j * g[3]) / np.sqrt(2)
        in_plane = np.sin(theta) * g[1] - np.cos(theta) * g[2]
        out = (in_plane + 1j * h * g[3]) / np.sqrt(2)  # conjugated
        parts.append(_squared(out @ s @ into + into @ u @ out, p, p_out) / 4)
    return parts


@pytest.mark.parametrize("omega, theta", [c[:2] for c in CASES[:10]])
def test_helicity_parts(omega, theta):
    p, k, p_out, k_out = compton_momenta(omega, theta)
    d, area = compton_triangle(p, k, k_out)
    kept, flipped = compton_helicity(d, area)
    assert_allclose(kept + flipped, compton_geometric(d, area))
    assert_allclose([kept, flipped], _helicity_parts(omega, theta), atol=1e-12)


@pytest.mark.parametrize("omega, theta", [c[:2] for c in CASES[:10]])
def test_line_parts_full(omega, theta):
    full, _, _ = compton_line_parts(omega, theta)
    assert_allclose(full, compton_trace(*compton_momenta(omega, theta)))


def test_line_parts_limits():
    theta = 1.2
    # Low energy: only the minus projector contributes
    full, plus, minus = compton_line_parts(1e-4, theta)
    assert_allclose([full, plus, minus], [2 - np.sin(theta) ** 2, 0, full], atol=1e-3)
    # Near a lightlike internal line the parts blow up and the full does not
    lightlike = 1 / (1 + np.cos(theta))
    full, plus, minus = compton_line_parts(lightlike * (1 + 1e-6), theta)
    assert full < 2 and plus > 1e4 and minus > 1e4


def test_invalid_input():
    with pytest.raises(ValueError):
        compton_momenta(-1.0, 1.0)
    with pytest.raises(ValueError):
        compton_momenta(1.0, 1.0, velocity=[1.0, 0, 0])


@pytest.mark.parametrize("theta", [0.3, np.pi / 2, 2.8, np.pi])
def test_plot_runs(theta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spinor_viz import plot_compton_triangle

    plot_compton_triangle(theta).figure.canvas.draw()
    plt.close("all")
