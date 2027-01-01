"""
Tests for spinor_viz.pairs module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import trapezoid

from spinor_viz.core import Spinor, pauli
from spinor_viz.pairs import (
    axis_spinors,
    carry_points,
    concurrence,
    correlation,
    exchange_amplitude,
    face_weights,
    joint_from_faces,
    joint_from_rays,
    joint_probabilities,
    light_pair,
    measure_first,
    pair_components,
    pair_from_matrix,
    pair_matrix,
    pair_rapidity,
    pair_rotation,
    product_pair,
    ray_points,
    spin_direction,
    triplet_points,
)
from spinor_viz.transport import su2_axis_angle, transporter

R = 2**-0.5
SINGLET = np.array([0, R, -R, 0])
MIDDLE = np.array([0, R, R, 0])
X, Y, Z = np.eye(3)


def random_state(rng):
    return rng.normal(size=4) + 1j * rng.normal(size=4)


def random_axis(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def random_rotation(rng):
    return transporter(*(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))))


def rotation_matrix(g):
    return np.array([
        [np.trace(pauli(i) @ g @ pauli(j) @ g.conj().T).real / 2 for j in (1, 2, 3)]
        for i in (1, 2, 3)
    ])


def test_named_states():
    s, V = pair_components(SINGLET)
    assert_allclose(s, 1)
    assert_allclose(V, 0, atol=1e-15)
    s, V = pair_components(MIDDLE)
    assert_allclose(s, 0, atol=1e-15)
    assert_allclose(np.abs(V), Z, atol=1e-15)
    s, V = pair_components([1, 0, 0, 0])
    assert_allclose(s, 0, atol=1e-15)
    assert_allclose(V, (X + 1j * Y) * R, atol=1e-15)


@pytest.mark.parametrize("state, expected", [
    (SINGLET, 1), (MIDDLE, 1), ([1, 0, 0, 0], 0), ([0, 1, 0, 0], 0), ([0, 0.8, -0.6, 0], 0.96),
])
def test_concurrence(state, expected):
    assert_allclose(concurrence(state), expected, atol=1e-12)
    assert_allclose(1 / np.cosh(pair_rapidity(state)), expected, atol=1e-12)


def test_components_of_random_states():
    rng = np.random.default_rng(0)
    for _ in range(200):
        state = random_state(rng)
        s, V = pair_components(state)
        assert_allclose(abs(s)**2 + np.sum(abs(V)**2), 1)
        assert_allclose(concurrence(state), abs(s**2 - V @ V))
        # Exchange of the two spins
        s2, V2 = pair_components(np.reshape(state, (2, 2)).T)
        assert_allclose([s2, *V2], [-s, *V], atol=1e-14)
        # The matrix determines the state
        c = np.reshape(state, (2, 2)) / np.linalg.norm(state)
        assert_allclose(pair_from_matrix(pair_matrix(state)), c, atol=1e-14)


def test_products_are_not_entangled():
    for seed in range(50):
        state = product_pair(Spinor.random(seed), Spinor.random(seed + 100))
        assert concurrence(state) < 1e-12


def test_entangled_pair_is_a_transporter():
    rng = np.random.default_rng(1)
    for _ in range(200):
        g = random_rotation(rng)
        state = pair_from_matrix(g) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        assert_allclose(concurrence(state), 1)
        found = pair_rotation(state)
        assert_allclose(found, g if np.trace(g).real > 0 else -g, atol=1e-12)
        s, V = pair_components(pair_from_matrix(g))
        assert_allclose(s.real * pauli(0) + 1j * sum(v.imag * pauli(k + 1) for k, v in enumerate(V)), g,
                        atol=1e-12)
        # The second arrow is reversed, then rotated
        axis = random_axis(rng)
        chances, spinors = measure_first(state, axis)
        assert_allclose(chances, 0.5)
        assert_allclose(spin_direction(spinors[0]), -rotation_matrix(g) @ axis, atol=1e-12)
        assert_allclose(spin_direction(spinors[1]), rotation_matrix(g) @ axis, atol=1e-12)


def test_middle_triplet_is_a_half_turn():
    axis, angle = su2_axis_angle(pair_rotation(MIDDLE))
    assert_allclose(np.abs(axis), Z, atol=1e-12)
    assert_allclose(angle, np.pi)
    a = np.array([0.6, 0.0, 0.8])
    assert_allclose(spin_direction(measure_first(MIDDLE, a)[1][0]), a * [1, 1, -1], atol=1e-12)


def test_partly_entangled_is_not_a_rotation():
    with pytest.raises(ValueError):
        pair_rotation([0, 0.8, -0.6, 0])


def test_pair_acts_as_a_lorentz_transformation():
    rng = np.random.default_rng(2)
    metric = np.diag([1, -1, -1, -1])
    for _ in range(50):
        state, axis = random_state(rng), random_axis(rng)
        c = concurrence(state)
        g = pair_matrix(state)
        L = np.array([[np.trace(pauli(i) @ g @ pauli(j) @ g.conj().T).real / 2
                       for j in range(4)] for i in range(4)]) / c
        assert_allclose(L.T @ metric @ L, metric, atol=1e-9 / c**2)
        chances, spinors = measure_first(state, axis)
        image = L @ np.append(1, -axis)
        assert_allclose(image[0] * c / 2, chances[0])
        assert_allclose(image[1:] / image[0], spin_direction(spinors[0]), atol=1e-9)


def test_axis_spinors():
    rng = np.random.default_rng(3)
    for axis in (*np.eye(3), *-np.eye(3), *(random_axis(rng) for _ in range(20))):
        u = axis_spinors(axis)
        assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-14)
        assert_allclose(np.linalg.det(u), 1)
        assert_allclose(spin_direction(u[:, 0]), axis, atol=1e-14)


def test_faces_give_the_born_rule():
    rng = np.random.default_rng(4)
    for _ in range(100):
        s, axis = Spinor.random(int(rng.integers(1e6))), random_axis(rng)
        up = (1 + spin_direction(s) @ axis) / 2
        assert_allclose(face_weights(s, axis), [up, 1 - up], atol=1e-12)


def test_faces_give_every_joint_probability():
    rng = np.random.default_rng(5)
    states = [SINGLET, MIDDLE, [1, 0, 0, 0], [0, 0.8, -0.6, 0], *(random_state(rng) for _ in range(300))]
    for state in states:
        a, b = random_axis(rng), random_axis(rng)
        faces = joint_from_faces(state, a, b)
        assert_allclose(faces, joint_probabilities(state, a, b), atol=1e-12)
        assert_allclose(faces.sum(), 1)
        # The second spin alone does not reveal the first axis
        assert_allclose(faces.sum(axis=0), joint_from_faces(state, random_axis(rng), b).sum(axis=0),
                        atol=1e-12)


def test_impossible_outcome():
    chances, spinors = measure_first([1, 0, 0, 0], Z)
    assert_allclose(chances, [1, 0], atol=1e-15)
    assert_allclose(spinors[1], 0)
    assert_allclose(joint_from_faces([1, 0, 0, 0], Z, Z), [[1, 0], [0, 0]], atol=1e-15)


def test_bell_combination():
    def axis(degrees):
        return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])

    def e(state, a, b):
        return correlation(joint_from_faces(state, axis(a), axis(b)))

    for state in (SINGLET, MIDDLE):
        total = e(state, 0, 45) + e(state, 0, -45) + e(state, 90, 45) - e(state, 90, -45)
        assert_allclose(abs(total), 2 * np.sqrt(2))


def test_rays_are_spread_evenly_over_the_disc():
    rng = np.random.default_rng(10)
    n = 200_000
    for axis in (Z, -Z, random_axis(rng)):
        points = ray_points(3 * axis, n, rng)
        assert_allclose(np.linalg.norm(points, axis=1), 1)
        height = points @ axis
        assert height.min() >= 0
        # An even spread over the disc: the squared distance from the axis is uniform
        assert_allclose(np.histogram(1 - height**2, 10, (0, 1))[0] / n, 0.1, atol=0.004)
        assert_allclose((points - np.outer(height, axis)).mean(axis=0), 0, atol=0.01)
    assert_allclose(ray_points(X, 5, 3), ray_points(X, 5, 3))


def test_rays_give_the_born_rule():
    rng = np.random.default_rng(11)
    for _ in range(20):
        spin, axis = random_axis(rng), random_axis(rng)
        share = np.mean(ray_points(axis, 200_000, rng) @ spin > 0)
        assert_allclose(share, (1 + spin @ axis) / 2, atol=0.006)


def test_carried_arrows_match_the_first_measurement():
    rng = np.random.default_rng(12)
    for _ in range(50):
        state, axis = pair_from_matrix(random_rotation(rng)), random_axis(rng)
        assert_allclose(carry_points(state, axis), spin_direction(measure_first(state, axis)[1][0]), atol=1e-12)
    assert_allclose(carry_points(SINGLET, np.eye(3)), -np.eye(3), atol=1e-15)


def test_one_landing_point_gives_both_results():
    rng = np.random.default_rng(13)
    for _ in range(20):
        state, (a, b) = pair_from_matrix(random_rotation(rng)), (random_axis(rng), random_axis(rng))
        assert_allclose(joint_from_rays(state, a, 2 * b, 200_000, rng), joint_probabilities(state, a, b), atol=0.006)


def test_rays_need_the_first_axis():
    """Points spread around the first axis pass Bell's limit; evenly spread ones do not."""
    axis = lambda t: np.array([np.sin(np.radians(t)), 0, np.cos(np.radians(t))])
    settings = [(0, 45, 1), (0, -45, 1), (90, 45, 1), (90, -45, -1)]
    shared = sum(sign * correlation(joint_from_rays(SINGLET, axis(a), axis(b), 200_000, 14))
                 for a, b, sign in settings)
    assert_allclose(abs(shared), 2 * np.sqrt(2), atol=0.02)
    points = np.random.default_rng(15).normal(size=(200_000, 3))
    even = sum(sign * np.mean(np.sign(points @ axis(a)) * np.sign(carry_points(SINGLET, points) @ axis(b)))
               for a, b, sign in settings)
    assert_allclose(abs(even), 2, atol=0.02)


def test_rays_need_full_entanglement():
    with pytest.raises(ValueError):
        joint_from_rays(product_pair([1, 0], [0, 1]), X, Z, 10)


def random_spinor(rng):
    return rng.normal(size=2) + 1j * rng.normal(size=2)


def test_light_is_a_triplet_without_its_middle_state():
    rng = np.random.default_rng(31)
    for _ in range(50):
        c = random_spinor(rng)
        c /= np.linalg.norm(c)
        s, V = pair_components(light_pair(c))
        assert_allclose(s, 0, atol=1e-12)
        assert_allclose(V, (c[0] * (X + 1j * Y) + c[1] * (X - 1j * Y)) / np.sqrt(2), atol=1e-12)
        # The point on the Poincaré sphere is given by the Stokes parameters
        ex, ey = V[:2]
        stokes = [abs(ex)**2 - abs(ey)**2, 2 * (ex.conj() * ey).real, 2 * (ex.conj() * ey).imag]
        assert_allclose(spin_direction(c), stokes, atol=1e-12)


def test_height_on_the_poincare_sphere_is_the_speed_of_the_boost():
    rng = np.random.default_rng(32)
    for _ in range(50):
        c = random_spinor(rng)
        point = spin_direction(c)
        assert_allclose(concurrence(light_pair(c)), np.hypot(*point[:2]), atol=1e-12)
        assert_allclose(np.tanh(pair_rapidity(light_pair(c))), abs(point[2]), atol=1e-12)


@pytest.mark.parametrize("degrees", [0, 30, 90, 135])
def test_linear_light_is_a_half_turn(degrees):
    a = np.radians(degrees)
    line = np.array([np.cos(a), np.sin(a), 0])
    c = [np.exp(-1j * a), np.exp(1j * a)]
    assert_allclose(spin_direction(c), [np.cos(2 * a), np.sin(2 * a), 0], atol=1e-12)
    axis, angle = su2_axis_angle(pair_rotation(light_pair(c)))
    assert_allclose(angle, np.pi, atol=1e-7)
    assert_allclose(abs(axis @ line), 1, atol=1e-7)
    points = triplet_points(light_pair(c))
    assert_allclose(np.abs(points @ line), 1, atol=1e-7)
    assert_allclose(points[0], -points[1], atol=1e-7)


def test_polarizer_is_a_measurement_on_the_poincare_sphere():
    rng = np.random.default_rng(33)
    for _ in range(50):
        c, a = random_spinor(rng), rng.uniform(0, np.pi)
        V = pair_components(light_pair(c))[1]
        passed = abs(V @ [np.cos(a), np.sin(a), 0]) ** 2
        axis = np.array([np.cos(2 * a), np.sin(2 * a), 0])
        assert_allclose(face_weights(c, axis)[0], passed, atol=1e-12)


def test_triplet_points_are_the_two_arrows():
    rng = np.random.default_rng(34)
    for _ in range(50):
        xi, zeta = random_spinor(rng), random_spinor(rng)
        state = product_pair(xi, zeta) + product_pair(zeta, xi)
        arrows = np.array([spin_direction(xi), spin_direction(zeta)])
        points = triplet_points(state)
        if np.linalg.norm(points[0] - arrows[0]) > np.linalg.norm(points[1] - arrows[0]):
            points = points[::-1]
        assert_allclose(points, arrows, atol=1e-7)
        # Entanglement depends only on the angle between them
        cosine = arrows[0] @ arrows[1]
        assert_allclose(concurrence(state), (1 - cosine) / (3 + cosine), atol=1e-12)


def test_triplet_points_of_light():
    assert_allclose(triplet_points(light_pair([1, 0])), [Z, Z], atol=1e-7)
    assert_allclose(triplet_points(light_pair([0, 1])), [-Z, -Z], atol=1e-7)
    assert_allclose(np.abs(triplet_points(MIDDLE)), [Z, Z], atol=1e-7)
    rng = np.random.default_rng(35)
    for _ in range(50):
        c = random_spinor(rng)
        first, second = triplet_points(light_pair(c))
        assert_allclose(first * [-1, -1, 1], second, atol=1e-12)
        height = first[2]
        assert_allclose(spin_direction(c)[2], 2 * height / (1 + height**2), atol=1e-12)
        # The foci of the ellipse lie below the tips
        V = pair_components(light_pair(c))[1]
        V = V * np.exp(-0.5j * np.angle(V @ V))
        long, short = np.linalg.norm(V.real), np.linalg.norm(V.imag)
        focus = np.sqrt(long**2 - short**2) / long**2 * V.real
        assert_allclose(np.abs(first[:2]), np.abs(focus[:2]), atol=1e-9)


def test_triplet_points_need_a_triplet():
    for state in (SINGLET, product_pair([1, 0], [0, 1])):
        with pytest.raises(ValueError):
            triplet_points(state)


@pytest.mark.parametrize("c, turns", [([1, 0], 1), ([0, 1], -1), ([1, 1], 0), ([1, 0.4j], 1)])
def test_plot_polarization(c, turns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_polarization

    ax = plot_polarization(c)
    path = np.array(ax.lines[0].get_data_3d())
    assert_allclose(np.linalg.norm(path, axis=0).max(), 1, atol=1e-3)
    area = trapezoid(path[0] * np.gradient(path[1]) - path[1] * np.gradient(path[0]))
    assert np.sign(np.round(area, 6)) == turns
    plt.close("all")


@pytest.mark.parametrize("c", [[0, 0], [1, 0, 0]])
def test_invalid_polarization_leaves_no_figure(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_polarization

    plt.close("all")
    with pytest.raises(ValueError):
        plot_polarization(c)
    assert not plt.get_fignums()


def current(out, spinor, chirality):
    """``o†σᵘi`` with unit spinors; the left-handed one has reversed space components."""
    out, spinor = out / np.linalg.norm(out), spinor / np.linalg.norm(spinor)
    return np.array([np.vdot(out, pauli(k) @ spinor) for k in range(4)]) * [1, *[chirality] * 3]


@pytest.mark.parametrize("first, second", [(1, 1), (-1, -1), (1, -1), (-1, 1)])
def test_exchange_only_compares_spinors(first, second):
    rng = np.random.default_rng(36)
    metric = np.array([1, -1, -1, -1])
    for _ in range(50):
        i1, i2, o1, o2 = (random_spinor(rng) for _ in range(4))
        expected = np.sum(metric * current(o1, i1, first) * current(o2, i2, second))
        amplitude = exchange_amplitude(i1, i2, o1, o2, first == second)
        assert_allclose(amplitude, expected, atol=1e-12)
        # Its square is four times the product of two face areas
        if first == second:
            shares = face_weights(i1, spin_direction(i2))[1] * face_weights(o1, spin_direction(o2))[1]
        else:
            shares = face_weights(i2, spin_direction(o1))[0] * face_weights(i1, spin_direction(o2))[0]
        assert_allclose(abs(amplitude) ** 2, 4 * shares, atol=1e-12)


@pytest.mark.parametrize("degrees", [20, 90, 150])
def test_exchange_matches_the_dirac_matrices(degrees):
    zero = np.zeros((2, 2))
    gamma = [np.block([[zero, pauli(0)], [pauli(0), zero]])]
    gamma += [np.block([[zero, pauli(k)], [-pauli(k), zero]]) for k in (1, 2, 3)]
    metric = np.array([1, -1, -1, -1])
    n = np.array([np.sin(np.radians(degrees)), 0, np.cos(np.radians(degrees))])
    p1, p2, q1, q2 = (sum(g * c for g, c in zip(gamma, metric * np.array([1, *v]))) for v in (Z, -Z, n, -n))
    traces = [[np.trace(out @ a @ p @ b) for a in gamma for b in gamma] for out, p in ((q1, p1), (q2, p2))]
    expected = np.sum(np.outer(metric, metric).ravel() * traces[0] * np.array(traces[1])).real

    # Right-handed spins point along the motion, left-handed ones against it
    def strength(one, two):
        spins = [axis_spinors(v)[:, 0] for v in (one * Z, -two * Z, one * n, -two * n)]
        return abs(exchange_amplitude(*spins, one == two)) ** 2

    total = sum(strength(one, two) for one in (1, -1) for two in (1, -1))
    # Spinors of energy 1 have length √2, so each of the two currents doubles
    assert_allclose(16 * total, expected, rtol=1e-12)
    assert_allclose(total, 8 * (1 + np.cos(np.radians(degrees) / 2) ** 4), rtol=1e-12)


@pytest.mark.parametrize("same", [True, False])
def test_plot_exchange(same):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_exchange

    ends = [line.get_xydata()[[0, -1]] for line in plot_exchange(same).lines[-2:]]
    for start, end in ends:
        assert np.sign(start[0]) == -np.sign(end[0])              # between the two particles
        assert (np.sign(start[1]) == np.sign(end[1])) == same     # both arrive or both leave
    plt.close("all")


def test_invalid_input():
    for call in (lambda: concurrence(np.zeros(4)), lambda: concurrence([1, 0, 0])):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("degrees", [0, 60, 90, 180])
def test_plots_draw_the_face_areas(degrees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_directions, plot_face_areas, plot_measurement_faces

    b = np.array([np.sin(np.radians(degrees)), 0, np.cos(np.radians(degrees))])
    ax = plot_face_areas(Z, b)
    shares = [int(t.get_text().split("\n")[1][:-1]) for t in ax.texts]
    assert_allclose(shares, 100 * face_weights([1, 0], b), atol=0.51)
    plot_measurement_faces(Z, b)
    plot_directions([Z, b], ["black", "gray"], ["a", "b"])
    plt.close("all")


@pytest.mark.parametrize("degrees", [0, 60, 90, 150, 180])
def test_plots_draw_the_rays(degrees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_ray_disc, plot_ray_side

    spin = np.array([np.sin(np.radians(degrees)), 0, np.cos(np.radians(degrees))])
    points = ray_points(Z, 50, 16)
    ax = plot_ray_disc(spin, Z, points)
    shares = [int(t.get_text().split("\n")[1][:-1]) for t in ax.texts]
    assert_allclose(shares, 100 * face_weights([np.cos(np.radians(degrees) / 2), np.sin(np.radians(degrees) / 2)], Z),
                    atol=0.51)
    # The shaded part and the colored dots agree with the share
    areas = [abs(trapezoid(*path.vertices.T)) for c in ax.collections[:2] for path in c.get_paths()]
    assert_allclose(areas[0] / np.pi, (1 + spin @ Z) / 2, atol=0.01)
    plot_ray_side(spin, Z, points)
    plot_ray_side(spin, -Z, points, up=Z)
    plt.close("all")
