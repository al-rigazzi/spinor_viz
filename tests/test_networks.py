"""
Tests for spinor_viz.networks module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.networks import (
    antisymmetric_state,
    breaking_points,
    link_strength,
    linked_sets,
    loop_chance,
    loop_rotation,
    measure_spin,
    negativity,
    pair_concurrence,
    ring_state,
    simplex_outcomes,
    simplex_points,
    stays_linked,
    tetrahedron,
    three_tangle,
)
from spinor_viz.pairs import (
    concurrence,
    pair_from_matrix,
    pair_rapidity,
    pair_rotation,
    spin_direction,
    measure_first,
)
from spinor_viz.transport import su2_axis_angle, transporter

Z = np.array([0, 0, 1])


def basis(*spins):
    state = np.zeros((2,) * len(spins))
    state[spins] = 1
    return state


GHZ = basis(0, 0, 0) + basis(1, 1, 1)
W = basis(0, 0, 1) + basis(0, 1, 0) + basis(1, 0, 0)


def random_state(rng, spins):
    return rng.normal(size=(2,) * spins) + 1j * rng.normal(size=(2,) * spins)


def random_axis(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def random_rotation(rng):
    return transporter(*(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))))


def direction(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


PATTERNS = [
    [(0, 1)],
    [(0, 1), (0, 2)],
    [(0, 1), (0, 2), (1, 2)],
    [(0, 1, 2)],
    [(0, 1, 2), (0, 1)],
    [(0, 1, 2), (0, 1, 3), (2, 3)],
]


def test_linked_sets_of_known_patterns():
    assert linked_sets(PATTERNS[1]) == {(0, 1), (0, 2), (0, 1, 2)}
    assert linked_sets(PATTERNS[2]) == {(0, 1), (0, 2), (1, 2), (0, 1, 2)}
    assert linked_sets(PATTERNS[3]) == {(0, 1, 2)}
    assert linked_sets(PATTERNS[5]) == {(2, 3), (0, 1, 2), (0, 1, 3), (0, 1, 2, 3)}


@pytest.mark.parametrize("links", PATTERNS[:5])
@pytest.mark.parametrize("rotated", [False, True])
def test_states_follow_the_rings(links, rotated):
    from itertools import combinations
    rng = np.random.default_rng(0)
    rotations = [[random_rotation(rng) for _ in link] for link in links] if rotated else None
    state = ring_state(links, rotations)
    expected = linked_sets(links)
    for size in range(2, state.ndim + 1):
        for kept in combinations(range(state.ndim), size):
            assert stays_linked(state, kept) == (kept in expected)


def test_four_rings_follow_the_pattern():
    links = PATTERNS[5]
    state = ring_state(links)
    for kept in [(0, 1), (0, 2), (2, 3), (0, 1, 2), (0, 2, 3), (0, 1, 2, 3)]:
        assert stays_linked(state, kept) == (kept in linked_sets(links))


def test_negativity_of_known_states():
    assert_allclose(negativity(pair_from_matrix(np.eye(2)), [0], [1]), 0.5)
    assert_allclose(negativity(basis(0, 1), [0], [1]), 0, atol=1e-12)
    assert_allclose(negativity(GHZ, [0], [1]), 0, atol=1e-12)
    assert_allclose(negativity(GHZ, [0], [1, 2]), 0.5)
    assert negativity(W, [0], [1]) > 0.2


def test_third_spin_of_ghz_is_a_dial():
    rng = np.random.default_rng(1)
    for _ in range(50):
        theta, phi = np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi)
        chances, pairs = measure_spin(GHZ, 2, direction(theta, phi))
        assert_allclose(chances, 0.5)
        for pair in pairs:
            assert_allclose(concurrence(pair), np.sin(theta), atol=1e-12)
            assert_allclose(pair_rapidity(pair), abs(np.log(np.tan(theta / 2))), atol=1e-9)


def test_dial_turns_a_mirror_at_half_the_angle():
    for phi in np.radians([0, 60, 150, 280]):
        _, pairs = measure_spin(GHZ, 2, direction(np.pi / 2, phi))
        for pair, plane in zip(pairs, (-phi / 2, -phi / 2 - np.pi / 2)):
            normal = np.array([-np.sin(plane), np.cos(plane), 0])
            images = [spin_direction(measure_first(pair, a)[1][0]) for a in np.eye(3)]
            assert_allclose(images, np.eye(3) - 2 * np.outer(normal, normal), atol=1e-12)


def test_link_strength_matches_the_measurement():
    rng = np.random.default_rng(2)
    state = random_state(rng, 3)
    axes = np.array([random_axis(rng) for _ in range(20)])
    chances, strengths = link_strength(state, axes)
    for axis, chance, strength in zip(axes, chances, strengths):
        p, pairs = measure_spin(state, 2, axis)
        assert_allclose([chance, strength], [p[0], concurrence(pairs[0])], atol=1e-12)


def test_breaking_points():
    points = breaking_points(GHZ)
    assert_allclose(np.sort(points[:, 2]), [-1, 1])
    assert_allclose(breaking_points(W), [-Z, -Z], atol=1e-7)
    assert_allclose([three_tangle(GHZ), three_tangle(W)], [1, 0], atol=1e-12)
    rng = np.random.default_rng(3)
    for _ in range(50):
        state = random_state(rng, 3)
        assert_allclose(link_strength(state, breaking_points(state))[1], 0, atol=1e-7)
    with pytest.raises(ValueError):
        breaking_points(basis(0, 0, 0) + basis(0, 1, 1))


def test_breaking_points_are_opposite_to_the_two_arrows():
    """The state aaa + bbb breaks when the third spin is found opposite to a or b."""
    for angle in np.radians([20, 90, 180]):
        a, b = ([np.cos(s * angle / 4), np.sin(s * angle / 4)] for s in (1, -1))
        cube = lambda s: np.einsum("i,j,k->ijk", s, s, s)
        points = breaking_points(cube(a) + cube(b))
        arrows = -np.array([spin_direction(a), spin_direction(b)])
        order = np.argsort(points[:, 0]), np.argsort(arrows[:, 0])
        assert_allclose(points[order[0]], arrows[order[1]], atol=1e-7)


def test_monogamy_of_three_spins():
    """Coffman, Kundu and Wootters: what is shared with 1 and 2, plus the tangle, is all of it."""
    rng = np.random.default_rng(4)
    for _ in range(50):
        state = random_state(rng, 3)
        state = state / np.linalg.norm(state)
        m = state.reshape(2, 4)
        whole = 4 * np.linalg.det(m @ m.conj().T).real
        parts = pair_concurrence(state, 0, 1) ** 2 + pair_concurrence(state, 0, 2) ** 2
        assert_allclose(parts + three_tangle(state), whole, atol=1e-10)
        assert min(pair_concurrence(state, i, j) for i, j in ((0, 1), (0, 2), (1, 2))) <= 2 / 3


@pytest.mark.parametrize("spins", [2, 3, 4, 6])
def test_shared_link_has_strength_two_over_n(spins):
    state = sum(basis(*(int(k == j) for k in range(spins))) for j in range(spins))
    for pair in ((0, 1), (0, spins - 1)):
        assert_allclose(pair_concurrence(state, *pair), 2 / spins)


def test_transporters_multiply_at_a_corner():
    rng = np.random.default_rng(5)
    singlet = pair_from_matrix(np.eye(2))
    for _ in range(50):
        g, h = random_rotation(rng), random_rotation(rng)
        joined = np.einsum("ij,jk,kl->il", pair_from_matrix(g), singlet.conj(), pair_from_matrix(h))
        assert_allclose(np.linalg.norm(joined) ** 2, 0.25)
        overlap = np.trace(pair_rotation(joined).conj().T @ loop_rotation([g, h])) / 2
        assert_allclose(abs(overlap), 1)


@pytest.mark.parametrize("edges", [2, 3, 5])
def test_loop_keeps_only_its_total_rotation(edges):
    rng = np.random.default_rng(edges)
    for _ in range(30):
        g = [random_rotation(rng) for _ in range(edges)]
        _, angle = su2_axis_angle(loop_rotation(g))
        chance = loop_chance(g)
        assert_allclose(chance, 4.0 ** (1 - edges) * np.cos(angle / 2) ** 2, atol=1e-12)
        u = [random_rotation(rng) for _ in range(edges)]
        turned = [u[(k + 1) % edges] @ g[k] @ u[k].conj().T for k in range(edges)]
        assert_allclose(loop_chance(turned), chance, atol=1e-12)


def test_tetrahedron_has_the_given_faces():
    rng = np.random.default_rng(6)
    for _ in range(50):
        arrows = rng.normal(size=(3, 3))
        arrows = np.vstack([arrows, -arrows.sum(axis=0)])
        vertices = tetrahedron(arrows)
        assert_allclose(vertices.sum(axis=0), 0, atol=1e-9)
        for k in range(4):
            a, b, c = np.delete(vertices, k, axis=0)
            normal = np.cross(b - a, c - a) / 2
            normal *= np.sign(normal @ (a - vertices[k]))
            assert_allclose(normal, arrows[k], atol=1e-9)
    with pytest.raises(ValueError):
        tetrahedron(np.eye(4)[:, :3])
    with pytest.raises(ValueError):
        tetrahedron([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])


@pytest.mark.parametrize("levels", [2, 3, 5])
def test_simplex_gives_the_born_rule(levels):
    rng = np.random.default_rng(levels)
    amplitudes = rng.normal(size=levels) + 1j * rng.normal(size=levels)
    p = np.abs(amplitudes) ** 2 / np.linalg.norm(amplitudes) ** 2
    results = simplex_outcomes(p, simplex_points(levels, 200_000, rng))
    assert_allclose(np.bincount(results, minlength=levels) / 200_000, p, atol=0.005)


def test_simplex_parts_and_certain_results():
    assert set(simplex_outcomes([0, 1, 0], simplex_points(3, 1000, 7))) == {1}
    corners = np.array([[0, 1], [-1, 0], [1, 0]])
    p = np.array([0.5, 0.3, 0.2])
    area = lambda t: abs(np.linalg.det(t[1:] - t[0])) / 2
    parts = [area(np.vstack([p @ corners, np.delete(corners, k, axis=0)])) for k in range(3)]
    assert_allclose(np.array(parts) / area(corners), p)


def test_antisymmetric_state_stays_linked_along_every_direction():
    assert_allclose(antisymmetric_state(2), pair_from_matrix(np.eye(2)))
    state, rng = antisymmetric_state(3), np.random.default_rng(8)
    for _ in range(30):
        v = rng.normal(size=3) + 1j * rng.normal(size=3)
        left = np.tensordot(state, v.conj() / np.linalg.norm(v), (2, 0))
        assert_allclose(np.linalg.svd(left, compute_uv=False), np.sqrt([1 / 6, 1 / 6, 0]), atol=1e-12)
    assert stays_linked(state, (0, 1))


def test_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import plot_link_map, plot_rings, plot_simplex

    gaps = {0: 2, 1: 4, 2: 6, 3: 6}   # one hidden arc per crossing, and one more piece per gap
    for k, links in enumerate(PATTERNS[:4]):
        ax = plot_rings(links, labels="abc")
        assert len(ax.lines) == gaps[k]
        plot_rings(links, cut=0)
        shifted = plot_rings([[ring + 1 for ring in link] for link in links])
        for line, same in zip(ax.lines, shifted.lines):
            assert_allclose(line.get_xydata(), same.get_xydata())
    with pytest.raises(ValueError):
        plot_rings(PATTERNS[4])
    with pytest.raises(ValueError):
        plot_rings([(0, 1), (2, 3)])
    ax = plot_link_map(GHZ)
    assert_allclose(np.sort(ax.collections[-1].get_offsets()[:, 1]), [-np.pi / 2, np.pi / 2])
    ax = plot_simplex([0.5, 0.3, 0.2], simplex_points(3, 100, 9))
    assert [t.get_text() for t in ax.texts] == ["1\n50%", "2\n30%", "3\n20%"]
    plt.close("all")


def test_invalid_input():
    for call in (
        lambda: ring_state([]),
        lambda: ring_state([(0, 0)]),
        lambda: breaking_points(np.ones(4)),
        lambda: three_tangle(np.zeros(8)),
        lambda: stays_linked(GHZ, [0]),
        lambda: stays_linked(GHZ, [0, 0]),
    ):
        with pytest.raises(ValueError):
            call()
