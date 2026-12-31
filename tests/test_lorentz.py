"""
Tests for spinor_viz.lorentz module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from spinor_viz.compton import compton_momenta
from spinor_viz.core import pauli
from spinor_viz.lorentz import (
    frame_transporter,
    lorentz_generator,
    lorentz_matrix,
    lorentz_screw,
    screw_generator,
    screw_matrix,
    screw_trace,
    spin_frame,
)
from spinor_viz.momentum import momentum_matrix, null_momentum, split_momentum
from spinor_viz.pairs import spin_direction
from spinor_viz.transport import (
    charge_conjugate,
    pencil_angle,
    ray_transporter,
    su2_axis_angle,
    transporter,
)

METRIC = np.diag([1, -1, -1, -1])


def random_matrix(rng):
    return rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))


def random_spinor(rng):
    s = rng.normal(size=2) + 1j * rng.normal(size=2)
    return s / np.linalg.norm(s)


def bracket(x, y):
    return x[0] * y[1] - x[1] * y[0]


def light(spinor):
    k = null_momentum(spinor)
    return np.append(np.linalg.norm(k), k)


def test_frame_is_normalized_and_keeps_directions():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = random_matrix(rng)
        f = spin_frame(q)
        assert_allclose(bracket(*f.T), 1)
        assert_allclose(spin_frame(f), f)
        for a, b in zip(q.T, f.T):
            assert_allclose(spin_direction(a), spin_direction(b), atol=1e-12)


def test_transporter_carries_both_spinors():
    """It is the formula of the paper, g = -o'<ι, ·> + ι'<o, ·>."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        first, second, third = (spin_frame(random_matrix(rng)) for _ in range(3))
        g = frame_transporter(first, second)
        assert_allclose(g @ first, second, atol=1e-9)
        assert_allclose(np.linalg.det(g), 1, atol=1e-9)
        (o, i), (o2, i2) = first.T, second.T
        x = random_spinor(rng)
        assert_allclose(g @ x, -o2 * bracket(i, x) + i2 * bracket(o, x), atol=1e-9)
        assert_allclose(frame_transporter(second, third) @ g, frame_transporter(first, third), atol=1e-8)


def test_one_spinor_is_enough_for_a_rotation():
    rng = np.random.default_rng(2)
    for _ in range(50):
        a, b = random_spinor(rng), random_spinor(rng)
        frames = [np.column_stack([s, -charge_conjugate(s)]) for s in (a, b)]
        assert_allclose(frame_transporter(*frames), transporter(a, b), atol=1e-12)


def test_one_spinor_is_not_enough_for_a_lorentz_transformation():
    """Frames that share their first spinor differ by a null rotation."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        o, i = spin_frame(random_matrix(rng)).T
        b = rng.normal() + 1j * rng.normal()
        g = frame_transporter(np.column_stack([o, i]), np.column_stack([o, i + b * o]))
        assert_allclose(g @ o, o, atol=1e-9)
        assert np.abs(g - np.eye(2)).max() > 1e-3
        assert_allclose(lorentz_screw(g)[2], [spin_direction(o)] * 2, atol=1e-5)


@pytest.mark.parametrize("shear", [3, 1, 1e-2, 1e-4, 1e-6])
def test_null_rotations_are_exact(shear):
    """Rounding does not split the single ray in two, even for a small shear."""
    rng = np.random.default_rng(9)
    for sign in (1, -1) * 50:
        o = random_spinor(rng)
        frame = np.column_stack([o, -charge_conjugate(o)])
        g = sign * frame @ np.array([[1, shear], [0, 1]]) @ frame.conj().T
        rapidity, angle, rays = lorentz_screw(g)
        assert rapidity == angle == 0
        assert_allclose(rays, [spin_direction(o)] * 2, atol=1e-13 * (1 + 1 / shear))


def test_small_boosts_are_not_null_rotations():
    for eta in (1e-3, 1e-6, 1e-9):
        rapidity, angle, rays = lorentz_screw(np.diag([np.exp(eta / 2), np.exp(-eta / 2)]))
        assert_allclose([rapidity, angle], [eta, 0], rtol=1e-6)
        assert_allclose(rays, [[0, 0, 1], [0, 0, -1]], atol=1e-6)


def test_lorentz_matrix():
    rng = np.random.default_rng(4)
    for _ in range(50):
        g, h = spin_frame(random_matrix(rng)), spin_frame(random_matrix(rng))
        m = lorentz_matrix(g)
        size = np.abs(m).max() ** 2
        assert_allclose(m.T @ METRIC @ m, METRIC, atol=1e-12 * size)
        assert m[0, 0] >= 1
        assert_allclose(np.linalg.det(m), 1, atol=1e-10 * size)
        assert_allclose(lorentz_matrix(-g), m)
        assert_allclose(lorentz_matrix(3j * g), m)
        assert_allclose(lorentz_matrix(h @ g), lorentz_matrix(h) @ m, rtol=1e-8, atol=1e-8 * size)


def test_lorentz_matrix_moves_momenta():
    rng = np.random.default_rng(5)
    for _ in range(50):
        g, s = spin_frame(random_matrix(rng)), random_spinor(rng)
        assert_allclose(lorentz_matrix(g) @ light(s), light(g @ s), atol=1e-9)
        p = rng.normal(size=3)
        energy = np.linalg.norm(p) + rng.random()
        moved = lorentz_matrix(g) @ np.append(energy, p)
        assert_allclose(momentum_matrix(moved[0], moved[1:]), g @ momentum_matrix(energy, p) @ g.conj().T, atol=1e-9)


def test_rotations_turn_the_bloch_vector():
    rng = np.random.default_rng(6)
    for _ in range(50):
        a, b, s = (random_spinor(rng) for _ in range(3))
        g = transporter(a, b)
        m = lorentz_matrix(g)
        assert_allclose(m[0], [1, 0, 0, 0], atol=1e-12)
        assert_allclose(m[1:, 1:] @ spin_direction(s), spin_direction(g @ s), atol=1e-12)
        axis, full = su2_axis_angle(g)
        rapidity, angle, rays = lorentz_screw(g)
        assert_allclose(rapidity, 0, atol=1e-9)
        assert_allclose(angle, min(full, 2 * np.pi - full), atol=1e-9)
        assert_allclose(rays, np.outer([1, -1], axis if full <= np.pi else -axis), atol=1e-7)


def test_frames_of_a_massive_particle_give_its_boost():
    rng = np.random.default_rng(7)
    for _ in range(50):
        velocity = rng.normal(size=3)
        velocity *= rng.uniform(0.05, 0.95) / np.linalg.norm(velocity)
        at_rest, moving = (compton_momenta(0.7, 1.1, velocity=v) for v in (None, velocity))
        axis = velocity / np.linalg.norm(velocity)
        up = spin_frame(split_momentum(moving[0][0], moving[0][1:])[0])
        unit = up / np.linalg.norm(up, axis=0)
        g = frame_transporter(unit, up)
        for before, after in zip(at_rest, moving):
            assert_allclose(lorentz_matrix(g) @ before, after, atol=1e-9)
        rapidity, angle, rays = lorentz_screw(g)
        assert_allclose(rapidity, np.arctanh(np.linalg.norm(velocity)), atol=1e-9)
        assert_allclose(angle, 0, atol=1e-9)
        assert_allclose(rays, [axis, -axis], atol=1e-7)


def test_screw_finds_boost_turn_and_rays():
    rng = np.random.default_rng(8)
    for _ in range(100):
        frame = spin_frame(random_matrix(rng))
        eta, turn = rng.uniform(0.1, 3), rng.uniform(-3, 3)
        half = np.exp((eta - 1j * turn) / 2)
        g = frame @ np.diag([half, 1 / half]) @ np.linalg.inv(frame)
        rapidity, angle, rays = lorentz_screw(g)
        assert_allclose([rapidity, angle], [eta, turn], atol=1e-7)
        assert_allclose(rays, [spin_direction(s) for s in frame.T], atol=1e-6)
        m = lorentz_matrix(g)
        for ray, sign in zip(rays, (1, -1)):
            k = np.append(1, ray)
            assert_allclose(m @ k, np.exp(sign * eta) * k, atol=1e-6 * np.abs(m).max())
        assert_allclose(lorentz_screw(-g)[1], angle, atol=1e-7)


def test_screw_of_simple_cases():
    boost = np.diag([np.exp(0.4), np.exp(-0.4)])
    rapidity, angle, rays = lorentz_screw(boost)
    assert_allclose([rapidity, angle], [0.8, 0], atol=1e-12)
    assert_allclose(rays, [[0, 0, 1], [0, 0, -1]], atol=1e-12)
    quarter = np.cos(np.pi / 4) * np.eye(2) - 1j * np.sin(np.pi / 4) * pauli(1)
    rapidity, angle, rays = lorentz_screw(quarter)
    assert_allclose([rapidity, angle], [0, np.pi / 2], atol=1e-12)
    assert_allclose(rays, [[1, 0, 0], [-1, 0, 0]], atol=1e-12)
    assert_allclose(lorentz_screw(1j * pauli(3))[1], np.pi)
    for g in (np.eye(2), -np.eye(2), 2j * np.eye(2)):
        rapidity, angle, rays = lorentz_screw(g)
        assert rapidity == angle == 0 and not rays.any()


@pytest.mark.parametrize("tiny", [1e-11, 1e-10, 1e-8, 1e-3])
@pytest.mark.parametrize("boost, turn", [(1, 0), (1, 0.5), (1, -0.5), (0.5, 1), (0.1, -1), (0, 1)])
def test_tiny_screws_keep_the_order_of_the_rays(tiny, boost, turn):
    """Light along the first ray gains energy, however small the boost is."""
    frame = np.array([[1, 0.3j], [0.2, 1]])
    frame = frame / np.sqrt(np.linalg.det(frame))
    rapidity, angle, rays = lorentz_screw(screw_matrix(frame, tiny * (boost - 1j * turn)))
    assert_allclose([rapidity / tiny, angle / tiny], [boost, turn], atol=1e-3)
    assert (rapidity == 0) == (boost == 0)
    assert_allclose(rays, [spin_direction(s) for s in frame.T], atol=1e-3)


def test_columns_are_the_tetrad_of_the_frame():
    """t, x, y, z from the null vectors l = oō, n = ιῑ, m = oῑ, as in the paper."""
    rng = np.random.default_rng(10)
    sigma = [pauli(k) for k in range(4)]
    for _ in range(20):
        o, i = spin_frame(random_matrix(rng)).T
        l, n, m = (np.array([a.conj() @ s @ b for s in sigma]) for a, b in ((o, o), (i, i), (o, i)))
        tetrad = np.column_stack([(l + n) / 2, m.real, -m.imag, (l - n) / 2])
        assert_allclose(lorentz_matrix(np.column_stack([o, i])), tetrad, atol=1e-12 * np.abs(tetrad).max())


def test_screw_generator_is_the_formula_of_the_paper():
    """K = -o<ι, ·> - ι<o, ·>, with K² = 1 and no trace."""
    rng = np.random.default_rng(11)
    for _ in range(30):
        frame = spin_frame(random_matrix(rng))
        o, i = frame.T
        k = screw_generator(frame)
        for x in (o, i, random_spinor(rng)):
            assert_allclose(k @ x, -o * bracket(i, x) - i * bracket(o, x), atol=1e-10)
        assert_allclose(k @ k, np.eye(2), atol=1e-9)
        assert_allclose(np.trace(k), 0, atol=1e-10)
        scaled = frame @ np.diag(random_spinor(rng))
        assert_allclose(screw_generator(scaled), k, atol=1e-9)


def test_screws_form_a_group_with_the_given_boost_and_turn():
    rng = np.random.default_rng(12)
    for _ in range(50):
        frame = random_matrix(rng)
        v, w = rng.uniform(-1, 1, 2) + 1j * rng.uniform(-1, 1, 2)
        product = screw_matrix(frame, v) @ screw_matrix(frame, w)
        assert_allclose(product, screw_matrix(frame, v + w), atol=1e-9)
        assert_allclose(screw_matrix(frame, w + 2j * np.pi), -screw_matrix(frame, w), atol=1e-9)
        w = abs(w.real) + 1j * w.imag
        rapidity, angle, rays = lorentz_screw(screw_matrix(frame, w))
        assert_allclose([rapidity, angle], [w.real, -w.imag], atol=1e-9)
        assert_allclose(rays, [spin_direction(s) for s in frame.T], atol=1e-8)


def test_all_transformations_between_two_pairs_of_rays():
    """g D_w carries rays to rays, and nothing else does."""
    rng = np.random.default_rng(13)
    for _ in range(30):
        start, end = random_matrix(rng), random_matrix(rng)
        w = complex(*rng.normal(size=2))
        moved = frame_transporter(start, end) @ screw_matrix(start, w) @ start
        for a, b in zip(moved.T, end.T):
            assert_allclose(spin_direction(a), spin_direction(b), atol=1e-9)
        # Any other choice of sizes and phases is a member of the family
        other = frame_transporter(start, end @ np.diag(np.exp(random_spinor(rng))))
        rest = np.linalg.inv(frame_transporter(start, end)) @ other
        w = 2 * np.log((rest @ start[:, 0])[0] / start[0, 0])
        assert_allclose(rest, screw_matrix(start, w), atol=1e-9)


def test_angle_law():
    rng = np.random.default_rng(14)
    for _ in range(50):
        start, end = random_matrix(rng), random_matrix(rng)
        w = complex(*rng.normal(size=2))
        a, b = screw_trace(start, end)
        rapidity, angle, _ = lorentz_screw(frame_transporter(start, end) @ screw_matrix(start, w))
        law = a * np.cosh(w / 2) + b * np.sinh(w / 2)
        found = np.cosh((rapidity - 1j * angle) / 2)
        assert min(abs(law - found), abs(law + found)) < 1e-9 * max(1, abs(law))
        o, i, o2, i2 = *spin_frame(start).T, *spin_frame(end).T
        assert_allclose([a, b], [(bracket(o, i2) - bracket(i, o2)) / 2,
                                 -(bracket(o, i2) + bracket(i, o2)) / 2])


def test_turns_of_rotations_are_the_pencil_of_su2():
    """For unit spinors, w = 2iβ is the family of ray_transporter, and B is imaginary."""
    rng = np.random.default_rng(15)
    for _ in range(30):
        s, t = random_spinor(rng), random_spinor(rng)
        t = t * np.exp(-1j * np.angle(np.vdot(s, t)))
        start, end = (np.column_stack([x, -charge_conjugate(x)]) for x in (s, t))
        beta = rng.uniform(-3, 3)
        turned = frame_transporter(start, end) @ screw_matrix(start, 2j * beta)
        assert_allclose(turned, ray_transporter(s, t, beta), atol=1e-12)
        a, b = screw_trace(start, end)
        assert_allclose([a, b], [np.vdot(s, t).real, 0], atol=1e-12)
        between = np.arccos(np.clip(spin_direction(s) @ spin_direction(t), -1, 1))
        assert_allclose(np.cos(pencil_angle(between, beta) / 2), a.real * np.cos(beta), atol=1e-9)


def test_generator_of_a_field_moves_a_charge():
    """The exponential of ½(E + iB)·σ solves the equation of motion."""
    rng = np.random.default_rng(16)
    for _ in range(10):
        electric, magnetic = rng.normal(size=(2, 3)) / 2
        field = np.zeros((4, 4))
        field[1:, 0] = electric
        field[1, 2], field[2, 3], field[3, 1] = -magnetic[2], -magnetic[0], -magnetic[1]
        field = field - field.T
        a = lorentz_generator(field)
        assert_allclose(a, sum((e + 1j * b) * pauli(k + 1) / 2
                               for k, (e, b) in enumerate(zip(electric, magnetic))))
        assert_allclose(lorentz_matrix(expm(a)), expm(field @ METRIC), atol=1e-10)

        def force(_, u):
            return np.append(electric @ u[1:], u[0] * electric + np.cross(u[1:], magnetic))

        velocity = rng.normal(size=3)
        start = np.append(np.sqrt(1 + velocity @ velocity), velocity)
        end = solve_ivp(force, (0, 1.5), start, rtol=1e-10, atol=1e-12).y[:, -1]
        assert_allclose(lorentz_matrix(expm(1.5 * a)) @ start, end, rtol=1e-7, atol=1e-7)


def test_invalid_input():
    with pytest.raises(ValueError):
        lorentz_generator(np.eye(4))
    with pytest.raises(ValueError):
        lorentz_generator(np.zeros((3, 3)))
    electric = np.zeros((4, 4), dtype=complex)
    electric[1, 0], electric[0, 1] = 1, -1
    assert_allclose(lorentz_generator(electric), pauli(1) / 2)
    with pytest.raises(ValueError):
        lorentz_generator(1j * electric)
    with pytest.raises(ValueError):
        screw_matrix(np.ones((2, 2)), 1.0)
    for bad in (np.ones((2, 2)), np.zeros((2, 2)), np.ones(4), np.eye(3)):
        with pytest.raises(ValueError):
            spin_frame(bad)
