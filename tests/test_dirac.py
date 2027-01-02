"""Tests for Dirac spinors as pairs of light rays."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from spinor_viz import (
    charge_conjugate,
    dirac_bilinears,
    dirac_frame,
    dirac_matrix,
    dirac_spinor,
    frame_transporter,
    invariant_mass_squared,
    lorentz_generator,
    lorentz_matrix,
    lounesto_class,
    minkowski,
    momentum_matrix,
    plot_rest_motion,
    plot_spinor_sum,
    plot_wedge,
    rest_motion,
    screw_matrix,
    slash,
    spin_direction,
    spinor_rotation,
    spinor_triad,
    split_momentum,
)

METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
TIME = slash(1.0, np.zeros(3))
GAMMA = [TIME] + [TIME - slash(1.0, axis) for axis in np.eye(3)]
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]


def random_dirac(rng):
    return rng.normal(size=4) + 1j * rng.normal(size=4)


def random_matrix(rng):
    return rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))


def expectation(psi, matrix):
    value = psi.conj() @ GAMMA[0] @ matrix @ psi
    assert abs(value.imag) < 1e-12 * np.vdot(psi, psi).real
    return value.real


def levi_civita():
    """ε^{μνρσ} with ε^{0123} = 1."""
    eps = np.zeros((4, 4, 4, 4))
    for index in np.ndindex(4, 4, 4, 4):
        eps[index] = np.linalg.det(np.eye(4)[list(index)])
    return eps


def test_bilinears_match_the_gamma_matrices():
    rng = np.random.default_rng(0)
    eps = levi_civita()
    for _ in range(50):
        psi = random_dirac(rng)
        b = dirac_bilinears(psi)
        assert_allclose(b.scalar, expectation(psi, np.eye(4)), atol=1e-12)
        assert_allclose(b.pseudoscalar, expectation(psi, 1j * GAMMA5), atol=1e-12)
        assert_allclose(b.vector, [expectation(psi, g) for g in GAMMA], atol=1e-12)
        assert_allclose(b.axial, [expectation(psi, g @ GAMMA5) for g in GAMMA], atol=1e-12)
        tensor = [[expectation(psi, 0.5j * (a @ c - c @ a)) for c in GAMMA] for a in GAMMA]
        assert_allclose(b.tensor, tensor, atol=1e-12)
        dual = np.einsum("mnrs,rs", eps, METRIC @ b.tensor @ METRIC) / 2
        assert_allclose(b.dual, dual, atol=1e-12)


def test_wedge():
    """The bracket gives S and P, and the diagonals of the wedge obey Fierz."""
    rng = np.random.default_rng(1)
    for _ in range(30):
        psi = random_dirac(rng)
        b = dirac_bilinears(psi)
        assert_allclose(2 * np.linalg.det(dirac_frame(psi)), b.scalar + 1j * b.pseudoscalar)
        size = b.scalar ** 2 + b.pseudoscalar ** 2
        assert_allclose(minkowski(b.vector, b.vector), size)
        assert_allclose(minkowski(b.axial, b.axial), -size)
        assert_allclose(minkowski(b.vector, b.axial), 0, atol=1e-11)
        for ray, spinor in ((b.vector - b.axial, charge_conjugate(psi[:2])),
                            (b.vector + b.axial, psi[2:])):
            assert_allclose(minkowski(ray, ray), 0, atol=1e-11)
            assert_allclose(ray[1:] / ray[0], spin_direction(spinor), atol=1e-12)


def test_tensor_is_a_screw():
    """M boosts at the rate P and turns at the rate S. Its dual swaps them."""
    rng = np.random.default_rng(2)
    for _ in range(30):
        psi = random_dirac(rng)
        psi /= np.linalg.norm(psi)
        s, p, j, j5, tensor, dual = dirac_bilinears(psi)
        l, n = (j - j5) / 2, (j + j5) / 2
        for matrix, rate in ((tensor @ METRIC, p), (dual @ METRIC, s)):
            assert_allclose(matrix @ l, rate * l, atol=1e-12)
            assert_allclose(matrix @ n, -rate * n, atol=1e-12)
        frame = np.column_stack([charge_conjugate(psi[:2]), psi[2:]])
        for m, w in ((tensor, p + 1j * s), (dual, s - 1j * p)):
            moved = lorentz_matrix(screw_matrix(frame, w))
            assert_allclose(expm(m @ METRIC), moved, atol=1e-10 * np.abs(moved).max())
            assert_allclose(lorentz_matrix(expm(lorentz_generator(m))), moved,
                            atol=1e-10 * np.abs(moved).max())


def test_chiral_rotation_turns_the_bracket():
    rng = np.random.default_rng(3)
    psi = random_dirac(rng)
    before = dirac_bilinears(psi)
    for angle in (0.3, 1.0, 2.5):
        after = dirac_bilinears(expm(1j * angle * GAMMA5) @ psi)
        turned = np.exp(-2j * angle) * (before.scalar + 1j * before.pseudoscalar)
        assert_allclose(after.scalar + 1j * after.pseudoscalar, turned, atol=1e-12)
        assert_allclose(after.vector, before.vector, atol=1e-12)
        assert_allclose(after.axial, before.axial, atol=1e-12)


@pytest.mark.parametrize("sign", [1, -1])
def test_dirac_equation_makes_the_bracket_the_mass(sign):
    """Solutions of (γ·p ∓ m)Ψ = 0 have j along p, S = ±2m and P = 0, and conversely."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        momentum, mass = rng.normal(size=3), rng.uniform(0.2, 3)
        energy = np.sqrt(mass ** 2 + momentum @ momentum)
        p = np.append(energy, momentum)
        values, vectors = np.linalg.eig(slash(energy, momentum))
        space = vectors[:, np.isclose(values, sign * mass)]
        assert space.shape[1] == 2
        psi = space @ (rng.normal(size=2) + 1j * rng.normal(size=2))
        b = dirac_bilinears(psi)
        scale = b.vector[0] / (2 * energy)
        assert_allclose(b.vector, 2 * scale * p, atol=1e-10)
        assert_allclose([b.scalar, b.pseudoscalar], [2 * sign * scale * mass, 0], atol=1e-10)

        # Conversely, any two rays that add up to p, with a real bracket
        q = split_momentum(energy, momentum, *rng.uniform(0, 3, 2))[0]
        frame = np.column_stack([charge_conjugate(q[:, 0]), -charge_conjugate(q[:, 1])])
        frame[:, 1] *= sign * mass / np.linalg.det(frame)
        psi = dirac_spinor(frame)
        assert_allclose(dirac_bilinears(psi).vector, 2 * p, atol=1e-10)
        assert_allclose(slash(energy, momentum) @ psi, sign * mass * psi, atol=1e-10)


def test_every_spinor_obeys_the_equation_with_its_own_velocity():
    """γ·u Ψ = exp(iβγ⁵) Ψ, and u is the transporter from the left to the right half."""
    rng = np.random.default_rng(11)
    for _ in range(30):
        psi = random_dirac(rng)
        q = np.linalg.det(dirac_frame(psi))
        u = dirac_bilinears(psi).vector / (2 * abs(q))
        assert_allclose(minkowski(u, u), 1, atol=1e-10 * u[0] ** 2)
        assert_allclose(slash(u[0], u[1:]) @ psi, expm(1j * np.angle(q) * GAMMA5) @ psi,
                        atol=1e-12 * u[0])
        other = np.column_stack([psi[2:], -charge_conjugate(psi[:2])])
        g, boost = frame_transporter(dirac_frame(psi), other), momentum_matrix(u[0], u[1:])
        assert min(np.abs(g - boost).max(), np.abs(g + boost).max()) < 1e-10 * u[0]


def test_transformation():
    rng = np.random.default_rng(5)
    for _ in range(20):
        psi, g, h = random_dirac(rng), random_matrix(rng), random_matrix(rng)
        before, after = dirac_bilinears(psi), dirac_bilinears(dirac_matrix(g) @ psi)
        move = lorentz_matrix(g)
        size = np.abs(move).max() * before.vector[0]
        assert_allclose([after.scalar, after.pseudoscalar],
                        [before.scalar, before.pseudoscalar], atol=1e-9 * size)
        assert_allclose(after.vector, move @ before.vector, atol=1e-9 * size)
        assert_allclose(after.axial, move @ before.axial, atol=1e-9 * size)
        assert_allclose(after.tensor, move @ before.tensor @ move.T,
                        atol=1e-9 * size * np.abs(move).max())
        product = dirac_matrix(g) @ dirac_matrix(h)
        both = dirac_matrix(g @ h)
        assert min(np.abs(product - both).max(), np.abs(product + both).max()) < 1e-9 * np.abs(both).max()


def test_frame_and_spinor_are_inverse():
    psi = random_dirac(np.random.default_rng(6))
    assert_allclose(dirac_spinor(dirac_frame(psi)), psi)


def test_classes():
    rng = np.random.default_rng(7)
    xi, zeta = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    zeta = zeta / (xi[0] * zeta[1] - xi[1] * zeta[0])
    phase = np.exp(0.7j)
    cases = {
        1: (xi, phase * zeta), 2: (xi, -zeta), 3: (xi, 1j * zeta),
        4: (xi, 0.4 * phase * xi), 5: (xi, phase * xi), 6: (xi, 0 * xi),
    }
    for number, (first, second) in cases.items():
        psi = dirac_spinor(np.column_stack([first, second]))
        for scale in (1e-6, 1, 1e6):
            assert lounesto_class(scale * psi) == number
        assert lounesto_class(dirac_matrix(random_matrix(rng)) @ psi) == number
    assert lounesto_class(dirac_spinor(np.column_stack([0 * xi, xi]))) == 6


def test_closed_wedge():
    """With ζ = c ξ, the shares of j₅ and M depend only on |c| and lie on a circle."""
    rng = np.random.default_rng(8)
    for size in (0, 0.2, 1, 3):
        xi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi = dirac_spinor(np.column_stack([xi, size * np.exp(1j * rng.uniform(0, 6)) * xi]))
        b = dirac_bilinears(psi)
        assert_allclose(invariant_mass_squared(b.vector[0], b.vector[1:]), 0, atol=1e-12 * b.vector[0] ** 2)
        assert_allclose(b.axial, (size ** 2 - 1) / (size ** 2 + 1) * b.vector, atol=1e-12)
        magnetic = np.linalg.norm([b.tensor[2, 3], b.tensor[3, 1], b.tensor[1, 2]])
        electric = np.linalg.norm(b.tensor[0, 1:])
        assert_allclose([magnetic, electric], 2 * size / (size ** 2 + 1) * b.vector[0], atol=1e-12)


def test_plot_sky():
    """Lines follow the flow, end at the fixed rays, and are closed for a rotation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spinor_viz.visualization import _sky_paths, plot_sky

    rng = np.random.default_rng(9)
    frame = random_matrix(rng)
    first, second = (spin_direction(s) for s in frame.T)
    null = frame @ np.array([[1, 0.7j], [0, 1]]) @ np.linalg.inv(frame)
    for g, lines, ends, loop in (
        (screw_matrix(frame, 1), 10, (second, first), False),
        (screw_matrix(frame, 1 + 0.5j), 10, (second, first), False),
        (screw_matrix(frame, 0.5 + 1j), 5, (second, first), False),
        (null, 10, (first, first), False),
        (screw_matrix(frame, 1j), 9, None, True),
        (np.eye(2), 0, None, False),
    ):
        paths, rays, closed = _sky_paths(g)
        assert paths.shape == (lines, 801, 3) and closed == loop
        assert_allclose(np.linalg.norm(paths, axis=-1), 1)
        for path in paths:
            if ends:
                assert_allclose(path[[0, -1]], ends, atol=0.2)
            else:
                assert_allclose(path[0], path[-1], atol=1e-9)
        ax = plot_sky(g)
        assert len(ax.lines) == 2 * lines
        plt.close("all")


@pytest.mark.parametrize("tiny", [2e-12, 1e-11, 1e-10, 1e-8])
@pytest.mark.parametrize("screw", [1, 1 + 0.5j, 0.5 + 1j, 1j])
def test_tiny_transformations_have_the_same_lines(tiny, screw):
    """The lines depend only on the ratio of the boost and the turn."""
    from spinor_viz.visualization import _sky_paths

    lines, rays, closed = _sky_paths(screw_matrix(np.eye(2), tiny * screw))
    expected, expected_rays, expected_closed = _sky_paths(screw_matrix(np.eye(2), screw))
    assert closed == expected_closed
    assert_allclose(rays, expected_rays, atol=1e-6)
    assert_allclose(lines, expected, atol=5e-3)


def test_plot_wedge():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xi = np.array([1, 0.5j])
    for psi, labels in (
        (random_dirac(np.random.default_rng(10)), ["j", "l", "n", "j₅"]),
        (np.array([1, 0, 1, 0]), ["j", "l", "n", "j₅"]),
        (dirac_spinor(np.column_stack([xi, 2 * xi])), ["j", "l", "n"]),
        (np.array([1, 0, 0, 0]), ["j", "l"]),
        (np.array([0, 0, 1, 0]), ["j", "n"]),
    ):
        assert [t.get_text() for t in plot_wedge(psi).texts] == labels
        plt.close("all")


def magnetic(psi):
    """The magnetic part of the tensor."""
    tensor = dirac_bilinears(psi).tensor
    return np.array([tensor[2, 3], tensor[3, 1], tensor[1, 2]])


def majorana(xi):
    return np.concatenate([xi, -charge_conjugate(xi)])


def turn(axis, angle):
    """The counterclockwise rotation around a unit vector, as a 3x3 matrix."""
    return expm(angle * np.cross(np.eye(3), np.asarray(axis)))


def test_spinor_triad():
    rng = np.random.default_rng(11)
    assert_allclose(spinor_triad([1, 0]), np.eye(3), atol=1e-15)
    eps = np.array([[0, 1], [-1, 0]])
    for _ in range(30):
        s = rng.normal(size=2) + 1j * rng.normal(size=2)
        flag, side, pole = triad = spinor_triad(s)
        assert_allclose(triad @ triad.T, np.eye(3), atol=1e-13)
        assert_allclose(np.cross(pole, flag), side, atol=1e-13)
        assert_allclose(pole, spin_direction(s), atol=1e-13)
        # The flag is the real part of a product without a conjugate
        assert_allclose(flag + 1j * side, [s @ eps @ k @ s / np.vdot(s, s).real for k in PAULI], atol=1e-13)
        angle = rng.uniform(-3, 3)
        assert_allclose(spinor_triad(np.exp(1j * angle) * s), triad @ turn(pole, -2 * angle).T, atol=1e-12)


def test_rest_motion():
    """The mass keeps the spin, and turns the three vectors around it if both signs share it."""
    rng = np.random.default_rng(12)
    for _ in range(30):
        psi, mass, time = random_dirac(rng), rng.uniform(0.1, 3), rng.uniform(-5, 5)
        moved = rest_motion(psi, 2 * mass * time)
        assert_allclose(moved, expm(-1j * mass * time * TIME) @ psi, atol=1e-12)
        assert_allclose(magnetic(moved), magnetic(psi), atol=1e-12)
        # It compares the two halves
        between = [2 * np.vdot(psi[2:], k @ psi[:2]).real for k in PAULI]
        assert_allclose(magnetic(psi), between, atol=1e-12)


@pytest.mark.parametrize("share", [0, 0.2, 0.5, 0.9, 1])
def test_triad_turns_around_the_spin(share):
    rng = np.random.default_rng(13)
    for _ in range(10):
        up = rng.normal(size=2) + 1j * rng.normal(size=2)
        up, angle = up / np.linalg.norm(up), rng.uniform(-3, 3)
        phase = np.exp(1j * rng.uniform(0, 6))
        down = charge_conjugate(up) * phase
        psi = np.concatenate([np.sqrt(1 - share) * up + np.sqrt(share) * down,
                              np.sqrt(1 - share) * up - np.sqrt(share) * down]) / np.sqrt(2)
        spin = spin_direction(up)
        assert_allclose(magnetic(psi), spin, atol=1e-12)
        b = dirac_bilinears(psi)
        assert_allclose(b.scalar, 1 - 2 * share, atol=1e-12)
        assert_allclose(b.scalar ** 2 + b.vector[1:] @ b.vector[1:], 1, atol=1e-12)
        pole = spinor_triad(psi[:2])[2]
        assert_allclose(pole @ spin, b.scalar, atol=1e-12)
        # The overall phase says which tangent direction is the flag. Here it is chosen to fit
        flag, _, pole = spinor_triad(np.sqrt(1 - share) * up + np.sqrt(share) * charge_conjugate(up))
        speed = 2 * np.sqrt(share * (1 - share))
        assert_allclose(np.linalg.norm(b.vector[1:]), speed, atol=1e-12)
        assert_allclose(b.scalar * pole + speed * flag, spin, atol=1e-12)
        now = spinor_triad(rest_motion(psi, angle)[:2])
        assert_allclose(now, spinor_triad(psi[:2]) @ turn(spin, angle).T, atol=1e-12)


def test_majorana_spin_is_the_flag():
    rng = np.random.default_rng(14)
    for _ in range(30):
        xi = rng.normal(size=2) + 1j * rng.normal(size=2)
        xi /= np.linalg.norm(xi) * np.sqrt(2)
        angle = rng.uniform(-3, 3)
        psi = rest_motion(majorana(xi), angle)
        assert_allclose(psi, majorana(psi[:2]), atol=1e-13)
        flag = spinor_triad(xi)[0]
        assert_allclose(magnetic(psi), flag, atol=1e-12)
        now = spinor_triad(psi[:2])
        assert_allclose(now[0], flag, atol=1e-12)
        assert_allclose(now[2], turn(flag, angle) @ spin_direction(xi), atol=1e-12)
        # Light moves against the pole of the left-handed part
        b = dirac_bilinears(psi)
        assert_allclose(b.vector, np.append(1, -now[2]), atol=1e-12)
        assert_allclose(b.axial, 0, atol=1e-12)
        # A phase at the start turns the spin around the pole
        phase = rng.uniform(-3, 3)
        assert_allclose(magnetic(majorana(np.exp(1j * phase) * xi)),
                        turn(spin_direction(xi), -2 * phase) @ flag, atol=1e-12)


def test_plot_rest_motion():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for psi, labels in ((np.array([1, 0, 1, 0]), ["spin"]), (majorana(np.array([1, 0.5j])), ["spin"]),
                        (np.array([1, 0, 0, 0]), [])):
        assert [t.get_text() for t in plot_rest_motion(psi, 0.4).texts] == labels
        plt.close("all")
    with pytest.raises(ValueError):
        plot_rest_motion([0, 0, 1, 0])
    assert not plt.get_fignums()


def test_sum_is_halfway_along_the_turn():
    rng = np.random.default_rng(31)
    for _ in range(50):
        s = rng.normal(size=2) + 1j * rng.normal(size=2)
        s /= np.linalg.norm(s)
        axis, angle = rng.normal(size=3), rng.uniform(0, 4 * np.pi)
        axis /= np.linalg.norm(axis)
        total = s + spinor_rotation(angle * axis) @ s
        density = np.vdot(total, total).real
        assert_allclose(density, 2 + 2 * np.cos(angle / 2), atol=1e-12)
        if density > 1e-6:
            assert_allclose(spinor_triad(total), spinor_triad(s) @ turn(axis, angle / 2).T, atol=1e-9)


def test_sum_is_halfway_along_the_screw():
    rng = np.random.default_rng(32)
    for _ in range(50):
        frame, generator = random_matrix(rng), 0.5 * random_matrix(rng)
        generator -= np.trace(generator) / 2 * np.eye(2)
        g, half = expm(generator), expm(generator / 2)
        total = dirac_spinor(frame) + dirac_spinor(g @ frame)
        assert_allclose(dirac_frame(total), np.trace(half) * half @ frame, atol=1e-10)
    # Without a square root in SL(2,C), the wedge of the sum is closed
    total = dirac_spinor(np.eye(2)) + dirac_spinor([[-1, 0.7], [0, -1]])
    assert np.linalg.norm(total) > 0.5
    assert lounesto_class(total) == 6


@pytest.mark.parametrize("degrees, length, labels", [
    (0, 1, ["1, 2, sum"]), (60, np.cos(np.pi / 12) ** 2, ["sum", "2", "1"]), (180, 0.5, ["sum", "2", "1"]),
    (360, 0, ["1, 2"]), (540, 0.5, ["sum", "2", "1"]),
])
def test_plot_spinor_sum(degrees, length, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    s = np.array([1, 0.6j])
    ax = plot_spinor_sum(s, [0, 0, 2], np.radians(degrees))
    assert [t.get_text() for t in ax.texts] == labels
    # The sphere comes first, then the arrows
    arrows = [c for c in ax.collections if isinstance(c, Line3DCollection)][1:]
    lengths = [np.linalg.norm(arrow._segments3d[0], axis=1).max() for arrow in arrows]
    assert_allclose(lengths, [1, 1, length] if length else [1, 1], atol=1e-9)
    plt.close("all")


def test_invalid_sum_leaves_no_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    for s, axis in (([0, 0], [0, 0, 1]), ([1, 0, 0], [0, 0, 1]), ([1, 0], [0, 0, 0]), ([1, 0], [1, 0])):
        with pytest.raises(ValueError):
            plot_spinor_sum(s, axis, 1)
    assert not plt.get_fignums()


@pytest.mark.parametrize("call", [
    lambda: dirac_frame([1, 0]),
    lambda: dirac_spinor(np.eye(3)),
    lambda: dirac_bilinears(np.eye(2)[0]),
    lambda: lounesto_class(np.zeros(4)),
    lambda: plot_wedge(np.zeros(4)),
    lambda: dirac_matrix(np.ones((2, 2))),
    lambda: spinor_triad([0, 0]),
    lambda: spinor_triad([1, 0, 0]),
    lambda: rest_motion([1, 0], 1),
    lambda: plot_rest_motion(np.zeros(4)),
    lambda: plot_rest_motion([0, 0, 1, 0]),
])
def test_invalid_input(call):
    with pytest.raises(ValueError):
        call()
