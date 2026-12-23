"""
Tests for spinor_viz.transport module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.core import Spinor, pauli, spinor_rotation
from spinor_viz.transport import (
    charge_conjugate,
    geodesic_transporter,
    horizontal_lift,
    in_phase,
    lift_phase,
    midpoint,
    overlap_product,
    pencil_angle,
    pencil_tilt,
    ray_transporter,
    su2_axis_angle,
    transporter,
)

PAIRS = [(Spinor.random(k), Spinor.random(k + 100)) for k in range(20)]


def bloch_angle(a, b):
    return np.arccos(np.clip(a.bloch_vector() @ b.bloch_vector(), -1, 1))


def latitude_loop(theta, n):
    return [Spinor.from_angles(theta, 2 * np.pi * k / n) for k in range(n)]


@pytest.mark.parametrize("a, b", PAIRS)
class TestTransporter:
    def test_carries_start_to_end_in_su2(self, a, b):
        g = transporter(a, b)
        assert_allclose(g @ a.components, b.components, atol=1e-12)
        assert_allclose(g @ g.conj().T, np.eye(2), atol=1e-12)
        assert_allclose(np.linalg.det(g), 1, atol=1e-12)

    def test_bilinear_form(self, a, b):
        """g = Re<a|b> + i Im<a|σ|b>·σ."""
        x, y = a.components, b.components
        expected = np.real(np.vdot(x, y)) * pauli(0) + 1j * sum(
            np.imag(np.vdot(x, pauli(k) @ y)) * pauli(k) for k in (1, 2, 3))
        assert_allclose(transporter(a, b), expected, atol=1e-12)

    def test_endpoint_covariance(self, a, b):
        h0, h1 = spinor_rotation([0.3, -1, 2]), spinor_rotation([1, 0.4, -0.7])
        assert_allclose(transporter(h0 @ a.components, h1 @ b.components),
                        h1 @ transporter(a, b) @ h0.conj().T, atol=1e-12)

    def test_midpoint_factorization(self, a, b):
        h = transporter(a, midpoint(a, b))
        assert_allclose(h @ h, transporter(a, b), atol=1e-12)

    def test_axis_angle_roundtrip(self, a, b):
        g = transporter(a, b)
        axis, angle = su2_axis_angle(g)
        assert_allclose(spinor_rotation(axis * angle), g, atol=1e-10)

    def test_geodesic_rotates_about_the_hinge(self, a, b):
        axis, angle = su2_axis_angle(geodesic_transporter(a, b))
        hinge = np.cross(a.bloch_vector(), b.bloch_vector())
        assert_allclose(axis, hinge / np.linalg.norm(hinge), atol=1e-8)
        assert_allclose(angle, bloch_angle(a, b), atol=1e-8)

    @pytest.mark.parametrize("beta", [-0.4, 0.9, 2.5])
    def test_pencil_laws(self, a, b, beta):
        g = ray_transporter(a, b, beta)
        axis, angle = su2_axis_angle(g)
        na, nb = a.bloch_vector(), b.bloch_vector()
        assert abs(np.vdot(b.components, g @ a.components)) == pytest.approx(1)
        assert axis @ (na - nb) == pytest.approx(0, abs=1e-10)
        theta = bloch_angle(a, b)
        assert angle == pytest.approx(pencil_angle(theta, beta))
        great_circle_normal = np.cross(na, nb) / np.sin(theta)
        tilt = np.arccos(np.clip(abs(axis @ great_circle_normal), 0, 1))
        assert tilt == pytest.approx(pencil_tilt(theta, beta), abs=1e-6)


class TestSpecialCases:
    def test_sign_is_visible(self):
        s = Spinor.random(3)
        assert_allclose(transporter(s, -s.components), -np.eye(2), atol=1e-12)
        axis, angle = su2_axis_angle(-np.eye(2))
        assert_allclose(axis, 0)
        assert angle == pytest.approx(2 * np.pi)

    def test_charge_conjugate(self):
        s = Spinor(np.array([1 + 2j, -0.5j]))
        c = charge_conjugate(s)
        assert np.vdot(s.components, c) == pytest.approx(0)
        assert np.linalg.norm(c) == pytest.approx(s.norm)
        assert_allclose(c, 1j * pauli(2) @ s.components.conj())

    def test_undefined_inputs_raise(self):
        up, down = Spinor.spin_up(), Spinor.spin_down()
        with pytest.raises(ValueError):
            in_phase(up, down)
        with pytest.raises(ValueError):
            midpoint(up, -up.components)
        with pytest.raises(ValueError):
            transporter(np.zeros(2), up)
        with pytest.raises(ValueError):
            pencil_tilt(0, 0.1)


class TestHolonomy:
    def test_chain_telescopes(self):
        chain = [Spinor.random(k) for k in range(6)]
        product = np.eye(2)
        for a, b in zip(chain, chain[1:] + chain[:1]):
            product = transporter(a, b) @ product
        assert_allclose(product, np.eye(2), atol=1e-12)

    def test_lift_is_in_phase(self):
        lifted = horizontal_lift([Spinor.random(k) for k in range(6)])
        overlaps = np.sum(lifted[:-1].conj() * lifted[1:], axis=1)
        assert_allclose(overlaps.imag, 0, atol=1e-12)
        assert np.all(overlaps.real > 0)

    @pytest.mark.parametrize("theta", [0.4, 1.1, 2.0])
    def test_phase_is_minus_half_the_solid_angle(self, theta):
        phase = lift_phase(latitude_loop(theta, 2000))
        half_solid_angle = np.pi * (1 - np.cos(theta))
        assert abs(np.exp(1j * phase) - np.exp(-1j * half_solid_angle)) < 1e-4

    def test_error_is_second_order(self):
        exact = np.exp(-1j * np.pi * (1 - np.cos(1.1)))
        err = [abs(np.exp(1j * lift_phase(latitude_loop(1.1, n))) - exact)
               for n in (100, 200)]
        assert err[0] / err[1] == pytest.approx(4, rel=0.02)

    def test_overlap_product_is_inverse_and_gauge_invariant(self):
        loop = [Spinor.random(k) for k in range(5)]
        rephased = [np.exp(1j * k) * s.components for k, s in enumerate(loop)]
        product = overlap_product(loop)
        assert overlap_product(rephased) == pytest.approx(product)
        assert np.exp(1j * lift_phase(loop)) * product / abs(product) == pytest.approx(1)
