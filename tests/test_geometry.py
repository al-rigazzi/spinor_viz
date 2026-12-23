"""
Tests for the dihedral geometry and the plots drawn from it.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose

from spinor_viz.core import Spinor
from spinor_viz.geometry import dihedral_geometry
from spinor_viz.visualization import (
    ALPHA_BELOW,
    _split_at_plane,
    create_interactive_3d,
    plot_spinor_2d,
    plot_spinor_3d,
)

SPINORS = [Spinor(Spinor.random(k).components * (0.5 + k / 10)) for k in range(10)]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("s", SPINORS)
@pytest.mark.parametrize("placement", ["offset", "central"])
class TestFaces:
    def test_normals_bisect_the_dihedral_angle(self, s, placement):
        g = dihedral_geometry(s, placement)
        n = s.bloch_vector() / s.norm ** 2
        z = np.array([0, 0, 1])
        assert_allclose(g.up.normal, (z + n) / np.linalg.norm(z + n), atol=1e-10)
        assert_allclose(g.down.normal, (z - n) / np.linalg.norm(z - n), atol=1e-10)
        hinge = np.cross(z, n)
        for face in (g.up, g.down):
            assert_allclose(face.hinge, hinge / np.linalg.norm(hinge), atol=1e-10)

    def test_markers_show_component_phases(self, s, placement):
        g = dihedral_geometry(s, placement)
        for face, component in ((g.up, s.up), (g.down, s.down)):
            arrow = face.marker_tip - face.center
            # Signed angle from the hinge, counterclockwise about the normal
            angle = np.arctan2(np.cross(face.hinge, arrow) @ face.normal,
                               face.hinge @ arrow)
            assert np.exp(1j * angle) == pytest.approx(component / abs(component))

    def test_sign_flip_turns_both_markers(self, s, placement):
        g = dihedral_geometry(s, placement)
        h = dihedral_geometry(-s.components, placement)
        for a, b in ((g.up, h.up), (g.down, h.down)):
            assert_allclose(a.circle(), b.circle(), atol=1e-10)
            assert_allclose(a.marker_direction, -b.marker_direction, atol=1e-10)

    def test_circles_lie_on_the_sphere(self, s, placement):
        g = dihedral_geometry(s, placement)
        for face in (g.up, g.down):
            assert_allclose(np.linalg.norm(face.circle(), axis=1), s.norm ** 2)


@pytest.mark.parametrize("s", SPINORS)
class TestPlacement:
    def test_offset_areas_are_born_weights(self, s):
        g = dihedral_geometry(s)
        assert (g.up.radius / s.norm ** 2) ** 2 == pytest.approx(abs(s.up) ** 2 / s.norm ** 2)
        assert (g.down.radius / s.norm ** 2) ** 2 == pytest.approx(abs(s.down) ** 2 / s.norm ** 2)

    def test_offset_circles_meet_and_touch_the_equator(self, s):
        g = dihedral_geometry(s)
        for face in (g.up, g.down):
            for point in (g.shared_point, face.contact):
                assert (point - face.center) @ face.normal == pytest.approx(0, abs=1e-10)
                assert np.linalg.norm(point - face.center) == pytest.approx(face.radius)

    def test_central_projection_has_component_semi_minor_axis(self, s):
        g = dihedral_geometry(s, "central")
        for face, component in ((g.up, s.up), (g.down, s.down)):
            semi_minor = face.radius * np.linalg.norm(face.transverse[:2])
            assert semi_minor == pytest.approx(s.norm * abs(component))


@pytest.mark.parametrize("s", SPINORS)
class TestFading:
    def test_offset_faces_stay_above_the_plane(self, s):
        g = dihedral_geometry(s)
        for face in (g.up, g.down):
            assert face.circle()[:, 2].min() > -1e-10
            assert [alpha for _, alpha in _split_at_plane(face.circle())] == [1.0]

    def test_central_faces_split_in_half_at_the_hinge(self, s):
        g = dihedral_geometry(s, "central")
        for face in (g.up, g.down):
            (below, faded), (above, full) = _split_at_plane(face.circle())
            assert (faded, full) == (ALPHA_BELOW, 1.0)
            assert np.nanmax(below[:, 2]) < 1e-9 < np.nanmax(above[:, 2])
            # 101 samples: 51 per half, sharing the hinge ends
            assert np.isfinite(below[:, 0]).sum() + np.isfinite(above[:, 0]).sum() in (103, 104)


class TestPoles:
    @pytest.mark.parametrize("phase", [0, 1.3, -2])
    def test_surviving_marker_keeps_the_phase(self, phase):
        g = dihedral_geometry(np.array([np.exp(1j * phase), 0]))
        assert g.up.visible and not g.down.visible
        assert g.phi == 0
        assert g.up.marker_angle == pytest.approx(phase)

    @pytest.mark.parametrize("pole, name", [(Spinor.spin_up(), "up"),
                                            (Spinor.spin_down(), "down")])
    def test_crossing_reverses_hinge_but_not_marker_angle(self, pole, name):
        before, after = (
            getattr(dihedral_geometry(pole.rotate_axis_angle([1, 1, 0], d)), name)
            for d in (-1e-4, 1e-4))
        assert before.marker_angle == pytest.approx(after.marker_angle, abs=1e-6)
        assert_allclose(before.hinge, -after.hinge, atol=1e-6)
        assert_allclose(before.marker_direction, -after.marker_direction, atol=1e-3)

    def test_bad_placement(self):
        with pytest.raises(ValueError):
            dihedral_geometry(Spinor.spin_up(), "middle")


@pytest.mark.parametrize("s", [Spinor.random(1), Spinor.spin_up(), Spinor.spin_down()])
@pytest.mark.parametrize("placement", ["offset", "central"])
@pytest.mark.parametrize("show_components", [True, False])
def test_plots_render(s, placement, show_components):
    kwargs = dict(placement=placement, show_components=show_components)
    plot_spinor_3d(s, **kwargs).figure.canvas.draw()
    plot_spinor_2d(s, **kwargs).figure.canvas.draw()
    assert len(create_interactive_3d(s, **kwargs).data) > 3


def test_flat_circles_need_offset_placement():
    s = Spinor.random(1)
    plot_spinor_2d(s, show_ellipses=False, show_circles=True).figure.canvas.draw()
    with pytest.raises(ValueError):
        plot_spinor_2d(s, show_circles=True, placement="central")
